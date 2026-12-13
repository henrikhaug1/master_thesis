import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import flax.nnx as nnx
import jax.numpy as jnp
import matplotlib.pyplot as plt

from src.config import KANNConfig, MLPConfig, ModelConfig, Stage, TrainConfig
from src.experiment import compare_models, median_prediction
from src.loss import dirichlet_loss
from src.metrics import rel_l2_error
from src.plotting import plot_fields
from src.sampling import grid_points, segment_points
from src.utils import derivatives, laplacian

OUT_DIR = Path(__file__).parent / "split"
FIGS_DIR = OUT_DIR / "figs"
TITLE = "2D Laplace corner"
pi = jnp.pi

# ---------- Settings ----------
OMEGA_DEG = 270
N_NETS = (1, 2, 3)
RATIO = 0.25
HOLE = 0.125
N_GRID = 64
BC_DENSITY = 75
W_BC = 1.0
W_MATCH = 1.0
N_EVAL = 128
R_CORNER = 0.1

TRAIN = TrainConfig(
    stages=(Stage("soap", 6000, lr=1e-3, early_stop=False), Stage("lbfgs", 10000)),
    seeds=(0, 1, 2),
)

MLP_WIDTH = {1: 96, 2: 67, 3: 55, 4: 47}
KAN_WIDTH = {1: 36, 2: 25, 3: 20, 4: 18}


# ---------- Models ----------
class SplitModel(nnx.Module):
    def __init__(self, nets):
        self.nets = nnx.List(nets)

    def local(self, k):
        return lambda p: RATIO ** (k / 2) * self.nets[k](p)

    def region(self, k, pts):
        return self.local(k)(pts / RATIO**k)

    def __call__(self, pts):
        u = self.region(0, pts)
        size = jnp.max(jnp.abs(pts), axis=1, keepdims=True)
        for k in range(1, len(self.nets)):
            u = jnp.where(size < HOLE * RATIO ** (k - 1), self.region(k, pts), u)
        return u


@dataclass(frozen=True)
class SplitConfig:
    net: ModelConfig
    n_nets: int

    def build(self, rngs):
        return SplitModel([self.net.build(rngs) for _ in range(self.n_nets)])


def models(n_nets):
    w_mlp, w_kan = MLP_WIDTH[n_nets], KAN_WIDTH[n_nets]
    return {
        "MLP": SplitConfig(MLPConfig((2, w_mlp, w_mlp, w_mlp, 1)), n_nets),
        "KANN_cheb_decay": SplitConfig(
            KANNConfig(
                (2, w_kan, w_kan, w_kan, 1),
                basis="cheb",
                basis_options=dict(degree=5, scale=2.0, decay=-2.0),
                input_options=dict(domain=((-1.0, -1.0), (1.0, 1.0))),
            ),
            n_nets,
        ),
    }


# ---------- Problem ----------
def polar(x, y):
    return jnp.sqrt(x**2 + y**2), jnp.mod(jnp.arctan2(y, x), 2 * pi)


def in_domain(x, y, omega):
    _, theta = polar(x, y)
    return theta <= omega + 1e-6


def exact_solution(x, y, omega):
    lam = pi / omega
    r, theta = polar(x, y)
    return r**lam * jnp.sin(lam * theta)


def residual(model, pts):
    u, g, H = derivatives(model, pts, order=2)
    return -laplacian(H)


# ---------- Points ----------
def square_points(h, omega, density):
    corners = [(h, -h), (h, h), (-h, h), (-h, -h), (h, -h)]
    pts = jnp.concatenate(
        [
            segment_points(a, b, density=density, endpoint=False)
            for a, b in zip(corners, corners[1:])
        ]
    )
    _, theta = polar(pts[:, 0], pts[:, 1])
    return pts[(theta > 1e-6) & (theta < omega - 1e-6)]


def edge_points(start, omega, density):
    n = max(8, round(density))
    c, s = float(jnp.cos(omega)), float(jnp.sin(omega))
    exit_r = 1.0 / max(abs(c), abs(s))
    end = (exit_r * c, exit_r * s)
    edge_0 = segment_points((start, 0.0), (1.0, 0.0), n=n)
    edge_omega = segment_points((start * end[0], start * end[1]), end, n=n)
    return jnp.concatenate([edge_0, edge_omega])


def training_points(n_nets, omega):
    n = 2 * round(N_GRID / n_nets**0.5 / 2)
    density = BC_DENSITY / n_nets
    full = grid_points((-1, -1), (1, 1), n, lambda x, y: in_domain(x, y, omega))
    ring = full[jnp.max(jnp.abs(full), axis=1) > HOLE]
    regions = []
    for k in range(n_nets):
        innermost = k == n_nets - 1
        regions.append(
            dict(
                interior=full if innermost else ring,
                edges=edge_points(0.0 if innermost else HOLE, omega, density),
                outer=square_points(1.0, omega, density),
                inner=None if innermost else square_points(HOLE, omega, 4 * density),
            )
        )
    return regions


# ---------- Loss ----------
def split_loss(model, regions, omega):
    total = 0.0
    for k, pts in enumerate(regions):
        u_k = model.local(k)
        loss = jnp.mean(residual(u_k, pts["interior"]) ** 2)
        loss += W_BC * dirichlet_loss(u_k, pts["edges"])

        outer = pts["outer"]
        if k == 0:
            u_outer = exact_solution(outer[:, 0], outer[:, 1], omega)
            loss += W_BC * dirichlet_loss(u_k, outer, u_outer)
        else:
            u_outer = model.region(k - 1, outer * RATIO**k)[:, 0]
            loss += W_MATCH * dirichlet_loss(u_k, outer, u_outer)

        if pts["inner"] is not None:
            u_inner = model.region(k + 1, pts["inner"] * RATIO**k)[:, 0]
            loss += W_MATCH * dirichlet_loss(u_k, pts["inner"], u_inner)

        total += loss / RATIO**k
    return total


# ---------- Comparison ----------
def rel_l2_by_distance(u, u_exact, r, edges):
    rings = [(r >= a) & (r < b) for a, b in zip(edges, edges[1:])]
    return jnp.array([rel_l2_error(u[ring], u_exact[ring]) for ring in rings])


def plot_error_by_distance(all_results, r, u_exact, filename):
    edges = jnp.geomspace(0.01, 1.0, 9)
    mid = jnp.sqrt(edges[1:] * edges[:-1])
    ramps = {
        "MLP": ["#8fbcf0", "#5a9de8", "#257de0", "#123f75"],
        "KANN_cheb_decay": ["#f9c3a4", "#f79a6a", "#e8601c", "#8a3408"],
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, (name, title) in zip(
        axes, (("MLP", "MLP"), ("KANN_cheb_decay", "Chebyshev KAN"))
    ):
        for i, (n_nets, results) in enumerate(all_results.items()):
            curves = jnp.stack(
                [
                    rel_l2_by_distance(run["u"], u_exact, r, edges)
                    for run in results[name]
                ]
            )
            color = ramps[name][i % 4]
            ax.plot(
                mid,
                jnp.median(curves, axis=0),
                color=color,
                lw=2,
                ls="--" if n_nets == 1 else "-",
                marker="os^D"[i % 4],
                ms=5,
                label="1 network" if n_nets == 1 else f"{n_nets} nested networks",
            )
            ax.fill_between(
                mid, curves.min(0), curves.max(0), color=color, alpha=0.2, lw=0
            )
        ax.set_xscale("log")
        ax.set_xlim(0.01, 1.0)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("distance from the corner r")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("relative L2 error in the ring at r")
    fig.suptitle(f"Error against distance from the corner, ω = {OMEGA_DEG}°")
    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def comparison_table(all_results):
    header = (
        f"{'model':<18}{'networks':>9}{'params':>8}{'rel L2':>12}"
        f"{f'r < {R_CORNER:g}':>12}{'r > 0.5':>12}{'time [s]':>10}"
    )
    lines = ["median over seeds", "", header, "-" * len(header)]
    for name in ("MLP", "KANN_cheb_decay"):
        for n_nets, results in all_results.items():
            runs = results[name]
            rel, time = (
                float(jnp.median(jnp.array([r[k] for r in runs])))
                for k in ("rel_l2", "train_time")
            )
            corner, far = (
                float(jnp.median(jnp.array([r["metrics"][k] for r in runs])))
                for k in ("corner", "far")
            )
            lines.append(
                f"{name:<18}{n_nets:>9}{runs[0]['n_params']:>8}{rel:>12.3e}"
                f"{corner:>12.3e}{far:>12.3e}{time:>10.0f}"
            )
    return "\n".join(lines)


def main():
    omega = OMEGA_DEG * pi / 180
    xg = jnp.linspace(-1.0, 1.0, N_EVAL)
    X, Y = jnp.meshgrid(xg, xg, indexing="ij")
    mask = in_domain(X, Y, omega)
    eval_pts = jnp.stack([X[mask], Y[mask]], axis=-1)
    u_exact = exact_solution(eval_pts[:, 0], eval_pts[:, 1], omega)
    r = jnp.linalg.norm(eval_pts, axis=1)
    corner, far = r < R_CORNER, r > 0.5

    def region_errors(model):
        u = model(eval_pts)[:, 0]
        return dict(
            corner=rel_l2_error(u[corner], u_exact[corner]),
            far=rel_l2_error(u[far], u_exact[far]),
        )

    w_tag = "" if W_BC == W_MATCH == 1 else f"wbc{W_BC:g}-wm{W_MATCH:g}"
    all_results = {}
    for n_nets in N_NETS:
        regions = training_points(n_nets, omega)
        n_int = sum(p["interior"].shape[0] for p in regions)
        n_bc = sum(
            p[k].shape[0]
            for p in regions
            for k in ("edges", "outer", "inner")
            if p[k] is not None
        )
        print(
            f"\n===== {n_nets} network(s), omega = {OMEGA_DEG} deg, {n_int} interior "
            f"and {n_bc} boundary and matching points ====="
        )
        title = f"{TITLE} omega {OMEGA_DEG} split {n_nets}"
        results, run_dir = compare_models(
            models(n_nets),
            TRAIN,
            loss=lambda model, regions=regions: split_loss(model, regions, omega),
            predict_fn=lambda model: model(eval_pts)[:, 0],
            u_exact=u_exact,
            out_dir=OUT_DIR,
            title=title,
            problem=dict(
                omega_deg=OMEGA_DEG,
                n_eval=N_EVAL,
                n_nets=n_nets,
                ratio=RATIO,
                hole=HOLE,
                n_grid=N_GRID,
                bc_density=BC_DENSITY,
                w_bc=W_BC,
                w_match=W_MATCH,
            ),
            metrics_fn=region_errors,
            run_name="-".join(
                filter(None, (TRAIN.name, f"split{n_nets}", w_tag, f"omega{OMEGA_DEG}"))
            ),
        )
        all_results[n_nets] = results

        fields = {
            name: jnp.full(X.shape, jnp.nan).at[mask].set(median_prediction(runs))
            for name, runs in results.items()
        }
        plot_fields(
            X,
            Y,
            jnp.where(mask, exact_solution(X, Y, omega), jnp.nan),
            fields,
            "x",
            "y",
            title,
            run_dir / "figs",
            cbar_label="u(x,y)",
            aspect="equal",
        )

    FIGS_DIR.mkdir(exist_ok=True)
    stem = "-".join(filter(None, ("split", w_tag, f"omega{OMEGA_DEG}")))
    plot_error_by_distance(
        all_results, r, u_exact, FIGS_DIR / f"{stem}_error_vs_distance.pdf"
    )
    table = comparison_table(all_results)
    print("\n" + table)
    (FIGS_DIR / f"{stem}_summary.txt").write_text(table + "\n")


if __name__ == "__main__":
    main()
