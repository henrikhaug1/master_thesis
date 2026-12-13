import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from src.config import KANNConfig, MLPConfig, ModelConfig, Stage, TrainConfig
from src.experiment import compare_models, load_model, median_prediction
from src.loss import dirichlet_loss
from src.metrics import rel_l2_error
from src.plotting import plot_fields
from src.sampling import grid_points, random_points, segment_points
from src.utils import derivatives, laplacian

OUT_DIR = Path(__file__).parent / "split"
FIGS_DIR = OUT_DIR / "figs"
TITLE = "2D heat corner"
pi = jnp.pi

# ---------- Settings ----------
OMEGA_DEG = 270
T = 1.0
SOLUTION = "changing"
N_NETS = (1, 3)
RATIO = 0.25
HOLE = 0.125
N_INTERIOR = 8000
N_INITIAL = 1600
BC_DENSITY = 24
N_T = 12
W_BC = 1.0
W_IC = 1.0
W_MATCH = 1.0
N_EVAL = 64
N_T_EVAL = 5
R_CORNER = 0.1

TRAIN = TrainConfig(
    stages=(Stage("soap", 6000, lr=1e-3, early_stop=False), Stage("lbfgs", 10000)),
    seeds=(0, 1, 2),
)

SOLUTIONS = {
    "fading": ((1, lambda t: jnp.exp(-t), lambda t: -jnp.exp(-t)),),
    "changing": (
        (1, lambda t: jnp.cos(pi * t), lambda t: -pi * jnp.sin(pi * t)),
        (2, lambda t: jnp.exp(-4 * t), lambda t: -4 * jnp.exp(-4 * t)),
    ),
}

MLP_WIDTH = {1: 96, 2: 67, 3: 55}
KAN_WIDTH = {1: 36, 2: 25, 3: 20}
LABELS = {"MLP": "MLP", "KANN_cheb_decay": "Chebyshev KAN"}


# ---------- Models ----------
def zoom(pts, scale):
    return pts * jnp.array([scale, scale, 1.0])


class SplitModel(nnx.Module):
    def __init__(self, nets):
        self.nets = nnx.List(nets)

    def local(self, k):
        return lambda p: RATIO ** (k / 2) * self.nets[k](p)

    def region(self, k, pts):
        return self.local(k)(zoom(pts, RATIO**-k))

    def __call__(self, pts):
        u = self.region(0, pts)
        size = jnp.max(jnp.abs(pts[:, :2]), axis=1, keepdims=True)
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
        "MLP": SplitConfig(MLPConfig((3, w_mlp, w_mlp, w_mlp, 1)), n_nets),
        "KANN_cheb_decay": SplitConfig(
            KANNConfig(
                (3, w_kan, w_kan, w_kan, 1),
                basis="cheb",
                basis_options=dict(degree=5, scale=2.0, decay=-2.0),
                input_options=dict(domain=((-1.0, -1.0, 0.0), (1.0, 1.0, T))),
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


def modes(pts, omega, which):
    lam = pi / omega
    r, theta = polar(pts[:, 0], pts[:, 1])
    t = pts[:, 2]
    return sum(
        fns[which](t) * r ** (n * lam) * jnp.sin(n * lam * theta)
        for n, *fns in SOLUTIONS[SOLUTION]
    )


def exact_solution(pts, omega):
    return modes(pts, omega, 0)


def source(pts, omega):
    return modes(pts, omega, 1)


def residual(u_k, k, pts, omega):
    _, g, H = derivatives(u_k, pts, order=2)
    f = source(zoom(pts, RATIO**k), omega)
    return RATIO ** (2 * k) * (g[:, 2] - f) - laplacian(H, dims=(0, 1))


# ---------- Points ----------
def at_times(xy, times):
    return jnp.concatenate(
        [jnp.column_stack([xy, jnp.full(xy.shape[0], t)]) for t in times]
    )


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
    density = BC_DENSITY / n_nets
    n_interior, n_initial = N_INTERIOR // n_nets, N_INITIAL // n_nets
    times = jnp.linspace(0.0, T, N_T)
    regions = []
    for k in range(n_nets):
        innermost = k == n_nets - 1
        hole = 0.0 if innermost else HOLE

        def inside(x, y, *_, hole=hole):
            size = jnp.maximum(jnp.abs(x), jnp.abs(y))
            return in_domain(x, y, omega) & (size > hole)

        key, key_0 = jax.random.split(jax.random.key(k))
        initial = random_points((-1, -1), (1, 1), n_initial, key_0, inside)
        regions.append(
            dict(
                interior=random_points((-1, -1, 0), (1, 1, T), n_interior, key, inside),
                initial=at_times(initial, [0.0]),
                edges=at_times(edge_points(hole, omega, density), times),
                outer=at_times(square_points(1.0, omega, density), times),
                inner=None
                if innermost
                else at_times(square_points(HOLE, omega, 4 * density), times),
            )
        )
    return regions


# ---------- Loss ----------
def split_loss(model, regions, omega):
    total = 0.0
    for k, pts in enumerate(regions):
        u_k = model.local(k)
        loss = jnp.mean(residual(u_k, k, pts["interior"], omega) ** 2)
        loss += W_BC * dirichlet_loss(u_k, pts["edges"])

        u_initial = exact_solution(zoom(pts["initial"], RATIO**k), omega)
        loss += W_IC * dirichlet_loss(u_k, pts["initial"], u_initial)

        outer = pts["outer"]
        if k == 0:
            loss += W_BC * dirichlet_loss(u_k, outer, exact_solution(outer, omega))
        else:
            u_outer = model.region(k - 1, zoom(outer, RATIO**k))[:, 0]
            loss += W_MATCH * dirichlet_loss(u_k, outer, u_outer)

        if pts["inner"] is not None:
            u_inner = model.region(k + 1, zoom(pts["inner"], RATIO**k))[:, 0]
            loss += W_MATCH * dirichlet_loss(u_k, pts["inner"], u_inner)

        total += loss / RATIO**k
    return total


# ---------- Comparison ----------
def error_by_distance(model, radii, times, omega):
    theta = jnp.linspace(0.0, omega, 66)[1:-1]
    ray = jnp.stack([jnp.cos(theta), jnp.sin(theta)], axis=-1)
    errors = []
    for r in radii:
        pts = at_times(r * ray, times)
        errors.append(rel_l2_error(model(pts)[:, 0], exact_solution(pts, omega)))
    return jnp.array(errors)


def error_by_time(model, xy, times, omega):
    errors = []
    for t in times:
        pts = at_times(xy, [t])
        errors.append(rel_l2_error(model(pts)[:, 0], exact_solution(pts, omega)))
    return jnp.array(errors)


def plot_curves(x, curves, x_label, y_label, title, filename, x_scale="linear"):
    ramps = {
        "MLP": ["#8fbcf0", "#257de0", "#123f75"],
        "KANN_cheb_decay": ["#f9c3a4", "#e8601c", "#8a3408"],
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, (name, label) in zip(axes, LABELS.items()):
        for i, (n_nets, by_model) in enumerate(curves.items()):
            c = by_model[name]
            color = ramps[name][i % 3]
            ax.plot(
                x,
                jnp.median(c, axis=0),
                color=color,
                lw=2,
                ls="--" if n_nets == 1 else "-",
                marker="os^"[i % 3],
                ms=5,
                label="1 network" if n_nets == 1 else f"{n_nets} nested networks",
            )
            ax.fill_between(x, c.min(0), c.max(0), color=color, alpha=0.2, lw=0)
        ax.set_xscale(x_scale)
        ax.set_yscale("log")
        ax.set_title(label)
        ax.set_xlabel(x_label)
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel(y_label)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def comparison_table(all_results):
    header = (
        f"{'model':<18}{'networks':>9}{'params':>8}{'rel L2':>12}"
        f"{f'r < {R_CORNER:g}':>12}{f't = {T:g}':>12}{'time [s]':>10}"
    )
    lines = ["median over seeds", "", header, "-" * len(header)]
    for name in LABELS:
        for n_nets, results in all_results.items():
            runs = results[name]
            rel, time = (
                float(jnp.median(jnp.array([r[k] for r in runs])))
                for k in ("rel_l2", "train_time")
            )
            corner, final = (
                float(jnp.median(jnp.array([r["metrics"][k] for r in runs])))
                for k in ("corner", "final")
            )
            lines.append(
                f"{name:<18}{n_nets:>9}{runs[0]['n_params']:>8}{rel:>12.3e}"
                f"{corner:>12.3e}{final:>12.3e}{time:>10.0f}"
            )
    return "\n".join(lines)


def main():
    omega = OMEGA_DEG * pi / 180
    xg = jnp.linspace(-1.0, 1.0, N_EVAL)
    X, Y = jnp.meshgrid(xg, xg, indexing="ij")
    mask = in_domain(X, Y, omega)
    xy = grid_points((-1, -1), (1, 1), N_EVAL, lambda x, y: in_domain(x, y, omega))
    times = jnp.linspace(0.0, T, N_T_EVAL)
    eval_pts = at_times(xy, times)
    u_exact = exact_solution(eval_pts, omega)
    corner = jnp.linalg.norm(eval_pts[:, :2], axis=1) < R_CORNER
    final = eval_pts[:, 2] == T

    def region_errors(model):
        u = model(eval_pts)[:, 0]
        return dict(
            corner=rel_l2_error(u[corner], u_exact[corner]),
            final=rel_l2_error(u[final], u_exact[final]),
        )

    weights = dict(bc=W_BC, ic=W_IC, m=W_MATCH)
    w_tag = "-".join(f"w{k}{w:g}" for k, w in weights.items() if w != 1)
    sol_tag = "" if SOLUTION == "fading" else SOLUTION
    radii = jnp.geomspace(1e-3, 1.0, 13)
    plot_times = jnp.linspace(0.0, T, 11)
    all_results, by_distance, by_time = {}, {}, {}
    for n_nets in N_NETS:
        regions = training_points(n_nets, omega)
        n_int = sum(p["interior"].shape[0] for p in regions)
        n_other = sum(
            v.shape[0]
            for p in regions
            for k, v in p.items()
            if k != "interior" and v is not None
        )
        print(
            f"\n===== {n_nets} network(s), omega = {OMEGA_DEG} deg, {n_int} interior "
            f"and {n_other} initial, boundary and matching points ====="
        )
        title = " ".join(
            filter(None, (TITLE, sol_tag, f"omega {OMEGA_DEG} split {n_nets}"))
        )
        configs = models(n_nets)
        results, run_dir = compare_models(
            configs,
            TRAIN,
            loss=lambda model, regions=regions: split_loss(model, regions, omega),
            predict_fn=lambda model: model(eval_pts)[:, 0],
            u_exact=u_exact,
            out_dir=OUT_DIR,
            title=title,
            problem=dict(
                omega_deg=OMEGA_DEG,
                t_end=T,
                solution=SOLUTION,
                n_eval=N_EVAL,
                n_t_eval=N_T_EVAL,
                n_nets=n_nets,
                ratio=RATIO,
                hole=HOLE,
                n_interior=N_INTERIOR,
                n_initial=N_INITIAL,
                bc_density=BC_DENSITY,
                n_t=N_T,
                w_bc=W_BC,
                w_ic=W_IC,
                w_match=W_MATCH,
            ),
            metrics_fn=region_errors,
            run_name="-".join(
                filter(
                    None,
                    (
                        TRAIN.name,
                        f"split{n_nets}",
                        sol_tag,
                        w_tag,
                        f"omega{OMEGA_DEG}",
                    ),
                )
            ),
        )
        all_results[n_nets] = results

        by_distance[n_nets], by_time[n_nets] = {}, {}
        for name, config in configs.items():
            nets = [load_model(run_dir, name, config, seed) for seed in TRAIN.seeds]
            by_distance[n_nets][name] = jnp.stack(
                [error_by_distance(m, radii, times, omega) for m in nets]
            )
            by_time[n_nets][name] = jnp.stack(
                [error_by_time(m, xy, plot_times, omega) for m in nets]
            )

        def final_field(u):
            return jnp.full(X.shape, jnp.nan).at[mask].set(u[final])

        plot_fields(
            X,
            Y,
            final_field(u_exact),
            {name: final_field(median_prediction(r)) for name, r in results.items()},
            "x",
            "y",
            f"{title} t {T:g}",
            run_dir / "figs",
            cbar_label="u(x,y)",
            aspect="equal",
        )

    FIGS_DIR.mkdir(exist_ok=True)
    stem = "-".join(filter(None, ("split", sol_tag, w_tag, f"omega{OMEGA_DEG}")))
    plot_curves(
        radii,
        by_distance,
        "distance from the corner r",
        "relative L2 error at distance r",
        f"Heat equation ({SOLUTION}): error against distance from the corner, "
        f"ω = {OMEGA_DEG}°",
        FIGS_DIR / f"{stem}_error_vs_distance.pdf",
        x_scale="log",
    )
    plot_curves(
        plot_times,
        by_time,
        "time t",
        "relative L2 error at time t",
        f"Heat equation ({SOLUTION}): error against time, ω = {OMEGA_DEG}°",
        FIGS_DIR / f"{stem}_error_vs_time.pdf",
    )
    table = comparison_table(all_results)
    print("\n" + table)
    (FIGS_DIR / f"{stem}_summary.txt").write_text(table + "\n")


if __name__ == "__main__":
    main()
