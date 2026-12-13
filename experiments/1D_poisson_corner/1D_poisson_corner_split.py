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
from src.experiment import compare_models, load_model
from src.loss import dirichlet_loss
from src.metrics import n_params, rel_h1_errors
from src.quadrature import composite_gauss_legendre, graded_breaks
from src.utils import derivatives

OUT_DIR = Path(__file__).parent / "split"
FIGS_DIR = OUT_DIR / "figs"
TITLE = "1D Poisson corner"

# ---------- Settings ----------
ALPHA = 2 / 3
N_NETS = (1, 2, 3, 4, 5, 6)
RATIO = 0.25
HOLE = 0.125
OUT_POWER = 0.5
ENRICH = True
N_GRID = 400
W_BC = 1.0
W_MATCH = 1.0
N_EVAL = 1000
N_GRADED = 40
X_CORNER = 0.1
PIECES_NETS = 3

TRAIN = TrainConfig(
    stages=(Stage("soap", 5000, lr=3e-3, early_stop=False), Stage("lbfgs", 10000)),
    seeds=(0, 1, 2),
)

BASE = {
    "MLP": (48, lambda w: MLPConfig((1, w, w, w, 1))),
    "KANN_cheb_decay": (
        18,
        lambda w: KANNConfig(
            (1, w, w, w, 1),
            basis="cheb",
            basis_options=dict(degree=5, scale=2.0, decay=-2.0),
            input_options=dict(domain=(0.0, 1.0)),
        ),
    ),
}
LABELS = {"MLP": "MLP", "KANN_cheb_decay": "Chebyshev KAN"}


# ---------- Models ----------
def scale(k):
    return RATIO ** (OUT_POWER * k)


class SplitModel(nnx.Module):
    def __init__(self, nets, enrich=False):
        self.nets = nnx.List(nets)
        self.c = nnx.Param(jnp.zeros(())) if enrich else None

    def local(self, k):
        def u(p):
            out = scale(k) * self.nets[k](p)
            if self.c is not None and k == len(self.nets) - 1:
                out = out + self.c * (RATIO**k * p) ** ALPHA
            return out

        return u

    def region(self, k, pts):
        return self.local(k)(pts / RATIO**k)

    def __call__(self, pts):
        u = self.region(0, pts)
        for k in range(1, len(self.nets)):
            u = jnp.where(pts < HOLE * RATIO ** (k - 1), self.region(k, pts), u)
        return u


@dataclass(frozen=True)
class SplitConfig:
    net: ModelConfig
    n_nets: int

    def build(self, rngs):
        return SplitModel([self.net.build(rngs) for _ in range(self.n_nets)])


@dataclass(frozen=True)
class EnrichedSplitConfig:
    net: ModelConfig
    n_nets: int

    def build(self, rngs):
        nets = [self.net.build(rngs) for _ in range(self.n_nets)]
        return SplitModel(nets, enrich=True)


def width(n_nets, base_width, make):
    def size(w):
        return n_params(make(w).build(nnx.Rngs(0)))

    target = size(base_width)
    return min(range(2, base_width + 1), key=lambda w: abs(n_nets * size(w) - target))


def models(n_nets):
    config = EnrichedSplitConfig if ENRICH else SplitConfig
    return {
        name: config(make(width(n_nets, base_width, make)), n_nets)
        for name, (base_width, make) in BASE.items()
    }


# ---------- Problem ----------
def exact_solution(x):
    return x**ALPHA * (1 - x)


def exact_grad(x):
    return ALPHA * x ** (ALPHA - 1) * (1 - x) - x**ALPHA


def f(x):
    return ALPHA * (1 - ALPHA) * x ** (ALPHA - 2) + ALPHA * (ALPHA + 1) * x ** (
        ALPHA - 1
    )


def residual(u_k, k, pts):
    _, _, H = derivatives(u_k, pts, order=2)
    return -H[:, 0, 0] - RATIO ** (2 * k) * f(RATIO**k * pts[:, 0])


# ---------- Points and loss ----------
def training_points(n_nets):
    n = N_GRID // n_nets
    regions = []
    for k in range(n_nets):
        lo = 0.0 if k == n_nets - 1 else HOLE
        xi = lo + (1.0 - lo) * (jnp.arange(n) + 0.5) / n
        regions.append(xi[:, None])
    return regions


def split_loss(model, regions):
    one, zero, hole = jnp.ones((1, 1)), jnp.zeros((1, 1)), jnp.full((1, 1), HOLE)
    total = 0.0
    for k, pts in enumerate(regions):
        u_k = model.local(k)
        loss = jnp.mean(residual(u_k, k, pts) ** 2)

        if k == 0:
            loss += W_BC * dirichlet_loss(u_k, one, exact_solution(1.0))
        else:
            u_outer = model.region(k - 1, one * RATIO**k)[:, 0]
            loss += W_MATCH * dirichlet_loss(u_k, one, u_outer)

        if k == len(regions) - 1:
            loss += W_BC * dirichlet_loss(u_k, zero, exact_solution(0.0))
        else:
            u_inner = model.region(k + 1, hole * RATIO**k)[:, 0]
            loss += W_MATCH * dirichlet_loss(u_k, hole, u_inner)

        total += loss / scale(k) ** 2
    return total


# ---------- Comparison ----------
def pointwise_error(model, x):
    u = model(x[:, None])[:, 0]
    return jnp.abs(u - exact_solution(x)) / jnp.abs(exact_solution(x))


def plot_error_by_x(curves, x, filename):
    colors = plt.get_cmap("viridis")(jnp.linspace(0.0, 0.85, len(curves)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, (name, label) in zip(axes, LABELS.items()):
        for color, (n_nets, by_model) in zip(colors, curves.items()):
            c = by_model[name]
            ax.plot(
                x,
                jnp.median(c, axis=0),
                color=color,
                lw=1.8,
                ls="--" if n_nets == 1 else "-",
                label="1 network" if n_nets == 1 else f"{n_nets} nested networks",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(label)
        ax.set_xlabel("x")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("relative error |u - u_exact| / |u_exact|")
    enriched = ", enriched innermost network" if ENRICH else ""
    fig.suptitle(
        f"1D Poisson with u = x^{ALPHA:.3g} (1 - x){enriched}: error against x"
    )
    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pieces(model, n_nets, label, filename):
    colors = plt.get_cmap("viridis")(jnp.linspace(0.0, 0.85, n_nets))
    fig, (ax_u, ax_e) = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True)
    x_all = jnp.geomspace(1e-6, 1.0, 400)
    ax_u.plot(x_all, exact_solution(x_all), color="black", lw=1, label="exact")
    for k in range(n_nets):
        lo = 1e-6 if k == n_nets - 1 else HOLE * RATIO**k
        x = jnp.geomspace(lo, RATIO**k, 200)
        u = model.region(k, x[:, None])[:, 0]
        ax_u.plot(x, u, color=colors[k], lw=2.5, alpha=0.6, label=f"network {k}")
        ax_e.plot(
            x, jnp.abs(u - exact_solution(x)) / exact_solution(x), color=colors[k]
        )
        if k > 0:
            for ax in (ax_u, ax_e):
                ax.axvline(HOLE * RATIO ** (k - 1), color="gray", lw=0.8, ls=":")
    ax_u.set_xscale("log")
    ax_u.set_ylabel("u")
    ax_u.legend(frameon=False, fontsize=9)
    ax_u.set_title(f"{label}, {n_nets} nested networks: each network on its own part")
    ax_e.set_yscale("log")
    ax_e.set_xlabel("x (dotted: where the model switches network)")
    ax_e.set_ylabel("relative error")
    for ax in (ax_u, ax_e):
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def comparison_table(all_results):
    header = (
        f"{'model':<18}{'networks':>9}{'params':>8}{'rel L2':>12}{'L2 quad':>12}"
        f"{'H1 semi':>12}{f'x < {X_CORNER:g}':>12}{'time [s]':>10}"
        + (f"{'c':>12}" if ENRICH else "")
    )
    lines = ["median over seeds", "", header, "-" * len(header)]
    for name in LABELS:
        for n_nets, results in all_results.items():
            runs = results[name]
            rel, time = (
                float(jnp.median(jnp.array([r[k] for r in runs])))
                for k in ("rel_l2", "train_time")
            )
            l2, h1, corner = (
                float(jnp.median(jnp.array([r["metrics"][k] for r in runs])))
                for k in ("l2_quad", "h1_semi", "corner")
            )
            c = (
                f"{float(jnp.median(jnp.array([r['metrics']['c'] for r in runs]))):>12.6f}"
                if ENRICH
                else ""
            )
            lines.append(
                f"{name:<18}{n_nets:>9}{runs[0]['n_params']:>8}{rel:>12.3e}"
                f"{l2:>12.3e}{h1:>12.3e}{corner:>12.3e}{time:>10.0f}" + c
            )
    return "\n".join(lines)


def main():
    x = jnp.linspace(0.0, 1.0, N_EVAL)
    xq, wq = composite_gauss_legendre(graded_breaks(0.0, 1.0, N_EVAL, N_GRADED))
    near = xq < X_CORNER

    def error_norms(model):
        u, g = derivatives(model, xq[:, None], order=1)
        u_ex = exact_solution(xq)
        errors = rel_h1_errors(u, u_ex, g[:, 0], exact_grad(xq), wq)
        e2 = jnp.sum(wq[near] * (u[near] - u_ex[near]) ** 2)
        corner = float(jnp.sqrt(e2 / jnp.sum(wq[near] * u_ex[near] ** 2)))
        out = dict(l2_quad=errors["l2_quad"], h1_semi=errors["h1_semi"], corner=corner)
        if model.c is not None:
            out["c"] = float(model.c[...])
        return out

    weights = dict(bc=W_BC, m=W_MATCH)
    w_tag = "-".join(f"w{k}{w:g}" for k, w in weights.items() if w != 1)
    p_tag = "" if OUT_POWER == 0.5 else f"p{OUT_POWER:.3g}"
    e_tag = "enrich" if ENRICH else ""
    stem = "-".join(filter(None, ("split", f"a{ALPHA:.3g}", e_tag, p_tag, w_tag)))
    x_plot = jnp.geomspace(1e-6, 0.5, 300)
    all_results, curves = {}, {}
    for n_nets in N_NETS:
        regions = training_points(n_nets)
        configs = models(n_nets)
        print(
            f"\n===== {n_nets} network(s), {sum(r.shape[0] for r in regions)} "
            f"interior points ====="
        )
        results, run_dir = compare_models(
            configs,
            TRAIN,
            loss=lambda model, regions=regions: split_loss(model, regions),
            predict_fn=lambda model: model(x[:, None])[:, 0],
            u_exact=exact_solution(x),
            out_dir=OUT_DIR,
            title=" ".join(filter(None, (TITLE, f"split {n_nets}", e_tag))),
            problem=dict(
                alpha=ALPHA,
                n_nets=n_nets,
                ratio=RATIO,
                hole=HOLE,
                out_power=OUT_POWER,
                enrich=ENRICH,
                n_grid=N_GRID,
                n_eval=N_EVAL,
                w_bc=W_BC,
                w_match=W_MATCH,
            ),
            metrics_fn=error_norms,
            run_name="-".join(
                filter(
                    None,
                    (
                        TRAIN.name,
                        f"split{n_nets}",
                        f"a{ALPHA:.3g}",
                        e_tag,
                        p_tag,
                        w_tag,
                    ),
                )
            ),
            x=x,
        )
        all_results[n_nets] = results

        curves[n_nets] = {}
        for name, config in configs.items():
            nets = [load_model(run_dir, name, config, seed) for seed in TRAIN.seeds]
            curves[n_nets][name] = jnp.stack([pointwise_error(m, x_plot) for m in nets])
            if n_nets == PIECES_NETS:
                FIGS_DIR.mkdir(parents=True, exist_ok=True)
                plot_pieces(
                    nets[0],
                    n_nets,
                    LABELS[name],
                    FIGS_DIR / f"{stem}_pieces_{name}_seed{TRAIN.seeds[0]}.pdf",
                )

    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    plot_error_by_x(curves, x_plot, FIGS_DIR / f"{stem}_error_vs_x.pdf")
    table = comparison_table(all_results)
    print("\n" + table)
    (FIGS_DIR / f"{stem}_summary.txt").write_text(table + "\n")


if __name__ == "__main__":
    main()
