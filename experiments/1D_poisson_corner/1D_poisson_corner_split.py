import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax.numpy as jnp

from src.config import (
    KANNConfig,
    MLPConfig,
    SplitConfig,
    Stage,
    TrainConfig,
    split_width,
)
from src.experiment import compare_models, load_models, split_table
from src.loss import split_loss
from src.metrics import rel_h1_errors, rel_l2_quad, rel_pointwise_error
from src.plotting import plot_split_curves, plot_split_pieces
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
ENRICH = "all"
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
def models(n_nets):
    return {
        name: SplitConfig(
            make(split_width(make, n_nets, base_width)),
            n_nets,
            RATIO,
            HOLE,
            out_power=OUT_POWER,
            enrich=ENRICH,
            singular=singular,
        )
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


def singular(x):
    return x[:, 0] ** ALPHA


def residual(u_k, k, pts):
    _, _, H = derivatives(u_k, pts, order=2)
    return -H[:, 0, 0] - RATIO ** (2 * k) * f(RATIO**k * pts[:, 0])


def training_points(n_nets):
    n = N_GRID // n_nets
    one, zero, hole = jnp.ones((1, 1)), jnp.zeros((1, 1)), jnp.full((1, 1), HOLE)
    regions = []
    for k in range(n_nets):
        innermost = k == n_nets - 1
        lo = 0.0 if innermost else HOLE
        dirichlet = []
        if k == 0:
            dirichlet.append((one, exact_solution(1.0), W_BC))
        if innermost:
            dirichlet.append((zero, exact_solution(0.0), W_BC))
        regions.append(
            dict(
                interior=(lo + (1.0 - lo) * (jnp.arange(n) + 0.5) / n)[:, None],
                dirichlet=dirichlet,
                outer=one,
                inner=None if innermost else hole,
            )
        )
    return regions


def main():
    x = jnp.linspace(0.0, 1.0, N_EVAL)
    xq, wq = composite_gauss_legendre(graded_breaks(0.0, 1.0, N_EVAL, N_GRADED))
    near = xq < X_CORNER

    def error_norms(model):
        u, g = derivatives(model, xq[:, None], order=1)
        u_ex = exact_solution(xq)
        errors = rel_h1_errors(u, u_ex, g[:, 0], exact_grad(xq), wq)
        out = dict(
            l2_quad=errors["l2_quad"],
            h1_semi=errors["h1_semi"],
            corner=rel_l2_quad(u[near], u_ex[near], wq[near]),
        )
        if model.c is not None:
            out["c"] = float(model.c[...])
        return out

    weights = dict(bc=W_BC, m=W_MATCH)
    w_tag = "-".join(f"w{k}{w:g}" for k, w in weights.items() if w != 1)
    p_tag = "" if OUT_POWER == 0.5 else f"p{OUT_POWER:.3g}"
    e_tag = {None: "", "inner": "enrich", "all": "enrichall"}[ENRICH]
    stem = "-".join(filter(None, ("split", f"a{ALPHA:.3g}", e_tag, p_tag, w_tag)))
    x_plot = jnp.geomspace(1e-6, 0.5, 300)
    all_results, curves = {}, {}
    for n_nets in N_NETS:
        regions = training_points(n_nets)
        configs = models(n_nets)
        print(
            f"\n===== {n_nets} network(s), {sum(r['interior'].shape[0] for r in regions)} "
            f"interior points ====="
        )
        results, run_dir = compare_models(
            configs,
            TRAIN,
            loss=lambda model, regions=regions: split_loss(
                model, regions, residual, W_MATCH
            ),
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
            nets = load_models(run_dir, name, config, TRAIN.seeds)
            curves[n_nets][name] = jnp.stack(
                [
                    rel_pointwise_error(
                        m(x_plot[:, None])[:, 0], exact_solution(x_plot)
                    )
                    for m in nets
                ]
            )
            if n_nets == PIECES_NETS:
                FIGS_DIR.mkdir(parents=True, exist_ok=True)
                plot_split_pieces(
                    nets[0],
                    exact_solution,
                    LABELS[name],
                    FIGS_DIR / f"{stem}_pieces_{name}_seed{TRAIN.seeds[0]}.pdf",
                )

    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    enriched = {None: "", "inner": ", enriched innermost network", "all": ", enriched"}
    plot_split_curves(
        x_plot,
        curves,
        LABELS,
        "x",
        "relative error |u - u_exact| / |u_exact|",
        f"1D Poisson with u = x^{ALPHA:.3g} (1 - x){enriched[ENRICH]}: error against x",
        FIGS_DIR / f"{stem}_error_vs_x.pdf",
        x_scale="log",
        band=False,
        markers=False,
    )
    columns = [
        ("rel L2", "rel_l2", "12.3e"),
        ("L2 quad", "l2_quad", "12.3e"),
        ("H1 semi", "h1_semi", "12.3e"),
        (f"x < {X_CORNER:g}", "corner", "12.3e"),
        ("time [s]", "train_time", "10.0f"),
    ]
    if ENRICH:
        columns.append(("c", "c", "12.6f"))
    table = split_table(all_results, LABELS, columns)
    print("\n" + table)
    (FIGS_DIR / f"{stem}_summary.txt").write_text(table + "\n")


if __name__ == "__main__":
    main()
