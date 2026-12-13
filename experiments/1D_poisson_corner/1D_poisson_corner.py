import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax.numpy as jnp

from src.config import GridCollocation, KANNConfig, MLPConfig, Stage, TrainConfig
from src.experiment import compare_models
from src.loss import dirichlet_loss, loss_fn, ritz_loss
from src.metrics import rel_h1_errors
from src.pinns import HardConstraint
from src.quadrature import composite_gauss_legendre, graded_breaks
from src.sampling import Domain
from src.utils import derivatives, laplacian

OUT_DIR = Path(__file__).parent
TITLE = "1D Poisson corner"

# ---------- Settings ----------
X_MIN, X_MAX = 0.0, 1.0
ALPHA = 2 / 3
N_GRID = 800
POINTS = "gauss"
N_GRADED_TRAIN = 20
N_EVAL = 1000
N_GRADED = 40

BC = "soft"
HARD_BC_POWER = 1.0

LOSS = "ritz"
W_BC = 1.0

TRAIN = TrainConfig(
    stages=(Stage("soap", 5000, lr=3e-3, early_stop=False), Stage("lbfgs", 10000)),
    seeds=(0, 1, 2),
)

CHEB = dict(degree=5, scale=2.0)
INPUT = dict(domain=(X_MIN, X_MAX))
MODELS = {
    "MLP": MLPConfig((1, 48, 48, 48, 1)),
    "KANN_spline": KANNConfig(
        (1, 16, 16, 16, 1),
        basis="bspline",
        basis_options=dict(scale=2.0),
        input_options=INPUT,
    ),
    "KANN_cheb": KANNConfig(
        (1, 18, 18, 18, 1), basis="cheb", basis_options=CHEB, input_options=INPUT
    ),
    "KANN_cheb_decay": KANNConfig(
        (1, 18, 18, 18, 1),
        basis="cheb",
        basis_options={**CHEB, "decay": -2.0},
        input_options=INPUT,
    ),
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


def residual(model, pts):
    u, g, H = derivatives(model, pts, order=2)
    return -laplacian(H) - f(pts[:, 0])


def energy(model, pts):
    u, g = derivatives(model, pts, order=1)
    return 0.5 * g[:, 0] ** 2 - f(pts[:, 0]) * u


def hard_bc(net, p=None):
    p = HARD_BC_POWER if p is None else p
    peak = (p / (p + 1)) ** p / (p + 1)
    return HardConstraint(net, phi=lambda x: x**p * (1.0 - x) / peak)


def collocation_points():
    if POINTS == "gauss":
        breaks = graded_breaks(X_MIN, X_MAX, N_GRID // 5, N_GRADED_TRAIN)
        x, w = composite_gauss_legendre(breaks)
        return x[:, None], w
    pts, weights = GridCollocation(n=N_GRID + 1).points(Domain((X_MIN,), (X_MAX,)))
    return pts[pts[:, 0] > X_MIN], weights


def main():
    if BC not in ("soft", "hard"):
        raise ValueError(f'BC must be "soft" or "hard", not {BC!r}')
    if LOSS not in ("residual", "ritz"):
        raise ValueError(f'LOSS must be "residual" or "ritz", not {LOSS!r}')
    if POINTS not in ("grid", "gauss"):
        raise ValueError(f'POINTS must be "grid" or "gauss", not {POINTS!r}')
    hard = BC == "hard"
    pts, weights = collocation_points()
    x = jnp.linspace(X_MIN, X_MAX, N_EVAL)
    eval_pts = x[:, None]
    xq, wq = composite_gauss_legendre(graded_breaks(X_MIN, X_MAX, N_EVAL, N_GRADED))

    def error_norms(model):
        u, g = derivatives(model, xq[:, None], order=1)
        return rel_h1_errors(u, exact_solution(xq), g[:, 0], exact_grad(xq), wq)

    bc_pts = jnp.array([[X_MIN], [X_MAX]])
    if hard:
        bc = dict(hard_constraints=True)
    else:
        bc = dict(bc_fn=lambda m: dirichlet_loss(m, bc_pts), w_bc=W_BC)

    def loss(model):
        if LOSS == "ritz":
            return ritz_loss(model, pts, energy, weights=weights, **bc)
        return loss_fn(model, pts, residual, weights=weights, **bc)

    bc_tag = f"hardbc-p{HARD_BC_POWER:g}" if hard else "softbc"
    if not hard and W_BC != 1:
        bc_tag += f"-w{W_BC:g}"
    points_tag = "" if POINTS == "grid" else f"-{POINTS}"
    loss_tag = "" if LOSS == "residual" else f"-{LOSS}"
    run_name = f"{TRAIN.name}-a{ALPHA:.3g}-{bc_tag}-n{N_GRID}{points_tag}{loss_tag}"

    compare_models(
        MODELS,
        TRAIN,
        loss,
        predict_fn=lambda model: model(eval_pts)[:, 0],
        u_exact=exact_solution(x),
        out_dir=OUT_DIR,
        title=TITLE,
        problem=dict(
            domain=(X_MIN, X_MAX),
            alpha=ALPHA,
            n_grid=N_GRID,
            points=POINTS,
            n_graded_train=N_GRADED_TRAIN if POINTS == "gauss" else None,
            n_eval=N_EVAL,
            bc=BC,
            hard_bc_power=HARD_BC_POWER if hard else None,
            loss=LOSS,
            w_bc=None if hard else W_BC,
        ),
        run_name=run_name,
        wrap=hard_bc if hard else None,
        metrics_fn=error_norms,
        x=x,
        x_label="x",
        y_label="u(x)",
    )


if __name__ == "__main__":
    main()
