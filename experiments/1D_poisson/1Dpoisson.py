"""1D Poisson: -u'' = pi^2 sin(pi x) on [0, 1], u(0) = u(1) = 0. Exact: u = sin(pi x)."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax.numpy as jnp

from src.config import GridCollocation, KANNConfig, MLPConfig, Stage, TrainConfig
from src.experiment import compare_models
from src.loss import dirichlet_loss, loss_fn
from src.pinns import HardConstraint
from src.sampling import Domain
from src.utils import derivatives, laplacian

OUT_DIR = Path(__file__).parent
TITLE = "1D Poisson"
pi = jnp.pi

# ---------- Settings ----------
X_MIN, X_MAX = 0.0, 1.0
COLLOCATION = GridCollocation(n=200)  # interior points; see src.config for others
N_EVAL = 1000  # where the error is measured; only the endpoints are collocation points
HARD_BC = True  # impose u(0) = u(1) = 0 exactly instead of as a loss term

TRAIN = TrainConfig(
    stages=(Stage("soap", 5000, lr=3e-3, early_stop=False), Stage("lbfgs", 10000)),
    seeds=(0, 1, 2),
)

CHEB = dict(degree=5, scale=2.0)
INPUT = dict(domain=(X_MIN, X_MAX))
# Widths give every model about as many parameters as the MLP.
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
    return jnp.sin(pi * x)


def f(x):
    return (pi**2) * jnp.sin(pi * x)


def residual(model, pts):
    u, g, H = derivatives(model, pts, order=2)
    return -laplacian(H) - f(pts[:, 0])


def hard_bc(net):
    """u = 4x(1-x) * N(x), so u(0) = u(1) = 0 exactly."""
    return HardConstraint(net, phi=lambda x: 4.0 * x * (1.0 - x))


def main():
    pts, weights = COLLOCATION.points(Domain((X_MIN,), (X_MAX,)))
    x = jnp.linspace(X_MIN, X_MAX, N_EVAL)
    eval_pts = x[:, None]

    def loss(model):
        if HARD_BC:
            return loss_fn(model, pts, residual, hard_constraints=True, weights=weights)
        bc_pts = jnp.array([[X_MIN], [X_MAX]])
        return loss_fn(
            model,
            pts,
            residual,
            bc_fn=lambda m: dirichlet_loss(m, bc_pts),
            weights=weights,
        )

    compare_models(
        MODELS,
        TRAIN,
        loss,
        predict_fn=lambda model: model(eval_pts)[:, 0],
        u_exact=exact_solution(x),
        out_dir=OUT_DIR,
        title=TITLE,
        problem=dict(domain=(X_MIN, X_MAX), n_eval=N_EVAL, hard_bc=HARD_BC),
        collocation=COLLOCATION,
        wrap=hard_bc if HARD_BC else None,
        x=x,
        x_label="x",
        y_label="u(x)",
    )


if __name__ == "__main__":
    main()
