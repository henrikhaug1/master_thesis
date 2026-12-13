"""Damped oscillator: m u'' + mu u' + k u = 0 on [0, 10], u(0) = 1, u'(0) = 0."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax.numpy as jnp

from src.config import GridCollocation, KANNConfig, MLPConfig, Stage, TrainConfig
from src.experiment import compare_models
from src.loss import loss_fn
from src.sampling import Domain
from src.utils import derivatives

OUT_DIR = Path(__file__).parent
TITLE = "1D Oscillator"

# ---------- Settings ----------
M, MU, K = 1.0, 0.4, 4.0  # mass, damping, stiffness
T_MIN, T_MAX = 0.0, 10.0
COLLOCATION = GridCollocation(n=200)  # interior points; see src.config for others
N_EVAL = 1000  # where the error is measured; only the endpoints are collocation points

TRAIN = TrainConfig(
    stages=(Stage("soap", 5000, lr=1e-3, early_stop=False), Stage("lbfgs", 10000)),
    seeds=(0, 1, 2),
)

CHEB = dict(degree=5, scale=2.0)
INPUT = dict(domain=(T_MIN, T_MAX))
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
def exact_solution(t):
    """Underdamped solution; the sine term is what makes u'(0) = 0."""
    w = jnp.sqrt(4 * M * K - MU**2) / (2 * M)
    decay = MU / (2 * M)
    return jnp.exp(-decay * t) * (jnp.cos(w * t) + decay / w * jnp.sin(w * t))


def residual(model, pts):
    u, g, H = derivatives(model, pts, order=2)
    return M * H[:, 0, 0] + MU * g[:, 0] + K * u


def ic_fn(model, t0=jnp.array([[T_MIN]]), u0=1.0, v0=0.0):
    u, g = derivatives(model, t0, order=1)
    return jnp.mean((u - u0) ** 2) + jnp.mean((g[:, 0] - v0) ** 2)


def main():
    pts, weights = COLLOCATION.points(Domain((T_MIN,), (T_MAX,)))
    t = jnp.linspace(T_MIN, T_MAX, N_EVAL)
    eval_pts = t[:, None]

    compare_models(
        MODELS,
        TRAIN,
        loss=lambda model: loss_fn(model, pts, residual, ic_fn, weights=weights),
        predict_fn=lambda model: model(eval_pts)[:, 0],
        u_exact=exact_solution(t),
        out_dir=OUT_DIR,
        title=TITLE,
        problem=dict(
            m=M,
            mu=MU,
            k=K,
            domain=(T_MIN, T_MAX),
            n_eval=N_EVAL,
        ),
        collocation=COLLOCATION,
        x=t,
        x_label="t",
        y_label="u(t)",
    )


if __name__ == "__main__":
    main()
