import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax.numpy as jnp

from src.config import (
    GradedCollocation,  # noqa: F401
    GridCollocation,  # noqa: F401
    KANNConfig,
    MLPConfig,
    PatchCollocation,
    RADCollocation,
    RandomCollocation,  # noqa: F401
    Stage,
    TrainConfig,
)
from src.experiment import compare_models, median_prediction
from src.loss import dirichlet_loss, loss_fn
from src.plotting import plot_fields, plot_solution_grid
from src.sampling import Domain, segment_points
from src.utils import derivatives, laplacian

OUT_DIR = Path(__file__).parent / "single"
TITLE = "2D Laplace corner"
pi = jnp.pi

# ---------- Settings ----------
X_MIN, X_MAX = -1.0, 1.0
Y_MIN, Y_MAX = -1.0, 1.0
COLLOCATION = PatchCollocation(n=62, n_r=14, n_theta=22)
N_EVAL = 128
BC_DENSITY = 75
BC_BETA = 1.0
OMEGA_DEG = 270

TRAIN = TrainConfig(
    stages=(Stage("soap", 6000, lr=1e-3, early_stop=False), Stage("lbfgs", 10000)),
    seeds=(0, 1, 2),
)

MODELS = {
    "MLP": MLPConfig((2, 96, 96, 96, 1)),
    "KANN_cheb_decay": KANNConfig(
        (2, 36, 36, 36, 1),
        basis="cheb",
        basis_options=dict(degree=5, scale=2.0, decay=-2.0),
        input_options=dict(domain=((X_MIN, Y_MIN), (X_MAX, Y_MAX))),
    ),
}


# ---------- Problem ----------
def polar(x, y):
    """r and theta, with theta in [0, 2 pi) measured from the positive x-axis."""
    r = jnp.sqrt(x**2 + y**2)
    theta = jnp.mod(jnp.arctan2(y, x), 2 * pi)
    return r, theta


def in_domain(x, y, omega):
    _, theta = polar(x, y)
    return theta <= omega + 1e-6  # tolerance keeps points on the theta = omega edge


def exact_solution(x, y, omega):
    lam = pi / omega
    r, theta = polar(x, y)
    return r**lam * jnp.sin(lam * theta)


def residual(model, pts):
    u, g, H = derivatives(model, pts, order=2)
    return -laplacian(H)


def boundary_points(omega, density, beta=1.0):
    """The outer square where theta <= omega, plus the two edges meeting at the
    corner, whose points are packed toward it for beta > 1."""
    corners = [
        (X_MAX, Y_MIN),
        (X_MAX, Y_MAX),
        (X_MIN, Y_MAX),
        (X_MIN, Y_MIN),
        (X_MAX, Y_MIN),
    ]
    outer = jnp.concatenate(
        [
            segment_points(a, b, density=density, endpoint=False)
            for a, b in zip(corners, corners[1:])
        ]
    )
    _, theta = polar(outer[:, 0], outer[:, 1])
    outer = outer[(theta > 1e-6) & (theta < omega - 1e-6)]
    c, s = float(jnp.cos(omega)), float(jnp.sin(omega))
    exit_r = 1.0 / max(abs(c), abs(s))
    edge_0 = segment_points((0.0, 0.0), (X_MAX, 0.0), density=density, beta=beta)
    edge_omega = segment_points(
        (0.0, 0.0),
        (exit_r * c, exit_r * s),
        n=max(2, round(exit_r * density)) + 1,
        beta=beta,
    )[1:]
    return jnp.concatenate([outer, edge_0, edge_omega])


def square_radius(theta):
    """Distance from the corner to the edge of the square along angle theta."""
    return 1.0 / jnp.maximum(jnp.abs(jnp.cos(theta)), jnp.abs(jnp.sin(theta)))


def domain(omega):
    """The square minus the wedge theta > omega, seen in polar coordinates from
    the corner for graded points."""
    return Domain(
        lo=(X_MIN, Y_MIN),
        hi=(X_MAX, Y_MAX),
        inside=lambda x, y: in_domain(x, y, omega),
        center=(0.0, 0.0),
        theta_range=(0.0, omega),
        r_max_fn=square_radius,
    )


def main():
    omega = OMEGA_DEG * pi / 180
    title = f"{TITLE} omega {OMEGA_DEG}"
    pts, weights = COLLOCATION.points(domain(omega))
    resampler = (
        COLLOCATION.resampler(domain(omega), residual)
        if isinstance(COLLOCATION, RADCollocation)
        else None
    )

    xg = jnp.linspace(X_MIN, X_MAX, N_EVAL)
    yg = jnp.linspace(Y_MIN, Y_MAX, N_EVAL)
    X, Y = jnp.meshgrid(xg, yg, indexing="ij")
    mask = in_domain(X, Y, omega)
    eval_pts = jnp.stack([X[mask], Y[mask]], axis=-1)

    bc_pts = boundary_points(omega, BC_DENSITY, BC_BETA)
    bc_vals = exact_solution(bc_pts[:, 0], bc_pts[:, 1], omega)
    print(
        f"omega = {OMEGA_DEG} deg, lambda = {float(pi / omega):.3f}, "
        f"{pts.shape[0]} interior ({COLLOCATION}) and {bc_pts.shape[0]} boundary points"
    )
    bc_tag = "" if BC_BETA == 1 else f"bcb{BC_BETA:g}"
    run_name = "-".join(
        filter(None, (TRAIN.name, COLLOCATION.tag, bc_tag, f"omega{OMEGA_DEG}"))
    )

    results, run_dir = compare_models(
        MODELS,
        TRAIN,
        loss=lambda model, pts=pts: loss_fn(
            model,
            pts,
            residual,
            bc_fn=lambda m: dirichlet_loss(m, bc_pts, bc_vals),
            weights=weights,
        ),
        predict_fn=lambda model: model(eval_pts)[:, 0],
        u_exact=exact_solution(eval_pts[:, 0], eval_pts[:, 1], omega),
        out_dir=OUT_DIR,
        title=title,
        problem=dict(
            omega_deg=OMEGA_DEG, n_eval=N_EVAL, bc_density=BC_DENSITY, bc_beta=BC_BETA
        ),
        collocation=COLLOCATION,
        resampler=resampler,
        run_name=run_name,
    )

    # ---------- Plotting ----------
    fields = {
        name: jnp.full(X.shape, jnp.nan).at[mask].set(median_prediction(runs))
        for name, runs in results.items()
    }

    U_exact = jnp.where(mask, exact_solution(X, Y, omega), jnp.nan)
    figs = run_dir / "figs"

    j = 3 * N_EVAL // 4
    plot_solution_grid(
        xg,
        U_exact[:, j],
        {n: U[:, j] for n, U in fields.items()},
        "x",
        f"u(x, y = {float(yg[j]):.2f})",
        f"{title} at y = {float(yg[j]):.2f}",
        str(figs / f"{title.replace(' ', '_')}_slice.pdf"),
    )

    plot_fields(
        X,
        Y,
        U_exact,
        fields,
        "x",
        "y",
        title,
        figs,
        cbar_label="u(x,y)",
        aspect="equal",
    )


if __name__ == "__main__":
    main()
