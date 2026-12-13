"""The corner problem of 2D_poisson_L_shape.py with u = 0 imposed exactly on
the two edges that meet at the corner, instead of as a loss term.

The network is wrapped as u = phi * net, with

    phi = r^PHI_ALPHA * 4 theta (omega - theta) / omega^2,

r and theta measured from the corner. phi is smooth inside the domain and zero
on theta = 0 and theta = omega, so u = 0 there whatever the network does. The
outer square keeps its soft Dirichlet term: its data is smooth, and imposing
it exactly would need a lifting of the boundary values into the domain.

PHI_ALPHA sets how phi vanishes at the corner, where u ~ r^lambda:
    1   vanishes like a distance, so net = u / phi ~ r^(lambda - 1) is
        unbounded at the corner for omega > 180 degrees;
    0.5 keeps net bounded for every omega up to 360 degrees, as lambda >= 1/2,
        without using the lambda of the problem at hand.

Everything else -- settings, models, training, evaluation -- comes from
2D_poisson_L_shape.py, so the runs compare directly with its grid runs.
"""

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax.numpy as jnp  # noqa: E402

from src.config import GridCollocation  # noqa: E402
from src.experiment import compare_models, median_prediction  # noqa: E402
from src.loss import dirichlet_loss, loss_fn  # noqa: E402
from src.pinns import HardConstraint  # noqa: E402
from src.plotting import plot_fields, plot_solution_grid  # noqa: E402

OUT_DIR = Path(__file__).parent

# The experiment's file name starts with a digit, so it is loaded by path.
_spec = importlib.util.spec_from_file_location(
    "lshape", OUT_DIR / "2D_poisson_L_shape.py"
)
lshape = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lshape)

pi = jnp.pi

# ---------- Settings ----------
OMEGA_DEG = 270  # the L; lambda = 2/3
PHI_ALPHA = 0.5  # see the module docstring
COLLOCATION = GridCollocation(n=64)  # as the baseline runs of 2D_poisson_L_shape.py


def corner_phi(omega, alpha):
    """phi(x) of HardConstraint: zero on the edges theta = 0 and theta = omega,
    with an angular factor peaking at 1 halfway between them."""

    def phi(x):
        r, theta = lshape.polar(x[:, 0], x[:, 1])
        return (r**alpha * 4 * theta * (omega - theta) / omega**2)[:, None]

    return phi


def outer_boundary_points(omega, density):
    """The boundary points of 2D_poisson_L_shape.py on the outer square only:
    those on the corner edges, the corner included, are imposed by phi."""
    pts = lshape.boundary_points(omega, density)
    _, theta = lshape.polar(pts[:, 0], pts[:, 1])
    r = jnp.linalg.norm(pts, axis=1)
    return pts[(r > 1e-12) & (theta > 1e-6) & (theta < omega - 1e-6)]


def main():
    omega = OMEGA_DEG * pi / 180
    title = f"{lshape.TITLE} hard bc omega {OMEGA_DEG}"

    pts, weights = COLLOCATION.points(lshape.domain(omega))

    xg = jnp.linspace(lshape.X_MIN, lshape.X_MAX, lshape.N_EVAL)
    yg = jnp.linspace(lshape.Y_MIN, lshape.Y_MAX, lshape.N_EVAL)
    X, Y = jnp.meshgrid(xg, yg, indexing="ij")
    mask = lshape.in_domain(X, Y, omega)
    eval_pts = jnp.stack([X[mask], Y[mask]], axis=-1)

    bc_pts = outer_boundary_points(omega, lshape.BC_DENSITY)
    bc_vals = lshape.exact_solution(bc_pts[:, 0], bc_pts[:, 1], omega)
    print(
        f"omega = {OMEGA_DEG} deg, lambda = {float(pi / omega):.3f}, "
        f"phi = r^{PHI_ALPHA:g} * angle, {pts.shape[0]} interior ({COLLOCATION}) "
        f"and {bc_pts.shape[0]} outer boundary points"
    )

    def hard_bc(net):
        return HardConstraint(net, phi=corner_phi(omega, PHI_ALPHA))

    results, run_dir = compare_models(
        lshape.MODELS,
        lshape.TRAIN,
        loss=lambda model: loss_fn(
            model,
            pts,
            lshape.residual,
            bc_fn=lambda m: dirichlet_loss(m, bc_pts, bc_vals),
            weights=weights,
        ),
        predict_fn=lambda model: model(eval_pts)[:, 0],
        u_exact=lshape.exact_solution(eval_pts[:, 0], eval_pts[:, 1], omega),
        out_dir=OUT_DIR,
        title=title,
        problem=dict(
            omega_deg=OMEGA_DEG,
            n_eval=lshape.N_EVAL,
            bc_density=lshape.BC_DENSITY,
            hard_bc="corner edges",
            phi_alpha=PHI_ALPHA,
        ),
        collocation=COLLOCATION,
        wrap=hard_bc,
        # "hardbc" ahead of "omega" keeps these runs out of plot_omega.py's
        # f"{RUNS[...]}-omega*" and out of the soft-constraint runs' folders.
        run_name="-".join(
            filter(
                None,
                (
                    lshape.TRAIN.name,
                    COLLOCATION.tag,
                    f"hardbc-a{PHI_ALPHA:g}",
                    f"omega{OMEGA_DEG}",
                ),
            )
        ),
    )

    # ---------- Plotting ----------
    # As in 2D_poisson_L_shape.py: predictions only exist inside the domain.
    fields = {
        name: jnp.full(X.shape, jnp.nan).at[mask].set(median_prediction(runs))
        for name, runs in results.items()
    }
    U_exact = jnp.where(mask, lshape.exact_solution(X, Y, omega), jnp.nan)
    figs = run_dir / "figs"

    j = 3 * lshape.N_EVAL // 4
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
