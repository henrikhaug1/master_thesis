import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax.numpy as jnp

from src.config import KANNConfig, MLPConfig, SplitConfig, Stage, TrainConfig
from src.experiment import compare_models, map_runs, median_prediction, split_table
from src.geometry import edge_points, in_wedge, polar, square_points
from src.loss import split_loss
from src.metrics import rel_l2_by_ring, rel_l2_regions
from src.plotting import plot_fields, plot_split_curves
from src.sampling import grid_points, split_point_counts
from src.utils import derivatives, fill_grid, laplacian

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
LABELS = {"MLP": "MLP", "KANN_cheb_decay": "Chebyshev KAN"}


# ---------- Models ----------
def models(n_nets):
    w_mlp, w_kan = MLP_WIDTH[n_nets], KAN_WIDTH[n_nets]
    return {
        "MLP": SplitConfig(MLPConfig((2, w_mlp, w_mlp, w_mlp, 1)), n_nets, RATIO, HOLE),
        "KANN_cheb_decay": SplitConfig(
            KANNConfig(
                (2, w_kan, w_kan, w_kan, 1),
                basis="cheb",
                basis_options=dict(degree=5, scale=2.0, decay=-2.0),
                input_options=dict(domain=((-1.0, -1.0), (1.0, 1.0))),
            ),
            n_nets,
            RATIO,
            HOLE,
        ),
    }


# ---------- Problem ----------
def exact_solution(x, y, omega):
    lam = pi / omega
    r, theta = polar(x, y)
    return r**lam * jnp.sin(lam * theta)


def residual(u_k, k, pts):
    _, _, H = derivatives(u_k, pts, order=2)
    return -laplacian(H)


def training_points(n_nets, omega):
    n = 2 * round(N_GRID / n_nets**0.5 / 2)
    density = BC_DENSITY / n_nets
    full = grid_points((-1, -1), (1, 1), n, lambda x, y: in_wedge(x, y, omega))
    ring = full[jnp.max(jnp.abs(full), axis=1) > HOLE]
    outer = square_points(1.0, omega, density)
    regions = []
    for k in range(n_nets):
        innermost = k == n_nets - 1
        dirichlet = [
            (edge_points(0.0 if innermost else HOLE, omega, density), 0.0, W_BC)
        ]
        if k == 0:
            dirichlet.append(
                (outer, exact_solution(outer[:, 0], outer[:, 1], omega), W_BC)
            )
        regions.append(
            dict(
                interior=full if innermost else ring,
                dirichlet=dirichlet,
                outer=outer,
                inner=None if innermost else square_points(HOLE, omega, 4 * density),
            )
        )
    return regions


def main():
    omega = OMEGA_DEG * pi / 180
    xg = jnp.linspace(-1.0, 1.0, N_EVAL)
    X, Y = jnp.meshgrid(xg, xg, indexing="ij")
    mask = in_wedge(X, Y, omega)
    eval_pts = jnp.stack([X[mask], Y[mask]], axis=-1)
    u_exact = exact_solution(eval_pts[:, 0], eval_pts[:, 1], omega)
    r = jnp.linalg.norm(eval_pts, axis=1)
    corner, far = r < R_CORNER, r > 0.5

    w_tag = "" if W_BC == W_MATCH == 1 else f"wbc{W_BC:g}-wm{W_MATCH:g}"
    all_results = {}
    for n_nets in N_NETS:
        regions = training_points(n_nets, omega)
        n_int, n_bc = split_point_counts(regions)
        print(
            f"\n===== {n_nets} network(s), omega = {OMEGA_DEG} deg, {n_int} interior "
            f"and {n_bc} boundary and matching points ====="
        )
        title = f"{TITLE} omega {OMEGA_DEG} split {n_nets}"
        results, run_dir = compare_models(
            models(n_nets),
            TRAIN,
            loss=lambda model, regions=regions: split_loss(
                model, regions, residual, W_MATCH
            ),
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
            metrics_fn=lambda model: rel_l2_regions(
                model(eval_pts)[:, 0], u_exact, corner=corner, far=far
            ),
            run_name="-".join(
                filter(None, (TRAIN.name, f"split{n_nets}", w_tag, f"omega{OMEGA_DEG}"))
            ),
        )
        all_results[n_nets] = results

        plot_fields(
            X,
            Y,
            jnp.where(mask, exact_solution(X, Y, omega), jnp.nan),
            {
                name: fill_grid(mask, median_prediction(runs))
                for name, runs in results.items()
            },
            "x",
            "y",
            title,
            run_dir / "figs",
            cbar_label="u(x,y)",
            aspect="equal",
        )

    FIGS_DIR.mkdir(exist_ok=True)
    stem = "-".join(filter(None, ("split", w_tag, f"omega{OMEGA_DEG}")))
    edges = jnp.geomspace(0.01, 1.0, 9)
    plot_split_curves(
        jnp.sqrt(edges[1:] * edges[:-1]),
        map_runs(all_results, lambda run: rel_l2_by_ring(run["u"], u_exact, r, edges)),
        LABELS,
        "distance from the corner r",
        "relative L2 error in the ring at r",
        f"Error against distance from the corner, ω = {OMEGA_DEG}°",
        FIGS_DIR / f"{stem}_error_vs_distance.pdf",
        x_scale="log",
        x_lim=(0.01, 1.0),
    )
    table = split_table(
        all_results,
        LABELS,
        (
            ("rel L2", "rel_l2", "12.3e"),
            (f"r < {R_CORNER:g}", "corner", "12.3e"),
            ("r > 0.5", "far", "12.3e"),
            ("time [s]", "train_time", "10.0f"),
        ),
    )
    print("\n" + table)
    (FIGS_DIR / f"{stem}_summary.txt").write_text(table + "\n")


if __name__ == "__main__":
    main()
