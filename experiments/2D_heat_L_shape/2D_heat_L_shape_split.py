import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax
import jax.numpy as jnp

from src.bases import ChebyshevBasis
from src.config import KANNConfig, MLPConfig, SplitConfig, Stage, TrainConfig
from src.experiment import compare_models, load_models, median_prediction, split_table
from src.geometry import (
    arc_points,
    edge_points,
    in_wedge,
    in_wedge_outside,
    polar,
    square_points,
)
from src.loss import split_loss
from src.metrics import rel_l2_error, rel_l2_on_sets, rel_l2_regions
from src.pinns import zoom
from src.plotting import plot_fields, plot_split_curves
from src.sampling import at_times, grid_points, random_points, split_point_counts
from src.utils import derivatives, fill_grid, laplacian

OUT_DIR = Path(__file__).parent / "split"
FIGS_DIR = OUT_DIR / "figs"
TITLE = "2D heat corner"
pi = jnp.pi

# ---------- Settings ----------
OMEGA_DEG = 270
T = 1.0
SOLUTION = "changing"
ENRICH = "all"
C_DEGREE = 8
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
CHEBYSHEV = ChebyshevBasis(C_DEGREE, domain=(0.0, T))


# ---------- Models ----------
def models(n_nets):
    w_mlp, w_kan = MLP_WIDTH[n_nets], KAN_WIDTH[n_nets]
    return {
        name: SplitConfig(
            net,
            n_nets,
            RATIO,
            HOLE,
            n_space=2,
            enrich=ENRICH,
            singular=singular,
            basis=time_basis,
            n_coeff=C_DEGREE + 1,
        )
        for name, net in (
            ("MLP", MLPConfig((3, w_mlp, w_mlp, w_mlp, 1))),
            (
                "KANN_cheb_decay",
                KANNConfig(
                    (3, w_kan, w_kan, w_kan, 1),
                    basis="cheb",
                    basis_options=dict(degree=5, scale=2.0, decay=-2.0),
                    input_options=dict(domain=((-1.0, -1.0, 0.0), (1.0, 1.0, T))),
                ),
            ),
        )
    }


# ---------- Problem ----------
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


def exact_coefficient(t):
    return SOLUTIONS[SOLUTION][0][1](t)


def singular(pts):
    lam = 180 / OMEGA_DEG
    r, theta = polar(pts[:, 0], pts[:, 1])
    return r**lam * jnp.sin(lam * theta)


def time_basis(pts):
    return CHEBYSHEV(pts[:, 2])


def residual(u_k, k, pts, omega):
    _, g, H = derivatives(u_k, pts, order=2)
    f = source(zoom(pts, RATIO**k, 2), omega)
    return RATIO ** (2 * k) * (g[:, 2] - f) - laplacian(H, dims=(0, 1))


def training_points(n_nets, omega):
    density = BC_DENSITY / n_nets
    n_interior, n_initial = N_INTERIOR // n_nets, N_INITIAL // n_nets
    times = jnp.linspace(0.0, T, N_T)
    outer = at_times(square_points(1.0, omega, density), times)
    regions = []
    for k in range(n_nets):
        innermost = k == n_nets - 1
        hole = 0.0 if innermost else HOLE
        key, key_0 = jax.random.split(jax.random.key(k))
        initial = at_times(
            random_points(
                (-1, -1),
                (1, 1),
                n_initial,
                key_0,
                lambda x, y, hole=hole: in_wedge_outside(x, y, omega, hole),
            ),
            [0.0],
        )
        dirichlet = [
            (at_times(edge_points(hole, omega, density), times), 0.0, W_BC),
            (initial, exact_solution(zoom(initial, RATIO**k, 2), omega), W_IC),
        ]
        if k == 0:
            dirichlet.append((outer, exact_solution(outer, omega), W_BC))
        regions.append(
            dict(
                interior=random_points(
                    (-1, -1, 0),
                    (1, 1, T),
                    n_interior,
                    key,
                    lambda x, y, t, hole=hole: in_wedge_outside(x, y, omega, hole),
                ),
                dirichlet=dirichlet,
                outer=outer,
                inner=None
                if innermost
                else at_times(square_points(HOLE, omega, 4 * density), times),
            )
        )
    return regions


def least_squares_start(model):
    omega = OMEGA_DEG * pi / 180
    pts = training_points(1, omega)[0]
    slope = jax.vmap(jax.jacfwd(CHEBYSHEV))
    rows, rhs = [], []
    for p, basis, target in (
        (pts["interior"], slope, source),
        (pts["dirichlet"][1][0], CHEBYSHEV, exact_solution),
        (pts["outer"], CHEBYSHEV, exact_solution),
    ):
        w = 1 / jnp.sqrt(p.shape[0])
        rows.append(w * basis(p[:, 2]) * singular(p)[:, None])
        rhs.append(w * target(p, omega))
    model.c[...] = jnp.linalg.lstsq(jnp.concatenate(rows), jnp.concatenate(rhs))[0]
    return model


def main():
    omega = OMEGA_DEG * pi / 180
    xg = jnp.linspace(-1.0, 1.0, N_EVAL)
    X, Y = jnp.meshgrid(xg, xg, indexing="ij")
    mask = in_wedge(X, Y, omega)
    xy = grid_points((-1, -1), (1, 1), N_EVAL, lambda x, y: in_wedge(x, y, omega))
    times = jnp.linspace(0.0, T, N_T_EVAL)
    eval_pts = at_times(xy, times)
    u_exact = exact_solution(eval_pts, omega)
    corner = jnp.linalg.norm(eval_pts[:, :2], axis=1) < R_CORNER
    final = eval_pts[:, 2] == T
    t_fine = jnp.linspace(0.0, T, 201)

    def region_errors(model):
        out = rel_l2_regions(model(eval_pts)[:, 0], u_exact, corner=corner, final=final)
        if model.c is not None:
            c = CHEBYSHEV(t_fine) @ model.c[...]
            out["c"] = rel_l2_error(c, exact_coefficient(t_fine))
        return out

    weights = dict(bc=W_BC, ic=W_IC, m=W_MATCH)
    w_tag = "-".join(f"w{k}{w:g}" for k, w in weights.items() if w != 1)
    sol_tag = "" if SOLUTION == "fading" else SOLUTION
    e_tag = {None: "", "inner": "enrich", "all": "enrichall"}[ENRICH]
    radii = jnp.geomspace(1e-3, 1.0, 13)
    plot_times = jnp.linspace(0.0, T, 11)
    distance_sets = [at_times(arc_points(r, omega, 64), times) for r in radii]
    time_sets = [at_times(xy, [t]) for t in plot_times]
    distance_exact = [exact_solution(p, omega) for p in distance_sets]
    time_exact = [exact_solution(p, omega) for p in time_sets]
    wrap = least_squares_start if ENRICH else None
    all_results, by_distance, by_time = {}, {}, {}
    for n_nets in N_NETS:
        regions = training_points(n_nets, omega)
        n_int, n_other = split_point_counts(regions)
        print(
            f"\n===== {n_nets} network(s), omega = {OMEGA_DEG} deg, {n_int} interior "
            f"and {n_other} initial, boundary and matching points ====="
        )
        title = " ".join(
            filter(None, (TITLE, sol_tag, e_tag, f"omega {OMEGA_DEG} split {n_nets}"))
        )
        configs = models(n_nets)
        results, run_dir = compare_models(
            configs,
            TRAIN,
            loss=lambda model, regions=regions: split_loss(
                model,
                regions,
                lambda u_k, k, pts: residual(u_k, k, pts, omega),
                W_MATCH,
            ),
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
                enrich=ENRICH,
                c_degree=C_DEGREE,
            ),
            wrap=wrap,
            metrics_fn=region_errors,
            run_name="-".join(
                filter(
                    None,
                    (
                        TRAIN.name,
                        f"split{n_nets}",
                        sol_tag,
                        e_tag,
                        w_tag,
                        f"omega{OMEGA_DEG}",
                    ),
                )
            ),
        )
        all_results[n_nets] = results

        by_distance[n_nets], by_time[n_nets] = {}, {}
        for name, config in configs.items():
            nets = load_models(run_dir, name, config, TRAIN.seeds, wrap=wrap)
            by_distance[n_nets][name] = jnp.stack(
                [rel_l2_on_sets(m, distance_sets, distance_exact) for m in nets]
            )
            by_time[n_nets][name] = jnp.stack(
                [rel_l2_on_sets(m, time_sets, time_exact) for m in nets]
            )

        plot_fields(
            X,
            Y,
            fill_grid(mask, u_exact[final]),
            {
                name: fill_grid(mask, median_prediction(r)[final])
                for name, r in results.items()
            },
            "x",
            "y",
            f"{title} t {T:g}",
            run_dir / "figs",
            cbar_label="u(x,y)",
            aspect="equal",
        )

    FIGS_DIR.mkdir(exist_ok=True)
    stem = "-".join(filter(None, ("split", sol_tag, e_tag, w_tag, f"omega{OMEGA_DEG}")))
    plot_split_curves(
        radii,
        by_distance,
        LABELS,
        "distance from the corner r",
        "relative L2 error at distance r",
        f"Heat equation ({SOLUTION}): error against distance from the corner, "
        f"ω = {OMEGA_DEG}°",
        FIGS_DIR / f"{stem}_error_vs_distance.pdf",
        x_scale="log",
    )
    plot_split_curves(
        plot_times,
        by_time,
        LABELS,
        "time t",
        "relative L2 error at time t",
        f"Heat equation ({SOLUTION}): error against time, ω = {OMEGA_DEG}°",
        FIGS_DIR / f"{stem}_error_vs_time.pdf",
    )
    columns = [
        ("rel L2", "rel_l2", "12.3e"),
        (f"r < {R_CORNER:g}", "corner", "12.3e"),
        (f"t = {T:g}", "final", "12.3e"),
        ("time [s]", "train_time", "10.0f"),
    ]
    if ENRICH:
        columns.insert(3, ("c(t)", "c", "12.3e"))
    table = split_table(all_results, LABELS, columns)
    print("\n" + table)
    (FIGS_DIR / f"{stem}_summary.txt").write_text(table + "\n")


if __name__ == "__main__":
    main()
