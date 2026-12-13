"""The hard-BC corner problem of 2D_poisson_L_shape_hard_bc.py with the PDE
residual weighted by r^(2 RES_BETA), r measured from the corner:

    loss = sum_i w_i r_i^(2 RES_BETA) R_i^2 / sum_i w_i r_i^(2 RES_BETA) + BC term,

w_i the area of point i (graded points) or 1 (grid).

Why: with u = phi * net and phi = r^alpha * angle, the residual of a network
that does not cancel phi's singularity behaves like r^(alpha - 2), so
R^2 r dr ~ r^(2 alpha - 3) dr and the residual integral diverges at the corner.
The weight makes it r^(2 alpha + 2 beta - 3), which is integrable for

    beta > 1 - alpha   (= 0.5 for alpha = 0.5, whatever omega is).

Prediction tested by the sweep: below the threshold, graded points (which
reach r ~ 1e-4) let the corner dominate the loss and training fails; above it,
the error drops, and graded points beat the grid. The threshold should not
move with omega.

One job is one (omega, points, beta, model, seed), each its own process; the
seeds of a configuration are merged into the usual results/<model>.json/.npz
of src.experiment once all have finished, so plot_omega.py can read them:

    uv run experiments/2D_poisson_L_shape/2D_poisson_L_shape_weighted.py \\
        --omega 270 --points graded --beta 1 --model MLP --seed 0
    uv run experiments/2D_poisson_L_shape/2D_poisson_L_shape_weighted.py --sweep 8

plot_beta.py then plots the error against beta.
"""

import argparse
import dataclasses
import importlib.util
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax.numpy as jnp  # noqa: E402

from src.config import GradedCollocation, GridCollocation  # noqa: E402
from src.experiment import _load, _save, run_model, summarize  # noqa: E402
from src.loss import dirichlet_loss, loss_fn  # noqa: E402
from src.pinns import HardConstraint  # noqa: E402

OUT_DIR = Path(__file__).parent

_spec = importlib.util.spec_from_file_location(
    "lshape_hard_bc", OUT_DIR / "2D_poisson_L_shape_hard_bc.py"
)
hb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hb)
lshape = hb.lshape

pi = jnp.pi

# ---------- Settings ----------
# About as many points each at 270 degrees; graded as in the earlier graded runs.
COLLOCATIONS = {
    "grid": GridCollocation(n=64),
    "graded": GradedCollocation(n_r=48, n_theta=64, beta=2.0),
}
PHI_ALPHA = hb.PHI_ALPHA  # 0.5: the predicted threshold is beta = 1 - PHI_ALPHA

SWEEP_OMEGAS = (270, 360)
SWEEP_POINTS = ("graded", "grid")
SWEEP_BETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
SWEEP_MODELS = tuple(lshape.MODELS)
SWEEP_SEEDS = lshape.TRAIN.seeds


def run_name(points, res_beta, omega_deg):
    """Grid points with beta = 0 are the runs of 2D_poisson_L_shape_hard_bc.py,
    so they get that script's name and are not rerun."""
    tag = COLLOCATIONS[points].tag
    rw = None if (points == "grid" and res_beta == 0) else f"rw{res_beta:g}"
    return "-".join(
        filter(
            None,
            (lshape.TRAIN.name, tag, f"hardbc-a{PHI_ALPHA:g}", rw, f"omega{omega_deg}"),
        )
    )


def run_dir(points, res_beta, omega_deg):
    return OUT_DIR / "runs" / run_name(points, res_beta, omega_deg)


def part_stem(points, res_beta, omega_deg, model, seed):
    return run_dir(points, res_beta, omega_deg) / "parts" / f"{model}-seed{seed}"


def setup(omega_deg, points, res_beta):
    omega = omega_deg * pi / 180
    pts, area = COLLOCATIONS[points].points(lshape.domain(omega))
    r = jnp.linalg.norm(pts, axis=1)
    weights = r ** (2 * res_beta) * (1.0 if area is None else area)

    bc_pts = hb.outer_boundary_points(omega, lshape.BC_DENSITY)
    bc_vals = lshape.exact_solution(bc_pts[:, 0], bc_pts[:, 1], omega)

    xg = jnp.linspace(lshape.X_MIN, lshape.X_MAX, lshape.N_EVAL)
    yg = jnp.linspace(lshape.Y_MIN, lshape.Y_MAX, lshape.N_EVAL)
    X, Y = jnp.meshgrid(xg, yg, indexing="ij")
    mask = lshape.in_domain(X, Y, omega)
    eval_pts = jnp.stack([X[mask], Y[mask]], axis=-1)
    u_exact = lshape.exact_solution(eval_pts[:, 0], eval_pts[:, 1], omega)

    def loss(model):
        return loss_fn(
            model,
            pts,
            lshape.residual,
            bc_fn=lambda m: dirichlet_loss(m, bc_pts, bc_vals),
            weights=weights,
        )

    return omega, pts, loss, eval_pts, u_exact


def run_job(omega_deg, points, res_beta, model_name, seed):
    omega, pts, loss, eval_pts, u_exact = setup(omega_deg, points, res_beta)
    print(
        f"omega {omega_deg}, {points} ({pts.shape[0]} points, "
        f"min r {float(jnp.min(jnp.linalg.norm(pts, axis=1))):.1e}), "
        f"residual weight r^{2 * res_beta:g}, {model_name}, seed {seed}",
        flush=True,
    )

    def hard_bc(net):
        return HardConstraint(net, phi=hb.corner_phi(omega, PHI_ALPHA))

    model_cfg = lshape.MODELS[model_name]
    cfg = dataclasses.replace(lshape.TRAIN, seeds=(seed,), verbose_every=0)
    runs = run_model(
        model_cfg,
        cfg,
        loss,
        lambda m: m(eval_pts)[:, 0],
        u_exact,
        wrap=hard_bc,
    )
    print(f"rel L2 {runs[0]['rel_l2']:.3e}, best loss {runs[0]['best_loss']:.3e}")
    settings = {
        "model": {"type": type(model_cfg).__name__, **dataclasses.asdict(model_cfg)},
        "train": dataclasses.asdict(lshape.TRAIN),
        "problem": dict(
            omega_deg=omega_deg,
            n_eval=lshape.N_EVAL,
            bc_density=lshape.BC_DENSITY,
            hard_bc="corner edges",
            phi_alpha=PHI_ALPHA,
            res_beta=res_beta,
        ),
        "collocation": {
            "type": type(COLLOCATIONS[points]).__name__,
            **dataclasses.asdict(COLLOCATIONS[points]),
        },
        "wrap": "hard_bc",
    }
    stem = part_stem(points, res_beta, omega_deg, model_name, seed)
    stem.parent.mkdir(parents=True, exist_ok=True)
    _save(stem, settings, runs, u_exact, None)


def merge(points, res_beta, omega_deg):
    """The per-seed parts of one configuration as results/<model>.json/.npz
    with summary.txt, once every model has every seed; returns whether it did."""
    d = run_dir(points, res_beta, omega_deg)
    stems = {
        (m, s): part_stem(points, res_beta, omega_deg, m, s)
        for m in SWEEP_MODELS
        for s in SWEEP_SEEDS
    }
    if not all(p.with_suffix(".json").exists() for p in stems.values()):
        return False
    results = {}
    for m in SWEEP_MODELS:
        runs = [_load(stems[m, s])[0] for s in SWEEP_SEEDS]
        meta = json.loads(stems[m, SWEEP_SEEDS[0]].with_suffix(".json").read_text())
        with jnp.load(stems[m, SWEEP_SEEDS[0]].with_suffix(".npz")) as data:
            u_exact = data["u_exact"]
        _save(d / "results" / m, meta["settings"], runs, u_exact, None)
        results[m] = runs
    (d / "summary.txt").write_text(summarize(results) + "\n")
    return True


def sweep(n_parallel):
    configs = [
        (w, p, b)
        for w, p, b in itertools.product(SWEEP_OMEGAS, SWEEP_POINTS, SWEEP_BETAS)
        if not (p == "grid" and b == 0)
    ]
    jobs = [
        dict(omega_deg=w, points=p, res_beta=b, model=m, seed=s)
        for (w, p, b), m, s in itertools.product(configs, SWEEP_MODELS, SWEEP_SEEDS)
    ]
    # The slower KAN jobs first, so the last round is not left waiting on them.
    jobs.sort(key=lambda j: j["model"] == "MLP")
    todo = [
        j
        for j in jobs
        if not part_stem(
            j["points"], j["res_beta"], j["omega_deg"], j["model"], j["seed"]
        )
        .with_suffix(".json")
        .exists()
    ]
    print(f"{len(todo)} of {len(jobs)} jobs to run, {n_parallel} at a time", flush=True)
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
    )
    running, done, start = [], 0, time.perf_counter()
    while todo or running:
        while todo and len(running) < n_parallel:
            j = todo.pop(0)
            logs = run_dir(j["points"], j["res_beta"], j["omega_deg"]) / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            log = open(logs / f"{j['model']}-seed{j['seed']}.log", "w")
            args = [
                sys.executable, "-u", __file__,
                "--omega", str(j["omega_deg"]),
                "--points", j["points"],
                "--beta", str(j["res_beta"]),
                "--model", j["model"],
                "--seed", str(j["seed"]),
            ]  # fmt: skip
            proc = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)
            running.append((proc, log, j))
        time.sleep(5)
        for proc, log, j in running[:]:
            if proc.poll() is None:
                continue
            running.remove((proc, log, j))
            log.close()
            done += 1
            status = "ok" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
            elapsed = (time.perf_counter() - start) / 60
            print(f"[{done:3d}] {elapsed:6.1f} min  {status}  {j}", flush=True)
    for w, p, b in configs:
        merged = merge(p, b, w)
        print(
            f"{'merged' if merged else 'INCOMPLETE'}  {run_name(p, b, w)}", flush=True
        )


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sweep", type=int, metavar="N", help="run every job, N at a time")
    p.add_argument("--omega", type=int, default=hb.OMEGA_DEG)
    p.add_argument("--points", choices=tuple(COLLOCATIONS), default="graded")
    p.add_argument("--beta", type=float, default=1.0, help="residual weight r^(2 beta)")
    p.add_argument("--model", choices=tuple(lshape.MODELS), default="MLP")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.sweep:
        sweep(a.sweep)
    else:
        run_job(a.omega, a.points, a.beta, a.model, a.seed)


if __name__ == "__main__":
    main()
