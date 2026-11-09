"""Oracle diagnostic: is the PINN's error at the corner an optimisation
failure or a loss failure?

A PINN run of 2D_poisson_L_shape.py (soft BC) or 2D_poisson_L_shape_hard_bc.py
(hard BC) ends at some error e_PINN and loss L_PINN. For the same network --
same widths, same initial parameters (seed), same boundary treatment -- this
script

  1. fits the network to the exact solution by regression, at the PINN's own
     collocation and boundary points, giving e_fit;
  2. scores the fitted network on that run's PINN loss, giving L_fit;
  3. continues training from the fit on the PINN loss with the run's L-BFGS
     stage ("warm"), giving e_warm and L_warm.

How to read it, for a seed where the fit is the better solution (e_fit < e_PINN):
  L_fit < L_PINN   a better solution with a lower loss exists and training did
                   not find it: an optimisation failure;
  L_fit > L_PINN   the loss ranks the worse solution higher: a loss failure,
                   which more or better training cannot fix. e_warm > e_fit
                   shows the loss pulling the network off the good solution.
If e_fit >= e_PINN the network cannot do better even when shown the answer,
so the error is one of approximation (or of the fit's own optimisation).

FIT selects the regression target: "l2" matches values only; "h1" also
matches the gradient. An L2 fit can be accurate yet wiggly, which inflates
L_fit through the second derivatives in the residual; "h1" guards against
reading that as a loss failure.

One job is one (omega, model, seed, bc, fit); jobs are independent processes:

    uv run experiments/2D_poisson_L_shape/2D_poisson_L_shape_oracle.py \\
        --omega 270 --model MLP --seed 0 --bc hard --fit l2
    uv run experiments/2D_poisson_L_shape/2D_poisson_L_shape_oracle.py --sweep 8

--sweep runs every job of the SWEEP_* settings, that many at a time, skipping
those already saved. summarize_oracle.py then compares them with the PINN runs.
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
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from src.config import GridCollocation
from src.loss import dirichlet_loss, loss_fn
from src.metrics import max_error, n_params, rel_l2_error
from src.pinns import HardConstraint
from src.train import train
from src.utils import derivatives

OUT_DIR = Path(__file__).parent

# The hard-BC script loads 2D_poisson_L_shape.py as hb.lshape, so both
# problems come from the files their PINN runs were made with.
_spec = importlib.util.spec_from_file_location(
    "lshape_hard_bc", OUT_DIR / "2D_poisson_L_shape_hard_bc.py"
)
hb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hb)
lshape = hb.lshape

pi = jnp.pi

# ---------- Settings ----------
# The PINN runs compared against, per boundary treatment; the folder is
# f"{REFERENCE_RUNS[bc]}-omega{OMEGA_DEG}". Both use the 64 x 64 grid and
# evenly spaced boundary points, which this script reproduces.
REFERENCE_RUNS = {
    "soft": lshape.TRAIN.name,
    "hard": f"{lshape.TRAIN.name}-hardbc-a{hb.PHI_ALPHA:g}",
}
COLLOCATION = GridCollocation(n=64)
BC_BETA = 1.0  # the reference runs' boundary grading
WARM_STAGE = lshape.TRAIN.stages[-1]  # the PINN runs' final L-BFGS stage
R_CORNER = 0.1  # as plot_omega.py; for the residual share reported here

SWEEP_FITS = ("l2", "h1")
SWEEP_BCS = ("hard", "soft")
SWEEP_OMEGAS = (270, 360, 300, 225, 200, 180)
SWEEP_MODELS = tuple(lshape.MODELS)
SWEEP_SEEDS = lshape.TRAIN.seeds


def run_dir(fit, bc, omega_deg):
    # "oracle-" first keeps these folders out of plot_omega.py's globs.
    return OUT_DIR / "runs" / f"oracle-{fit}-{REFERENCE_RUNS[bc]}-omega{omega_deg}"


def result_stem(fit, bc, omega_deg, model, seed):
    return run_dir(fit, bc, omega_deg) / "results" / f"{model}-seed{seed}"


def setup(omega_deg, bc):
    """Points, boundary data and PINN loss of the reference run."""
    omega = omega_deg * pi / 180
    pts, weights = COLLOCATION.points(lshape.domain(omega))
    if bc == "hard":
        bc_pts = hb.outer_boundary_points(omega, lshape.BC_DENSITY)
    else:
        bc_pts = lshape.boundary_points(omega, lshape.BC_DENSITY, BC_BETA)
    bc_vals = lshape.exact_solution(bc_pts[:, 0], bc_pts[:, 1], omega)

    def residual_loss(model):
        r2 = lshape.residual(model, pts) ** 2
        return (
            jnp.mean(r2)
            if weights is None
            else jnp.sum(weights * r2) / jnp.sum(weights)
        )

    def pinn_loss(model):
        return loss_fn(
            model,
            pts,
            lshape.residual,
            bc_fn=lambda m: dirichlet_loss(m, bc_pts, bc_vals),
            weights=weights,
        )

    return omega, pts, bc_pts, bc_vals, pinn_loss, residual_loss


def eval_points(omega):
    """The evaluation points of the PINN runs, in the order they save predictions."""
    g_x = jnp.linspace(lshape.X_MIN, lshape.X_MAX, lshape.N_EVAL)
    g_y = jnp.linspace(lshape.Y_MIN, lshape.Y_MAX, lshape.N_EVAL)
    X, Y = jnp.meshgrid(g_x, g_y, indexing="ij")
    mask = lshape.in_domain(X, Y, omega)
    return jnp.stack([X[mask], Y[mask]], axis=-1)


def make_fit_loss(fit, omega, pts, bc_pts, bc_vals):
    """Regression on the exact solution at the PINN's own points. For "h1" the
    gradient misfit at the interior points is added, scaled so both terms are
    relative to the size of the exact solution and of its gradient. The corner
    itself, where the gradient is infinite, is a boundary point only."""
    u_pts = lshape.exact_solution(pts[:, 0], pts[:, 1], omega)
    if fit == "l2":
        grad_pts, scale = None, 0.0
    elif fit == "h1":
        grad_pts = jax.vmap(
            jax.grad(lambda p: lshape.exact_solution(p[0], p[1], omega))
        )(pts)
        scale = jnp.mean(u_pts**2) / jnp.mean(jnp.sum(grad_pts**2, axis=1))
    else:
        raise ValueError(f"unknown fit {fit!r}; choose 'l2' or 'h1'")

    def fit_loss(model):
        loss = jnp.mean((model(pts)[:, 0] - u_pts) ** 2)
        loss += jnp.mean((model(bc_pts)[:, 0] - bc_vals) ** 2)
        if grad_pts is not None:
            _, g = derivatives(model, pts, order=1)
            loss += scale * jnp.mean(jnp.sum((g - grad_pts) ** 2, axis=1))
        return loss

    return fit_loss


def run_job(omega_deg, model_name, seed, bc, fit):
    omega, pts, bc_pts, bc_vals, pinn_loss, residual_loss = setup(omega_deg, bc)
    ev = eval_points(omega)
    u_exact = lshape.exact_solution(ev[:, 0], ev[:, 1], omega)
    near = jnp.linalg.norm(pts, axis=1) < R_CORNER

    model = lshape.MODELS[model_name].build(nnx.Rngs(seed))
    if bc == "hard":
        model = HardConstraint(model, phi=hb.corner_phi(omega, hb.PHI_ALPHA))

    def predict(m):
        return m(ev)[:, 0]

    def metric(m):
        return rel_l2_error(predict(m), u_exact)

    def scores(m):
        u = predict(m)
        r2 = lshape.residual(m, pts) ** 2
        return u, {
            "rel_l2": rel_l2_error(u, u_exact),
            "max_err": max_error(u, u_exact),
            "pinn_loss": float(pinn_loss(m)),
            "residual_loss": float(residual_loss(m)),
            "residual_share_corner": float(jnp.sum(r2[near]) / jnp.sum(r2)),
        }

    print(f"omega {omega_deg}, {model_name}, seed {seed}, {bc} bc, {fit} fit")
    fit_cfg = dataclasses.replace(lshape.TRAIN, seeds=(seed,), verbose_every=0)
    fit_res = train(
        model,
        make_fit_loss(fit, omega, pts, bc_pts, bc_vals),
        fit_cfg,
        metric_fn=metric,
    )
    u_fit, fit_scores = scores(model)
    print(
        f"fit:  rel L2 {fit_scores['rel_l2']:.3e}, PINN loss {fit_scores['pinn_loss']:.3e}"
    )

    warm_cfg = dataclasses.replace(fit_cfg, stages=(WARM_STAGE,))
    warm_res = train(model, pinn_loss, warm_cfg, metric_fn=metric)
    u_warm, warm_scores = scores(model)
    print(
        f"warm: rel L2 {warm_scores['rel_l2']:.3e}, PINN loss {warm_scores['pinn_loss']:.3e}"
    )

    stem = result_stem(fit, bc, omega_deg, model_name, seed)
    stem.parent.mkdir(parents=True, exist_ok=True)
    jnp.savez(
        stem.with_suffix(".npz"),
        u_exact=u_exact,
        u_fit=u_fit,
        u_warm=u_warm,
        fit_loss_history=fit_res.loss_history,
        fit_rel_l2_history=fit_res.metric_history,
        fit_metric_steps=fit_res.metric_steps,
        warm_loss_history=warm_res.loss_history,
        warm_rel_l2_history=warm_res.metric_history,
        warm_metric_steps=warm_res.metric_steps,
    )
    meta = {
        "job": dict(omega_deg=omega_deg, model=model_name, seed=seed, bc=bc, fit=fit),
        "reference_run": f"{REFERENCE_RUNS[bc]}-omega{omega_deg}",
        "n_params": n_params(model),
        "fit": {
            **fit_scores,
            "fit_loss": fit_res.best_loss,
            "stop_reasons": list(fit_res.stop_reasons),
            "train_time": fit_res.train_time,
        },
        "warm": {
            **warm_scores,
            "best_loss": warm_res.best_loss,
            "stop_reasons": list(warm_res.stop_reasons),
            "train_time": warm_res.train_time,
        },
        "settings": {
            "train": dataclasses.asdict(fit_cfg),
            "warm_stage": dataclasses.asdict(WARM_STAGE),
            "collocation": dataclasses.asdict(COLLOCATION),
            "bc_density": lshape.BC_DENSITY,
            "bc_beta": BC_BETA,
            "phi_alpha": hb.PHI_ALPHA if bc == "hard" else None,
            "n_eval": lshape.N_EVAL,
        },
        "created": datetime.now().isoformat(timespec="seconds"),
        "x64": jax.config.jax_enable_x64,
    }
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def sweep(n_parallel, force=False):
    """Every job of the SWEEP_* settings, each in its own single-threaded
    process, n_parallel at a time. Saved jobs are skipped unless `force`."""
    jobs = [
        dict(omega_deg=w, model=m, seed=s, bc=b, fit=f)
        for f, b, w, m, s in itertools.product(
            SWEEP_FITS, SWEEP_BCS, SWEEP_OMEGAS, SWEEP_MODELS, SWEEP_SEEDS
        )
    ]
    todo = [
        j
        for j in jobs
        if force
        or not result_stem(j["fit"], j["bc"], j["omega_deg"], j["model"], j["seed"])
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
            logs = run_dir(j["fit"], j["bc"], j["omega_deg"]) / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            log = open(logs / f"{j['model']}-seed{j['seed']}.log", "w")
            args = [
                sys.executable,
                __file__,
                "--omega", str(j["omega_deg"]),
                "--model", j["model"],
                "--seed", str(j["seed"]),
                "--bc", j["bc"],
                "--fit", j["fit"],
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


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sweep", type=int, metavar="N", help="run every job, N at a time")
    p.add_argument(
        "--force", action="store_true", help="with --sweep: rerun saved jobs"
    )
    p.add_argument("--omega", type=int, default=hb.OMEGA_DEG)
    p.add_argument("--model", choices=tuple(lshape.MODELS), default="MLP")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bc", choices=tuple(REFERENCE_RUNS), default="hard")
    p.add_argument("--fit", choices=("l2", "h1"), default="l2")
    a = p.parse_args()
    if a.sweep:
        sweep(a.sweep, a.force)
    else:
        run_job(a.omega, a.model, a.seed, a.bc, a.fit)


if __name__ == "__main__":
    main()
