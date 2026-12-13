"""Architecture and activation sweeps for MLP-PINNs on a smooth 1D Poisson problem.

-u'' = f on [0, 1], u(0) = u(1) = 0, with exact solution
    u = sin(pi x) + A sin(K pi x),
a smooth solution with one slow and one fast component. A single sin(pi x)
would be fitted to near machine precision by almost every network, and the
maps would show only optimizer noise; the fast component makes the networks
differ.

Two sweeps, each drawn as a map of the error (one cell per setting):
    1. depth x width, with ACTIVATION fixed,
    2. activation x depth, with WIDTH_FIXED fixed.
Every cell is the median over SEEDS of the relative L2 error, and of the
relative H1 seminorm error (the error in u').

Usage:
    uv run experiments/1D_poisson_sweep/1D_poisson_sweep.py          # run, then plot
    uv run experiments/1D_poisson_sweep/1D_poisson_sweep.py --plot   # plot saved results

Results are saved after every setting, so an interrupted sweep resumes where it
stopped; delete the run folder to start over.
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import GridCollocation, MLPConfig, Stage, TrainConfig  # noqa: E402
from src.experiment import run_model  # noqa: E402
from src.loss import loss_fn  # noqa: E402
from src.metrics import rel_h1_errors  # noqa: E402
from src.pinns import HardConstraint  # noqa: E402
from src.plotting import plot_heatmap  # noqa: E402
from src.quadrature import composite_gauss_legendre, graded_breaks  # noqa: E402
from src.sampling import Domain  # noqa: E402
from src.utils import derivatives, laplacian  # noqa: E402

OUT_DIR = Path(__file__).parent
pi = jnp.pi

# ---------- Settings ----------
X_MIN, X_MAX = 0.0, 1.0
A, K = 0.1, 8  # amplitude and frequency of the fast component
COLLOCATION = GridCollocation(n=200)
N_EVAL = 1000  # evenly spaced points for rel L2; also the number of quadrature panels

# Hard BCs, u = 4x(1-x) N(x), so no boundary-loss weight enters the comparison.
TRAIN = TrainConfig(
    stages=(Stage("soap", 3000, lr=3e-3, early_stop=False), Stage("lbfgs", 3000)),
    seeds=(0, 1, 2),
    verbose_every=0,
)

DEPTHS = (1, 2, 3, 4, 5)  # number of hidden layers
WIDTHS = (8, 16, 32, 64, 128)  # neurons per hidden layer
ACTIVATION = "tanh"  # sweep 1
ACTIVATIONS = ("tanh", "sin", "silu", "gelu", "relu")  # sweep 2; keys of src.config.ACTIVATIONS
WIDTH_FIXED = 32  # sweep 2


# ---------- Problem ----------
def exact_solution(x):
    return jnp.sin(pi * x) + A * jnp.sin(K * pi * x)


def exact_grad(x):
    return pi * jnp.cos(pi * x) + A * K * pi * jnp.cos(K * pi * x)


def f(x):
    return pi**2 * jnp.sin(pi * x) + A * (K * pi) ** 2 * jnp.sin(K * pi * x)


def residual(model, pts):
    u, g, H = derivatives(model, pts, order=2)
    return -laplacian(H) - f(pts[:, 0])


def hard_bc(net):
    return HardConstraint(net, phi=lambda x: 4.0 * x * (1.0 - x))


# ---------- Sweep ----------
def settings():
    """Every (depth, width, activation) the two sweeps need, each once."""
    combos = [(d, w, ACTIVATION) for d in DEPTHS for w in WIDTHS]
    combos += [(d, WIDTH_FIXED, a) for a in ACTIVATIONS for d in DEPTHS]
    return list(dict.fromkeys(combos))


def key(depth, width, activation):
    return f"d{depth}-w{width}-{activation}"


def run_dir():
    return OUT_DIR / "runs" / f"{TRAIN.name}-A{A:g}-K{K}"


def run_sweep():
    out = run_dir()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "sweep.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    results.pop("settings", None)

    pts, weights = COLLOCATION.points(Domain((X_MIN,), (X_MAX,)))
    x = jnp.linspace(X_MIN, X_MAX, N_EVAL)
    xq, wq = composite_gauss_legendre(graded_breaks(X_MIN, X_MAX, N_EVAL, 0))

    def loss(model):
        return loss_fn(model, pts, residual, hard_constraints=True, weights=weights)

    def error_norms(model):
        u, g = derivatives(model, xq[:, None], order=1)
        return rel_h1_errors(u, exact_solution(xq), g[:, 0], exact_grad(xq), wq)

    todo = [s for s in settings() if key(*s) not in results]
    print(f"{len(results)} settings done, {len(todo)} to go")
    for n, (depth, width, act) in enumerate(todo, 1):
        print(f"[{n}/{len(todo)}] depth {depth}, width {width}, {act}", flush=True)
        cfg = MLPConfig((1, *([width] * depth), 1), activation=act)
        runs = run_model(
            cfg,
            TRAIN,
            loss,
            predict_fn=lambda m: m(x[:, None])[:, 0],
            u_exact=exact_solution(x),
            wrap=hard_bc,
            metrics_fn=error_norms,
        )
        results[key(depth, width, act)] = {
            "depth": depth,
            "width": width,
            "activation": act,
            "n_params": runs[0]["n_params"],
            "rel_l2": [r["rel_l2"] for r in runs],
            "h1_semi": [r["metrics"]["h1_semi"] for r in runs],
            "best_loss": [r["best_loss"] for r in runs],
            "n_steps": [r["n_steps"] for r in runs],
            "train_time": [r["train_time"] for r in runs],
        }
        # Saved after every setting, so an interrupted sweep loses at most one.
        path.write_text(json.dumps({"settings": _settings_record(), **results}, indent=1))
    return out


def _settings_record():
    return {
        "problem": dict(A=A, K=K, domain=(X_MIN, X_MAX), n_eval=N_EVAL),
        "collocation": dict(type="grid", n=COLLOCATION.n),
        "train": dict(
            stages=[(s.optimizer, s.steps, s.lr) for s in TRAIN.stages],
            seeds=list(TRAIN.seeds),
        ),
        "hard_bc": "4x(1-x)",
    }


# ---------- Plots ----------
def _grid(results, metric, rows, cols, cell):
    """(len(rows), len(cols)) array of the median `metric` per cell; NaN if missing."""
    out = []
    for r in rows:
        line = []
        for c in cols:
            entry = results.get(key(*cell(r, c)))
            line.append(float(jnp.median(jnp.array(entry[metric]))) if entry else jnp.nan)
        out.append(line)
    return jnp.array(out)


METRICS = {"rel_l2": "rel. L2 error", "h1_semi": "rel. H1 seminorm error"}


def plot(out):
    results = json.loads((out / "sweep.json").read_text())
    results.pop("settings", None)
    figs = out / "figs"
    figs.mkdir(exist_ok=True)
    sweeps = {
        "depth_width": dict(
            rows=DEPTHS,
            cols=WIDTHS,
            cell=lambda d, w: (d, w, ACTIVATION),
            y_label="hidden layers",
            x_label="width",
            title=f"MLP ({ACTIVATION})",
        ),
        "activation_depth": dict(
            rows=ACTIVATIONS,
            cols=DEPTHS,
            cell=lambda a, d: (d, WIDTH_FIXED, a),
            y_label="activation",
            x_label="hidden layers",
            title=f"MLP (width {WIDTH_FIXED})",
        ),
    }
    lines = []
    for name, sw in sweeps.items():
        fig, axes = plt.subplots(
            1, 2, figsize=(2 * (len(sw["cols"]) + 2.4), 0.75 * len(sw["rows"]) + 1.6)
        )
        for ax, (metric, label) in zip(axes, METRICS.items()):
            grid = _grid(results, metric, sw["rows"], sw["cols"], sw["cell"])
            plot_heatmap(
                grid,
                sw["rows"],
                sw["cols"],
                filename="",
                title=f"{sw['title']}: {label}",
                x_label=sw["x_label"],
                y_label=sw["y_label"],
                cbar_label=f"median of {len(TRAIN.seeds)} seeds",
                ax=ax,
            )
            lines += _table(name, metric, grid, sw["rows"], sw["cols"])
        fig.tight_layout()
        fig.savefig(figs / f"1D_poisson_sweep_{name}.pdf", bbox_inches="tight")
        plt.close(fig)
    lines += _params_table(results)
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def _table(name, metric, grid, rows, cols):
    head = f"{name} - median {metric}"
    lines = [head, "-" * len(head), f"{'':>10}" + "".join(f"{str(c):>11}" for c in cols)]
    for r, line in zip(rows, grid):
        lines.append(f"{str(r):>10}" + "".join(f"{float(v):>11.2e}" for v in line))
    return lines + [""]


def _params_table(results):
    lines = ["parameters and median training time [s] per setting", "-" * 52]
    for k, e in results.items():
        t = float(jnp.median(jnp.array(e["train_time"])))
        lines.append(f"{k:<22}{e['n_params']:>8}{t:>9.1f}")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plot", action="store_true", help="only plot saved results")
    args = parser.parse_args()
    out = run_dir() if args.plot else run_sweep()
    plot(out)


if __name__ == "__main__":
    main()
