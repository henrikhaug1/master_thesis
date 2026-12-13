"""Error against the residual weight exponent beta for the sweep of
2D_poisson_L_shape_weighted.py, with the predicted threshold beta = 1 - alpha
the oracle H1 fit of 2D_poisson_L_shape_oracle.py (hard BC) as the
accuracy the network can reach, and the original PINN (soft BC, grid, no
weight) as what the hard BC and the weight improve on. Reads saved results only, so nothing is
retrained, and works mid-sweep: a configuration not merged yet is read from
its per-seed parts.

    uv run experiments/2D_poisson_L_shape/plot_beta.py
"""

import importlib.util
from pathlib import Path

OUT_DIR = Path(__file__).parent


def _load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, OUT_DIR / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# plot_omega.py sets up sys.path for src, so it is loaded first.
plot_omega = _load_module("plot_omega", "plot_omega.py")
weighted = _load_module("weighted", "2D_poisson_L_shape_weighted.py")
oracle = _load_module("summarize_oracle", "summarize_oracle.py")

import jax.numpy as jnp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from src.experiment import _load, load_results  # noqa: E402
from src.metrics import rel_l2_error  # noqa: E402

COLORS = oracle.COLORS  # the same model colours as the oracle figure
LINESTYLES = {"graded": "-", "grid": "--"}
THRESHOLD = 1 - weighted.PHI_ALPHA


def _runs(points, beta, omega_deg):
    """{model: runs} of one configuration, merged or from its parts."""
    d = weighted.run_dir(points, beta, omega_deg)
    if (d / "results").exists():
        return load_results(d)
    runs = {}
    for part in sorted((d / "parts").glob("*.json")):
        model = part.stem.rsplit("-seed", 1)[0]
        runs.setdefault(model, []).extend(_load(part.with_suffix("")))
    return runs


def _eval(omega_deg):
    """u_exact and the corner mask (r < R_CORNER) at the evaluation points."""
    problem = plot_omega.load_problem()
    pts = plot_omega.eval_points(problem, omega_deg, problem.N_EVAL)
    u_exact = problem.exact_solution(pts[:, 0], pts[:, 1], omega_deg * jnp.pi / 180)
    return u_exact, jnp.linalg.norm(pts, axis=1) < plot_omega.R_CORNER


def _errors(runs, u_exact, corner):
    return {
        "rel_l2": jnp.array([r["rel_l2"] for r in runs]),
        "corner_rel_l2": jnp.array(
            [rel_l2_error(r["u"][corner], u_exact[corner]) for r in runs]
        ),
    }


def collect():
    """{(omega_deg, points, model): {beta: {"rel_l2", "corner_rel_l2": per-seed arrays}}}."""
    table = {}
    for omega_deg in weighted.SWEEP_OMEGAS:
        u_exact, corner = _eval(omega_deg)
        for points in weighted.SWEEP_POINTS:
            for beta in weighted.SWEEP_BETAS:
                for model, runs in _runs(points, beta, omega_deg).items():
                    table.setdefault((omega_deg, points, model), {})[beta] = _errors(
                        runs, u_exact, corner
                    )
    return table


def baseline():
    """{(omega_deg, model): (e, corner e)}, medians of the original PINN (soft
    bc, grid points, no weight) that the hard bc and the weight improve on."""
    out = {}
    for omega_deg in weighted.SWEEP_OMEGAS:
        u_exact, corner = _eval(omega_deg)
        d = OUT_DIR / "runs" / f"{weighted.lshape.TRAIN.name}-omega{omega_deg}"
        if not (d / "results").exists():
            continue
        for model, runs in load_results(d).items():
            if runs[0]["u"].shape != u_exact.shape:
                raise ValueError(f"{d}: evaluation points differ from the sweep")
            e = _errors(runs, u_exact, corner)
            out[omega_deg, model] = tuple(float(jnp.median(e[k])) for k in e)
    return out


def oracle_ceiling():
    """{(omega_deg, model): (e_fit, corner e_fit)}, medians of the hard-BC H1 fits."""
    rows = oracle.collect().get(("h1", "hard"), {})
    return {
        key: (
            float(jnp.median(jnp.array([r["e_fit"] for r in seeds]))),
            float(jnp.median(jnp.array([r["c_fit"] for r in seeds]))),
        )
        for key, seeds in rows.items()
    }


def plot(table, ceiling, before, filename):
    metrics = (
        ("rel_l2", "rel. L2 error"),
        ("corner_rel_l2", f"rel. L2 error, r < {plot_omega.R_CORNER}"),
    )
    omegas = weighted.SWEEP_OMEGAS
    fig, axes = plt.subplots(
        len(metrics), len(omegas), figsize=(5.5 * len(omegas), 8), squeeze=False
    )
    for col, omega_deg in enumerate(omegas):
        for row, (key, label) in enumerate(metrics):
            ax = axes[row, col]
            for points, style in LINESTYLES.items():
                for model, color in COLORS.items():
                    by_beta = table.get((omega_deg, points, model), {})
                    if not by_beta:
                        continue
                    betas = sorted(by_beta)
                    ax.plot(
                        betas,
                        [float(jnp.median(by_beta[b][key])) for b in betas],
                        marker="o",
                        markersize=5,
                        linewidth=2,
                        linestyle=style,
                        color=color,
                        label=f"{model} ({points})",
                    )
                    for b in betas:
                        v = by_beta[b][key]
                        ax.scatter(
                            jnp.full(v.shape, b), v, s=12, alpha=0.35, color=color
                        )
            for model, color in COLORS.items():
                if (omega_deg, model) in before:
                    ax.axhline(
                        before[omega_deg, model][row],
                        color=color,
                        linestyle="-.",
                        linewidth=1.2,
                        label=f"{model} before (soft bc, grid, no weight)",
                    )
                if (omega_deg, model) in ceiling:
                    ax.axhline(
                        ceiling[omega_deg, model][row],
                        color=color,
                        linestyle=":",
                        linewidth=1.5,
                        label=f"{model} oracle H1 fit",
                    )
            ax.axvline(THRESHOLD, color="0.5", linestyle="--", linewidth=1, zorder=0)
            ax.set_yscale("log")
            ax.grid(True, alpha=0.3)
            ax.set_xlabel("beta (residual weighted by r^(2 beta))")
            ax.set_ylabel(label)
            ax.set_title(f"omega = {omega_deg} deg, lambda = {180 / omega_deg:.3f}")
    axes[0, 0].annotate(
        f"predicted threshold\nbeta = 1 - alpha = {THRESHOLD:g}",
        xy=(THRESHOLD, 1),
        xycoords=("data", "axes fraction"),
        xytext=(4, -24),
        textcoords="offset points",
        fontsize=8,
        color="0.35",
    )
    fig.suptitle(
        f"{plot_omega.TITLE} - hard bc (phi = r^{weighted.PHI_ALPHA:g} * angle), "
        "error against the residual weight (median over seeds)"
    )
    fig.tight_layout()
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=4,
    )
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def summary(table, ceiling, before):
    header = (
        f"{'omega':>6}  {'points':<8}{'model':<17}{'beta':>6}{'rel L2 (median)':>17}"
        f"{'corner':>11}{'/ oracle':>10}{'x better':>10}{'seeds':>7}"
    )
    lines = [header, "-" * len(header)]
    for (omega_deg, points, model), by_beta in sorted(table.items()):
        e_fit = ceiling.get((omega_deg, model), (jnp.nan, jnp.nan))[0]
        e_before = before.get((omega_deg, model), (jnp.nan, jnp.nan))[0]
        for beta in sorted(by_beta):
            m = by_beta[beta]
            rel = float(jnp.median(m["rel_l2"]))
            lines.append(
                f"{omega_deg:>6}  {points:<8}{model:<17}{beta:>6g}{rel:>17.3e}"
                f"{float(jnp.median(m['corner_rel_l2'])):>11.3e}{rel / e_fit:>10.1f}"
                f"{e_before / rel:>10.1f}{len(m['rel_l2']):>7}"
            )
        lines.append("")
    lines.append(
        "/ oracle: median rel. L2 error over that of the oracle H1 fit (hard bc) of "
        "the same model and omega; 1 means the PINN reaches what the network can.\n"
        "x better: median rel. L2 error of the original PINN (soft bc, grid, no "
        "weight) over this one."
    )
    return "\n".join(lines)


def main():
    table = collect()
    ceiling = oracle_ceiling()
    before = baseline()
    figs = OUT_DIR / "figs"
    figs.mkdir(exist_ok=True)
    slug = f"{plot_omega.TITLE.replace(' ', '_')}_beta_sweep"
    plot(table, ceiling, before, str(figs / f"{slug}.pdf"))
    text = summary(table, ceiling, before)
    print(text)
    (figs / f"{slug}.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
