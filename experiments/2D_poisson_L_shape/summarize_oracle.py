"""Tables and a figure of the oracle diagnostic of 2D_poisson_L_shape_oracle.py,
next to the PINN runs it was made for. Reads saved results only, so nothing is
retrained.

Each oracle job is paired with the PINN run of the same omega, model, seed and
boundary treatment, which started from the same initial parameters. Per seed:

    gap          e_PINN / e_fit: how much more accurate the fitted network is;
    corner gap   the same for the error at r < R_CORNER;
    L fit/PINN   how much worse the PINN loss rates the fit;
    drift        e_warm / e_fit: how far PINN training moves off the fit.

A regression fit is not trained on the residual, so L_fit > L_PINN on its own
says little: it holds in the smooth case too. The evidence for a loss failure
is a gap far above that of the smooth control (omega = 180 degrees, soft BC,
lambda = 1, where u is a plane), growing with the singularity, together with
the fit's residual sitting at the corner ("res r<0.1"). With hard BC 180
degrees is no clean control: phi = r^0.5 * angle leaves the network to
represent r^(lambda - 0.5), which is non-smooth there.

Run the sweep of 2D_poisson_L_shape_oracle.py first, then:

    uv run experiments/2D_poisson_L_shape/summarize_oracle.py
"""

import importlib.util
import json
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).parent

# plot_omega.py sets up sys.path for src, so it is loaded first.
_spec = importlib.util.spec_from_file_location("plot_omega", OUT_DIR / "plot_omega.py")
plot_omega = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plot_omega)

from src.experiment import load_results  # noqa: E402
from src.metrics import rel_l2_error  # noqa: E402

PLOT_FIT = "h1"  # the fit shown in the figure; the tables show both
# Categorical slots 1 and 2 of the dataviz reference palette, checked for
# colour-vision deficiency; the boundary treatment is the line style.
COLORS = {"MLP": "#2a78d6", "KANN_cheb_decay": "#eb6834"}
LINESTYLES = {"soft": "-", "hard": "--"}


def collect():
    """{(fit, bc): {(omega_deg, model): [row per seed]}} over every saved oracle job."""
    problem = plot_omega.load_problem()
    references = {}
    table = {}
    for stem in sorted(OUT_DIR.glob("runs/oracle-*/results/*.json")):
        meta = json.loads(stem.read_text())
        job = meta["job"]
        ref = meta["reference_run"]
        if ref not in references:
            references[ref] = load_results(OUT_DIR / "runs" / ref)
        pinn = {r["seed"]: r for r in references[ref].get(job["model"], [])}
        if job["seed"] not in pinn:
            print(f"no PINN run for {job} in {ref}; skipped")
            continue
        p = pinn[job["seed"]]

        with jnp.load(stem.with_suffix(".npz")) as data:
            u_exact, u_fit = data["u_exact"], data["u_fit"]
        ref_npz = OUT_DIR / "runs" / ref / "results" / f"{job['model']}.npz"
        with jnp.load(ref_npz) as data:
            ref_exact = data["u_exact"]
        if ref_exact.shape != u_exact.shape or not jnp.allclose(ref_exact, u_exact):
            raise ValueError(f"{stem}: evaluation points differ from {ref}")
        pts = plot_omega.eval_points(
            problem, job["omega_deg"], meta["settings"]["n_eval"]
        )
        corner = jnp.linalg.norm(pts, axis=1) < plot_omega.R_CORNER

        def corner_err(u):
            return rel_l2_error(u[corner], u_exact[corner])

        row = {
            "e_pinn": p["rel_l2"],
            "e_fit": meta["fit"]["rel_l2"],
            "e_warm": meta["warm"]["rel_l2"],
            "c_pinn": corner_err(p["u"]),
            "c_fit": corner_err(u_fit),
            "l_pinn": p["best_loss"],
            "l_fit": meta["fit"]["pinn_loss"],
            "share_fit": meta["fit"]["residual_share_corner"],
        }
        row["gap"] = row["e_pinn"] / row["e_fit"]
        row["corner_gap"] = row["c_pinn"] / row["c_fit"]
        row["loss_ratio"] = row["l_fit"] / row["l_pinn"]
        row["drift"] = row["e_warm"] / row["e_fit"]
        key = (job["fit"], job["bc"])
        table.setdefault(key, {}).setdefault(
            (job["omega_deg"], job["model"]), []
        ).append(row)
    return table


def _median(rows, key):
    return float(jnp.median(jnp.array([r[key] for r in rows])))


def summary(rows_by_case):
    """One row per omega and model, medians over seeds; ratios are taken per
    seed before the median."""
    header = (
        f"{'omega':>6}{'lambda':>8}  {'model':<16}{'e PINN':>10}{'e fit':>10}"
        f"{'gap':>8}{'corner gap':>12}{'L fit/PINN':>12}{'drift':>8}"
        f"{'res r<0.1':>11}{'seeds':>7}"
    )
    lines = [header, "-" * len(header)]
    last_omega = None
    for (omega_deg, model), rows in sorted(rows_by_case.items()):
        if last_omega is not None and omega_deg != last_omega:
            lines.append("")
        last_omega = omega_deg
        lines.append(
            f"{omega_deg:>6}{180 / omega_deg:>8.3f}  {model:<16}"
            f"{_median(rows, 'e_pinn'):>10.2e}{_median(rows, 'e_fit'):>10.2e}"
            f"{_median(rows, 'gap'):>8.1f}{_median(rows, 'corner_gap'):>12.1f}"
            f"{_median(rows, 'loss_ratio'):>12.1e}{_median(rows, 'drift'):>8.1f}"
            f"{_median(rows, 'share_fit'):>11.2f}{len(rows):>7}"
        )
    return "\n".join(lines)


def plot(table, fit, filename):
    """Gap and corner gap against omega for one fit: median over seeds as a
    line, every seed as a dot. Colour is the model, line style the BC."""
    panels = (
        ("gap", "e PINN / e fit"),
        ("corner_gap", f"e PINN / e fit, r < {plot_omega.R_CORNER}"),
    )
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 4.2))
    for ax, (key, label) in zip(axes, panels):
        for bc, style in LINESTYLES.items():
            rows_by_case = table.get((fit, bc), {})
            for model, color in COLORS.items():
                cases = sorted(
                    (w, rows) for (w, m), rows in rows_by_case.items() if m == model
                )
                if not cases:
                    continue
                omegas = jnp.array([w for w, _ in cases])
                ax.plot(
                    omegas,
                    [_median(rows, key) for _, rows in cases],
                    marker="o",
                    markersize=5,
                    linewidth=2,
                    linestyle=style,
                    color=color,
                    label=f"{model} ({bc} bc)",
                )
                for w, rows in cases:
                    v = jnp.array([r[key] for r in rows])
                    ax.scatter(jnp.full(v.shape, w), v, s=12, alpha=0.35, color=color)
        ax.axhline(1.0, color="0.5", linewidth=1, zorder=0)
        ax.set_xlabel("omega [deg]")
        ax.set_ylabel(label)
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        top = ax.secondary_xaxis("top", functions=(plot_omega._degrees_to_lambda,) * 2)
        top.set_xlabel("lambda = pi / omega")
    axes[0].annotate(
        "smooth control\n(soft bc)",
        xy=(180, 1.0),
        xytext=(4, 6),
        textcoords="offset points",
        fontsize=8,
        color="0.35",
    )
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(
        f"{plot_omega.TITLE} - oracle {fit.upper()} fit against the PINN "
        "(median over seeds; 1 = no gain)"
    )
    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    table = collect()
    sections = [
        f"== {bc} bc, {fit} fit\n{summary(rows)}"
        for (fit, bc), rows in sorted(
            table.items(), key=lambda kv: (kv[0][1], kv[0][0])
        )
    ]
    note = (
        "Medians over seeds. e: rel. L2 error; gap: e_PINN / e_fit; corner gap: the "
        f"same at r < {plot_omega.R_CORNER}; L fit/PINN: PINN loss of the fit over "
        "the PINN's; drift: e_warm / e_fit after continuing PINN training from the "
        "fit; res r<0.1: share of the fit's squared residual at collocation points "
        "with r < 0.1.\nThe smooth control is omega = 180, soft bc. L fit/PINN > 1 "
        "holds there too, so it is the size of the gap against the control that "
        "matters (see the docstring)."
    )
    text = "\n\n".join(sections + [note])
    print(text)
    figs = OUT_DIR / "figs"
    figs.mkdir(exist_ok=True)
    slug = f"{plot_omega.TITLE.replace(' ', '_')}_oracle"
    (figs / f"{slug}.txt").write_text(text + "\n")
    if any(fit == PLOT_FIT for fit, _ in table):
        plot(table, PLOT_FIT, str(figs / f"{slug}_{PLOT_FIT}.pdf"))


if __name__ == "__main__":
    main()
