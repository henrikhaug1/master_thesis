"""Error against the corner angle omega for the hard-BC runs of
2D_poisson_L_shape_hard_bc.py, next to the soft-BC grid and graded + bc runs.
Uses plot_omega.py's tables and plots, writes its own figure and table, and
reads saved results only, so nothing is retrained.

Run 2D_poisson_L_shape_hard_bc.py once per OMEGA_DEG first, then:

    uv run experiments/2D_poisson_L_shape/plot_omega_hard_bc.py
"""

import importlib.util
from pathlib import Path

OUT_DIR = Path(__file__).parent

# plot_omega.py sets up sys.path for src, so it is loaded first.
_spec = importlib.util.spec_from_file_location("plot_omega", OUT_DIR / "plot_omega.py")
plot_omega = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plot_omega)

# As plot_omega.RUNS: folders f"{RUNS[label]}-omega{OMEGA_DEG}", the first
# entry the baseline of the ratio table.
RUNS = {
    "grid": plot_omega.RUNS["grid"],
    "graded + bc": plot_omega.RUNS["graded + bc"],
    "hard bc": "soap6000-lbfgs4000-hardbc-a0.5",
}


def main():
    problem = plot_omega.load_problem()
    tables = {points: plot_omega.collect(problem, run) for points, run in RUNS.items()}
    tables = {points: table for points, table in tables.items() if table}
    figs = OUT_DIR / "figs"
    figs.mkdir(exist_ok=True)
    slug = plot_omega.TITLE.replace(" ", "_") + "_omega_sweep_hard_bc"

    plot_omega.plot(tables, str(figs / f"{slug}.pdf"))
    sections = [
        f"== {points} ({RUNS[points]})\n{plot_omega.summary(t)}"
        for points, t in tables.items()
    ]
    if len(tables) > 1:
        sections.append(f"== ratios\n{plot_omega.ratio_summary(tables)}")
    text = "\n\n".join(sections)
    print(text)
    (figs / f"{slug}.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
