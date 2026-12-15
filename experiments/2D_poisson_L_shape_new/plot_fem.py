import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax.numpy as jnp

from src.experiment import fem_table, load_fem, net_errors
from src.metrics import convergence_rate
from src.plotting import plot_error_maps, plot_error_vs_dofs, plot_fem_rates

FEM_DIR = Path(__file__).parent / "fem"
NET_DIR = Path(__file__).parent / "single"
FIGS_DIR = FEM_DIR / "figs"

# ---------- Settings ----------
OMEGAS = (200, 225, 270, 300, 360)
R_CORNER = 0.1
MAP_OMEGA = 270
MAP_DOFS = 1000
MAP_RUN = "RAD points"
N_RATE_LEVELS = 4

NET_RUNS = {
    "RAD points": "soap6000-lbfgs10000-rad-k1-c1",
}

FEM = {
    "P1_uniform": dict(color="#00b894", ls="--", marker="o", mfc="white"),
    "P1_adaptive": dict(color="#00b894", ls="-", marker="o"),
    "P2_uniform": dict(color="#6a4ce2", ls="--", marker="s", mfc="white"),
    "P2_adaptive": dict(color="#6a4ce2", ls="-", marker="s"),
}
NETS = {
    "MLP": dict(color="#257de0", label="MLP"),
    "KANN_cheb_decay": dict(color="#f47230", label="Chebyshev KAN"),
}


def main():
    FIGS_DIR.mkdir(exist_ok=True)
    tables, nets = {}, {}
    for o in OMEGAS:
        tables[o] = load_fem(FEM_DIR / "runs" / f"fem-omega{o}", FEM, R_CORNER)
        ref = next(iter(tables[o].values()))
        corner = jnp.linalg.norm(ref["pts"], axis=1) < R_CORNER
        nets[o] = {
            (run_label, model): m
            for run_label, prefix in NET_RUNS.items()
            for model, m in net_errors(
                NET_DIR / "runs" / f"{prefix}-omega{o}", NETS, ref["u_exact"], corner
            ).items()
        }
        plot_error_vs_dofs(
            tables[o],
            nets[o],
            FEM,
            NETS,
            NET_RUNS,
            (
                ("rel_l2", "whole domain"),
                ("corner", f"near the corner, r < {R_CORNER}"),
            ),
            f"Error against degrees of freedom, ω = {o}° (λ = {180 / o:.3f})",
            FIGS_DIR / f"fem_dofs_omega{o}.pdf",
        )

    rates = {
        o: {
            m: convergence_rate(d["n_dofs"], d["rel_l2_mesh"], N_RATE_LEVELS)
            for m, d in tables[o].items()
        }
        for o in OMEGAS
    }
    plot_fem_rates(rates, FEM, N_RATE_LEVELS, FIGS_DIR / "fem_rates.pdf")

    fem, panels = tables[MAP_OMEGA], []
    for model, method in (("MLP", "P1"), ("KANN_cheb_decay", "P2")):
        for kind in ("uniform", "adaptive"):
            d = fem[f"{method}_{kind}"]
            i = int(jnp.argmin(jnp.abs(jnp.log(d["n_dofs"] / MAP_DOFS))))
            panels.append(
                (f"FEM {method} {kind}, {int(d['n_dofs'][i])} dofs", d["u"][i])
            )
        if (MAP_RUN, model) in nets[MAP_OMEGA]:
            m = nets[MAP_OMEGA][MAP_RUN, model]
            panels.append(
                (f"{NETS[model]['label']}, {m['n_params']} parameters", m["u"])
            )
    ref = fem["P1_uniform"]
    plot_error_maps(
        panels,
        ref["pts"],
        ref["u_exact"],
        f"Absolute error, ω = {MAP_OMEGA}°",
        FIGS_DIR / f"fem_error_maps_omega{MAP_OMEGA}.pdf",
    )

    text = fem_table(
        tables,
        nets,
        FEM,
        {k: v["label"] for k, v in NETS.items()},
        N_RATE_LEVELS,
    )
    print(text)
    (FIGS_DIR / "fem_summary.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
