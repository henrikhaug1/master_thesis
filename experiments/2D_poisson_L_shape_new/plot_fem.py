import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from src.experiment import load_results, median_prediction
from src.metrics import rel_l2_error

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
NET_STYLES = ("-", ":", "--", "-.")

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


# ---------- Data ----------
def fem_label(method):
    return f"FEM {method.replace('_', ' ')}"


def load_fem(omega_deg):
    fem = {}
    for method in FEM:
        path = FEM_DIR / "runs" / f"fem-omega{omega_deg}" / "results" / f"{method}.npz"
        with jnp.load(path) as data:
            d = {k: jnp.asarray(data[k]) for k in data.files}
        corner = jnp.linalg.norm(d["pts"], axis=1) < R_CORNER
        d["rel_l2"] = jnp.array([rel_l2_error(u, d["u_exact"]) for u in d["u"]])
        d["corner"] = jnp.array(
            [rel_l2_error(u[corner], d["u_exact"][corner]) for u in d["u"]]
        )
        fem[method] = d
    return fem


def load_nets(omega_deg, fem):
    ref = next(iter(fem.values()))
    u_exact = ref["u_exact"]
    corner = jnp.linalg.norm(ref["pts"], axis=1) < R_CORNER
    nets = {}
    for run_label, prefix in NET_RUNS.items():
        run_dir = NET_DIR / "runs" / f"{prefix}-omega{omega_deg}"
        results = load_results(run_dir)
        for model in NETS:
            if model not in results:
                continue
            runs = results[model]
            if runs[0]["u"].shape != u_exact.shape:
                raise ValueError(f"{run_dir} uses other evaluation points than the FEM")
            nets[run_label, model] = dict(
                rel_l2=jnp.array([rel_l2_error(r["u"], u_exact) for r in runs]),
                corner=jnp.array(
                    [rel_l2_error(r["u"][corner], u_exact[corner]) for r in runs]
                ),
                n_params=runs[0]["n_params"],
                u=median_prediction(runs),
            )
    return nets


def dofs_to_reach(n_dofs, err, target):
    below = jnp.nonzero(err <= target)[0]
    if len(below) == 0:
        return None
    i = int(below[0])
    if i == 0:
        return float(n_dofs[0])
    n0, n1 = jnp.log(n_dofs[i - 1 : i + 1].astype(float))
    e0, e1 = jnp.log(err[i - 1 : i + 1])
    return float(jnp.exp(n0 + (jnp.log(target) - e0) * (n1 - n0) / (e1 - e0)))


def rate(d):
    n = jnp.log(d["n_dofs"][-N_RATE_LEVELS:].astype(float))
    e = jnp.log(d["rel_l2_mesh"][-N_RATE_LEVELS:])
    return -float(jnp.polyfit(n, e, 1)[0])


# ---------- Plots ----------
def save(fig, name):
    fig.savefig(FIGS_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_dofs(omega_deg, fem, nets):
    panels = (
        ("rel_l2", "whole domain"),
        ("corner", f"near the corner, r < {R_CORNER}"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    for ax, (key, title) in zip(axes, panels):
        for method, d in fem.items():
            ax.plot(
                d["n_dofs"],
                d[key],
                ms=5,
                lw=1.6,
                label=fem_label(method),
                **FEM[method],
            )
        for (run_label, model), m in nets.items():
            color = NETS[model]["color"]
            ls = NET_STYLES[list(NET_RUNS).index(run_label) % len(NET_STYLES)]
            level = float(jnp.median(m[key]))
            ax.axhspan(
                float(m[key].min()), float(m[key].max()), color=color, alpha=0.15, lw=0
            )
            ax.axhline(
                level,
                color=color,
                ls=ls,
                lw=1.6,
                label=f"{NETS[model]['label']} ({run_label})",
            )
            ax.plot(m["n_params"], level, "*", color=color, ms=13, mec="white")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(
            "degrees of freedom" + (" (★ network parameters)" if nets else "")
        )
        ax.set_title(title, fontsize=11)
        ax.grid(True, which="major", alpha=0.25)
    axes[0].set_ylabel("relative L2 error")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        f"Error against degrees of freedom, ω = {omega_deg}° (λ = {180 / omega_deg:.3f})"
    )
    fig.tight_layout()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=3 if nets else 4,
        frameon=False,
        fontsize=9,
    )
    save(fig, f"fem_dofs_omega{omega_deg}.pdf")


def plot_rates(tables):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    w = jnp.linspace(min(OMEGAS), max(OMEGAS), 200)
    theory = dict(color="#8a8a8a", lw=1.2, zorder=1)
    ax.plot(w, 180 / w, label="theory", **theory)
    ax.axhline(1.0, **theory)
    ax.axhline(1.5, **theory)
    for method in FEM:
        style = {**FEM[method], "ls": "none"}
        ax.plot(
            OMEGAS,
            [rate(tables[o][method]) for o in OMEGAS],
            ms=8,
            label=fem_label(method),
            **style,
        )
    for y, text in ((1.5, "3/2"), (1.0, "1"), (0.5, "λ = π/ω")):
        ax.annotate(
            text,
            (1.02, y),
            xycoords=ax.get_yaxis_transform(),
            va="center",
            color="#666666",
        )
    ax.set_xticks(OMEGAS)
    ax.set_ylim(0, 1.75)
    ax.set_xlabel("corner angle ω [degrees]")
    ax.set_ylabel("rate p in error ~ dofs$^{-p}$")
    ax.set_title(f"FEM convergence rates (last {N_RATE_LEVELS} refinement levels)")
    ax.grid(True, alpha=0.25)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    save(fig, "fem_rates.pdf")


def plot_error_maps(fem, nets):
    ref = fem["P1_uniform"]
    axis = jnp.unique(ref["pts"][:, 0].round(10))
    n = len(axis)
    ij = jnp.rint((ref["pts"] + 1.0) / 2.0 * (n - 1)).astype(int)

    panels = []
    for model, method in (
        ("MLP", "P1"),
        ("KANN_cheb_decay", "P2"),
    ):
        for kind in ("uniform", "adaptive"):
            d = fem[f"{method}_{kind}"]
            i = int(jnp.argmin(jnp.abs(jnp.log(d["n_dofs"] / MAP_DOFS))))
            panels.append(
                (f"FEM {method} {kind}, {int(d['n_dofs'][i])} dofs", d["u"][i])
            )
        if (MAP_RUN, model) in nets:
            m = nets[MAP_RUN, model]
            panels.append(
                (f"{NETS[model]['label']}, {m['n_params']} parameters", m["u"])
            )

    ncols = len(panels) // 2
    fig, axes = plt.subplots(
        2,
        ncols,
        figsize=(3.5 * ncols + 0.8, 7),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for ax, (title, u) in zip(axes.ravel(), panels):
        err = jnp.full((n, n), jnp.nan)
        err = err.at[ij[:, 0], ij[:, 1]].set(jnp.abs(u - ref["u_exact"]))
        mesh = ax.pcolormesh(
            axis,
            axis,
            jnp.maximum(err, 1e-7).T,
            norm=LogNorm(1e-6, 1e-1),
            cmap="magma",
            shading="nearest",
            rasterized=True,
        )
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("x")
    for ax in axes[:, 0]:
        ax.set_ylabel("y")
    fig.colorbar(mesh, ax=axes, label="absolute error", shrink=0.8, extend="both")
    fig.suptitle(f"Absolute error, ω = {MAP_OMEGA}°")
    save(fig, f"fem_error_maps_omega{MAP_OMEGA}.pdf")


# ---------- Table ----------
def table(tables, nets):
    lines = ["FEM convergence rates p, error ~ dofs^-p", ""]
    lines.append(f"{'omega':>6}{'lambda':>8}" + "".join(f"{m:>13}" for m in FEM))
    for o in OMEGAS:
        lines.append(
            f"{o:>6}{180 / o:>8.3f}"
            + "".join(f"{rate(tables[o][m]):>13.2f}" for m in FEM)
        )
    lines += ["", "dofs each FEM method needs to match the network's median error", ""]
    lines.append(
        f"{'omega':>6}  {'network':<30}{'rel L2':>11}"
        + "".join(f"{m:>13}" for m in FEM)
    )
    for o in OMEGAS:
        for (run_label, model), m in nets[o].items():
            target = float(jnp.median(m["rel_l2"]))
            cells = ""
            for method in FEM:
                d = tables[o][method]
                n = dofs_to_reach(d["n_dofs"], d["rel_l2"], target)
                cells += f"{'-' if n is None else f'{n:.0f}':>13}"
            name = f"{NETS[model]['label']} ({run_label})"
            lines.append(f"{o:>6}  {name:<30}{target:>11.3e}{cells}")
    return "\n".join(lines)


def main():
    FIGS_DIR.mkdir(exist_ok=True)
    tables = {o: load_fem(o) for o in OMEGAS}
    nets = {o: load_nets(o, tables[o]) for o in OMEGAS}
    for o in OMEGAS:
        plot_dofs(o, tables[o], nets[o])
    plot_rates(tables)
    plot_error_maps(tables[MAP_OMEGA], nets[MAP_OMEGA])
    text = table(tables, nets)
    print(text)
    (FIGS_DIR / "fem_summary.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
