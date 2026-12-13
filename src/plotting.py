import jax.numpy as jnp
import matplotlib.pyplot as plt


def plot_solution_grid(
    x,
    exact,
    predictions: dict,
    x_label: str,
    y_label: str,
    title: str,
    filename: str,
    ncols: int = 2,
):
    """One panel per model: the exact solution in red, that model's in dashed blue.

    Overlaying every model on one axis hides the small deviations that matter
    once they all roughly fit; a panel each keeps the comparison against the
    exact curve readable. Axes are shared, so the panels stay comparable.
    """
    x = jnp.asarray(x)
    exact = jnp.asarray(exact)
    n = len(predictions)
    ncols = min(ncols, n)
    nrows = -(-n // ncols)  # ceil

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.5 * ncols, 3.2 * nrows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    flat = axes.ravel()

    for i, (label, y) in enumerate(predictions.items()):
        ax = flat[i]
        ax.plot(x, exact, color="red", linewidth=1.8, label="exact")
        ax.plot(
            x,
            jnp.asarray(y),
            color="blue",
            linestyle="--",
            linewidth=1.5,
            label="prediction",
        )
        ax.set_title(label)
        ax.grid(True, alpha=0.3)
        if i >= n - ncols:  # bottom-most panel of its column
            ax.set_xlabel(x_label)
        if i % ncols == 0:
            ax.set_ylabel(y_label)

    for ax in flat[n:]:  # unused cells in a ragged grid
        ax.axis("off")

    flat[0].legend(loc="best")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_field(
    X,
    Y,
    U,
    x_label: str,
    y_label: str,
    title: str,
    filename: str,
    cmap: str = "RdBu_r",
    cbar_label: str = "u",
    aspect: str = "auto",
):
    """Heatmap of a 2-D field U on the grid (X, Y). All three are (Nx, Ny).

    aspect="equal" draws x and y to the same scale, for spatial domains; the
    default stretches the field to fill the figure, which suits an (x, t) plot.
    """
    plt.figure(figsize=(5.5, 4.5) if aspect == "equal" else (7, 4))
    mesh = plt.pcolormesh(
        jnp.asarray(X), jnp.asarray(Y), jnp.asarray(U), shading="auto", cmap=cmap
    )
    plt.gca().set_aspect(aspect)
    plt.colorbar(mesh, label=cbar_label)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    if title:
        plt.title(title)
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()


def plot_fields(
    X,
    Y,
    U_exact,
    fields: dict,
    x_label: str,
    y_label: str,
    title: str,
    fig_dir,
    cbar_label: str = "u",
    aspect: str = "auto",
):
    """One PDF each for the exact field, every model's field and its absolute error.

    Files are named <title>_field_<name>.pdf and <title>_error_<name>.pdf, with
    spaces in the title as underscores. `aspect` as in plot_field.
    """
    slug = title.replace(" ", "_")
    for name, U in [("exact", U_exact), *fields.items()]:
        plot_field(
            X,
            Y,
            U,
            x_label,
            y_label,
            f"{title} - {name}",
            f"{fig_dir}/{slug}_field_{name}.pdf",
            cbar_label=cbar_label,
            aspect=aspect,
        )
    for name, U in fields.items():
        plot_field(
            X,
            Y,
            jnp.abs(U - U_exact),
            x_label,
            y_label,
            f"{title} - |{name} - exact|",
            f"{fig_dir}/{slug}_error_{name}.pdf",
            cmap="magma",
            cbar_label="abs. error",
            aspect=aspect,
        )


def plot_loss_bands(
    histories: dict,
    filename: str,
    title: str = "Training loss",
    band: str = "iqr",
    steps=None,
    y_label: str = "loss",
    references: dict | None = None,
    marks: dict | None = None,
):
    """
    Loss curves over several seeds, drawn as a central line with a spread band.

    Histories that stopped early are NaN-padded to a common length, so every
    reduction here is nan-aware: past the first stop the band is taken over the
    seeds still running, and it ends where the last one stopped.

    `references` maps a label to a constant value drawn as a dashed horizontal
    line, for methods without a training history such as an FEM solution.

    `marks` maps a label to a step, drawn as an unlabelled dotted vertical line,
    e.g. {"SOAP → L-BFGS": 5000} for a stage switch. The label only names the
    mark in the code; explain the line in the figure caption.
    """
    plt.figure(figsize=(8, 4))
    positive = True  # a log axis only if every loss is > 0; the Ritz energy is not
    for label, hist in histories.items():
        h = jnp.atleast_2d(jnp.asarray(hist))
        positive = positive and bool(jnp.nanmin(h) > 0)
        if steps is None:
            x = jnp.arange(h.shape[1])
        else:
            x = jnp.asarray(steps[label] if isinstance(steps, dict) else steps)
        if band == "std":
            log_h = jnp.log10(jnp.maximum(h, 1e-30))
            mean, std = jnp.nanmean(log_h, axis=0), jnp.nanstd(log_h, axis=0)
            mid, low, high = 10**mean, 10 ** (mean - std), 10 ** (mean + std)
        else:
            low, mid, high = jnp.nanpercentile(h, jnp.array([25.0, 50.0, 75.0]), axis=0)
        # Curves with one point per step make a vector PDF of over a megabyte,
        # which some viewers show as a blank page. They are stored as an image
        # instead (at the savefig dpi); axes, labels and text stay vector.
        (line,) = plt.plot(x, mid, label=label, rasterized=True)
        if h.shape[0] > 1:
            plt.fill_between(
                x, low, high, alpha=0.25, color=line.get_color(), rasterized=True
            )
    for label, value in (references or {}).items():
        plt.axhline(value, linestyle="--", linewidth=1.2, color="black", label=label)
    for step in (marks or {}).values():
        plt.axvline(step, linestyle=":", linewidth=1, color="gray")
    plt.xlabel("step")
    plt.ylabel(y_label)
    plt.yscale("log" if positive else "linear")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()


# One-hue blue ramp, light -> dark: sequential magnitude (here an error), so
# small values recede toward the page and large ones stand out.
_SEQ_BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def plot_heatmap(
    values,
    row_labels,
    col_labels,
    filename: str,
    title: str = "",
    x_label: str = "",
    y_label: str = "",
    cbar_label: str = "",
    log: bool = True,
    vmin=None,
    vmax=None,
    best: str | None = "min",
    ax=None,
):
    """A grid of colored cells, one per (row, column) setting, each labelled
    with its value: e.g. the error of every depth x width combination.

    values: (n_rows, n_cols); NaN cells (failed or missing runs) are left grey.
    log: color by log10 of the value, for errors spanning decades.
    vmin, vmax: the color range; give the same to several maps so they compare.
    best: "min" or "max" outlines that cell; None outlines none.
    ax: draw into this axis (for several panels in one figure) instead of a new
        figure; the figure is then not saved, and filename is ignored.
    """
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize

    v = jnp.asarray(values, dtype=float)
    finite = v[jnp.isfinite(v)]
    vmin = float(finite.min()) if vmin is None else vmin
    vmax = float(finite.max()) if vmax is None else vmax
    norm = LogNorm(vmin, vmax) if log else Normalize(vmin, vmax)
    cmap = LinearSegmentedColormap.from_list("seq_blues", _SEQ_BLUES)
    cmap.set_bad("#e6e6e6")

    own = ax is None
    if own:
        fig, ax = plt.subplots(
            figsize=(1.0 * len(col_labels) + 2.2, 0.75 * len(row_labels) + 1.4)
        )
    im = ax.imshow(v, cmap=cmap, norm=norm, aspect="auto")
    # Thin white gaps between cells, so neighbours of similar color separate.
    ax.set_xticks(jnp.arange(len(col_labels) + 1) - 0.5, minor=True)
    ax.set_yticks(jnp.arange(len(row_labels) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(jnp.arange(len(col_labels)), labels=[str(c) for c in col_labels])
    ax.set_yticks(jnp.arange(len(row_labels)), labels=[str(r) for r in row_labels])
    for side in ax.spines.values():
        side.set_visible(False)

    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            val = float(v[i, j])
            if not jnp.isfinite(val):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=8, color="#555555")
                continue
            # Dark text on light cells, white on dark ones.
            frac = norm(val)
            ax.text(
                j,
                i,
                f"{val:.1e}" if log else f"{val:.3g}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if frac > 0.55 else "#1a1a1a",
            )

    if best is not None and finite.size:
        filled = jnp.where(jnp.isfinite(v), v, jnp.inf if best == "min" else -jnp.inf)
        flat = jnp.argmin(filled) if best == "min" else jnp.argmax(filled)
        i, j = divmod(int(flat), v.shape[1])
        ax.add_patch(
            plt.Rectangle(
                (j - 0.46, i - 0.46), 0.92, 0.92, fill=False, edgecolor="#1a1a1a", linewidth=2
            )
        )

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if title:
        ax.set_title(title)
    ax.figure.colorbar(im, ax=ax, label=cbar_label, fraction=0.05, pad=0.03)
    if own:
        fig.tight_layout()
        fig.savefig(filename, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return im
