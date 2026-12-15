import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import flax.nnx as nnx  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.geometry import in_wedge, polar  # noqa: E402
from src.pinns import SplitModel  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "lsplit", REPO_ROOT / "experiments/2D_poisson_L_shape_new/2D_poisson_L_shape_split.py"
)
lsplit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lsplit)

pi = jnp.pi
PLOT_DIR = Path(__file__).parent / "test_plots"
OMEGA = 270 * pi / 180
N_NETS = 3
R, H = lsplit.RATIO, lsplit.HOLE
COLORS = ("tab:purple", "tab:green", "tab:orange", "tab:red")


class Tag(nnx.Module):
    def __init__(self, k):
        self.k = k

    def __call__(self, p):
        return jnp.full((p.shape[0], 1), (self.k + 1) / R ** (self.k / 2))


class Zoom(nnx.Module):
    def __init__(self, k):
        self.k = k

    def __call__(self, p):
        return p / R ** (self.k / 2)


def tagged(n_nets=N_NETS):
    return SplitModel([Tag(k) for k in range(n_nets)], R, H)


def which_network(pts, n_nets=N_NETS):
    return jnp.round(tagged(n_nets)(pts)[:, 0]).astype(int) - 1


def size(pts):
    return jnp.max(jnp.abs(pts), axis=1)


def expected_network(s, n_nets=N_NETS):
    k = jnp.zeros(s.shape, dtype=int)
    for j in range(1, n_nets):
        k = jnp.where(s < H * R ** (j - 1), j, k)
    return k


def eval_grid(half, n=401):
    xg = jnp.linspace(-half, half, n)
    X, Y = jnp.meshgrid(xg, xg, indexing="ij")
    return X, Y, jnp.stack([X.ravel(), Y.ravel()], axis=-1)


# ---------- Tests ----------
def test_each_point_is_answered_by_one_network():
    for half in (1.0, R, R**2):
        _, _, pts = eval_grid(half)
        pts = pts[in_wedge(pts[:, 0], pts[:, 1], OMEGA)]
        assert jnp.all(which_network(pts) == expected_network(size(pts)))


def test_switches_happen_on_squares_not_circles():
    switch = H
    corner_inside = jnp.array([[0.9 * switch, 0.9 * switch]])
    axis_outside = jnp.array([[0.0, 1.1 * switch]])
    assert jnp.linalg.norm(corner_inside) > switch
    assert which_network(corner_inside)[0] == 1
    assert jnp.linalg.norm(axis_outside) > switch
    assert which_network(axis_outside)[0] == 0


def test_every_network_covers_the_full_angle():
    regions = lsplit.training_points(N_NETS, OMEGA)
    for pts in regions:
        _, theta = polar(pts["interior"][:, 0], pts["interior"][:, 1])
        assert float(theta.min()) < 0.1
        assert float(theta.max()) > OMEGA - 0.1
        assert jnp.all(in_wedge(pts["interior"][:, 0], pts["interior"][:, 1], OMEGA))


def test_every_network_sees_the_same_picture():
    regions = lsplit.training_points(N_NETS, OMEGA)
    outer_rings = [pts["interior"] for pts in regions[:-1]]
    for ring in outer_rings[1:]:
        assert jnp.array_equal(ring, outer_rings[0])
    for pts in regions[:-1]:
        s = size(pts["interior"])
        assert float(s.min()) > H and float(s.max()) <= 1.0
    assert float(size(regions[-1]["interior"]).min()) < 0.05


def test_zoom_input_is_x_over_ratio_to_the_k():
    model = SplitModel([Zoom(k) for k in range(N_NETS)], R, H)
    x = jnp.array([[0.02, 0.01], [-0.01, -0.015]])
    for k in range(N_NETS):
        assert jnp.allclose(model.region(k, x), x / R**k)


def test_neighbours_overlap_by_a_factor_two():
    regions = lsplit.training_points(N_NETS, OMEGA)
    for k in range(N_NETS - 1):
        outer = R**k * regions[k]["interior"]
        inner = R ** (k + 1) * regions[k + 1]["interior"]
        lo, hi = H * R**k, R ** (k + 1)
        assert hi / lo == 2.0
        assert jnp.all(size(outer) > lo)
        assert jnp.all(size(inner) <= hi + 1e-12)
        shared = inner[size(inner) > lo]
        assert shared.shape[0] > 0
        assert jnp.all(which_network(shared) == k)


def test_match_squares_sit_on_the_neighbours():
    regions = lsplit.training_points(N_NETS, OMEGA)
    for k, pts in enumerate(regions):
        assert jnp.allclose(size(pts["outer"]), 1.0)
        if k > 0:
            in_outer_net = R * pts["outer"]
            assert jnp.allclose(size(in_outer_net), R)
            assert H < R <= 1.0
        if pts["inner"] is not None:
            assert jnp.allclose(size(pts["inner"]), H)
            switch = R**k * pts["inner"]
            assert jnp.all(which_network(1.01 * switch) == k)
            assert jnp.all(which_network(0.99 * switch) == k + 1)
            in_inner_net = pts["inner"] / R
            assert jnp.allclose(size(in_inner_net), H / R)
            assert H / R <= 1.0


# ---------- Plot ----------
def plot_nesting(zooms=(1.0, R, R**2)):
    regions = lsplit.training_points(N_NETS, OMEGA)
    fig, axes = plt.subplots(2, len(zooms), figsize=(4.2 * len(zooms), 8.4))
    cmap = matplotlib.colors.ListedColormap(COLORS[:N_NETS])
    for col, half in enumerate(zooms):
        X, Y, pts = eval_grid(half)
        k = which_network(pts).reshape(X.shape).astype(float)
        k = jnp.where(in_wedge(X, Y, OMEGA), k, jnp.nan)
        ax = axes[0, col]
        ax.pcolormesh(X, Y, k, cmap=cmap, vmin=-0.5, vmax=N_NETS - 0.5, alpha=0.6)
        for j in range(1, N_NETS):
            s = H * R ** (j - 1)
            ax.plot([s, s, -s, -s, 0], [0, s, s, -s, -s], "k:", lw=0.8)
        ax.set_title(f"which network answers, |x|, |y| < {half:g}")

        ax = axes[1, col]
        for j, pts_j in enumerate(regions):
            ax.scatter(*(R**j * pts_j["interior"]).T, s=2, color=COLORS[j], alpha=0.35)
            for key, marker in (("outer", "s"), ("inner", "x")):
                if pts_j[key] is not None:
                    ax.scatter(*(R**j * pts_j[key]).T, s=10, marker=marker, color=COLORS[j])
        ax.set_title(f"training points, |x|, |y| < {half:g}")
        for ax in axes[:, col]:
            ax.plot(0.0, 0.0, "k+", ms=12)
            ax.set_xlim(-half, half)
            ax.set_ylim(-half, half)
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.3)
    handles = [
        matplotlib.patches.Patch(color=COLORS[j], alpha=0.6, label=f"network {j}")
        for j in range(N_NETS)
    ]
    handles += [
        matplotlib.lines.Line2D([], [], ls="", marker="s", color="gray", label="outer match square"),
        matplotlib.lines.Line2D([], [], ls="", marker="x", color="gray", label="inner match square"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.suptitle(f"{N_NETS} nested networks on the L-shape, zoomed by {1 / R:g} per column")
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    PLOT_DIR.mkdir(exist_ok=True)
    path = PLOT_DIR / f"lshape_nesting_{N_NETS}nets.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    tests = [(name, f) for name, f in globals().items() if name.startswith("test_")]
    for name, f in tests:
        f()
        print(f"passed  {name}")
    print(f"All {len(tests)} tests passed.")
    print(f"saved   {plot_nesting().relative_to(REPO_ROOT)}")
