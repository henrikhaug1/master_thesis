"""Checks the quadrature rules of src.quadrature and the H1 error of src.metrics.

Run with `python tests/test_h1_error.py`, or with pytest if installed.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from src.metrics import rel_h1_errors  # noqa: E402
from src.quadrature import (  # noqa: E402
    composite_gauss_legendre,
    gauss_legendre,
    graded_breaks,
)

pi = jnp.pi


def test_gauss_legendre_is_exact_for_degree_2n_minus_1():
    x, w = gauss_legendre(5)
    for k in range(10):  # degrees 0..9 = 2n - 1
        exact = 2.0 / (k + 1) if k % 2 == 0 else 0.0
        assert abs(jnp.sum(w * x**k) - exact) < 1e-13, k


def test_smooth_integral():
    x, w = composite_gauss_legendre(graded_breaks(0.0, 1.0, 100, 40), n=5)
    assert abs(jnp.sum(w * jnp.sin(pi * x) ** 2) - 0.5) < 1e-13


def test_singular_integral():
    """The integral of x^(-2/3) over [0, 1] is 3: finite, but the integrand is
    infinite at 0. Equal panels alone get it badly wrong; graded ones do not."""
    x, w = composite_gauss_legendre(graded_breaks(0.0, 1.0, 100, 40), n=5)
    assert abs(jnp.sum(w * x ** (-2 / 3)) - 3.0) < 1e-4
    x, w = composite_gauss_legendre(graded_breaks(0.0, 1.0, 100, 0), n=5)
    assert abs(jnp.sum(w * x ** (-2 / 3)) - 3.0) > 1e-2


def test_h1_errors_of_a_scaled_solution():
    """u_pred = (1 + eps) u_exact has relative error eps in every norm."""
    x, w = composite_gauss_legendre(graded_breaks(0.0, 1.0, 100, 0), n=5)
    eps = 1e-3
    u, du = jnp.sin(pi * x), pi * jnp.cos(pi * x)
    errs = rel_h1_errors((1 + eps) * u, u, (1 + eps) * du, du, w)
    for name, value in errs.items():
        assert abs(value - eps) < 1e-12, name


def test_h1_seminorm_sees_what_l2_misses():
    """A small, fast wiggle: tiny in L2, large in the gradient.

    e = eps sin(k pi x) has ||e|| = eps / sqrt(2) and ||e'|| = eps k pi / sqrt(2),
    so the gradient error is k times larger relative to the L2 error, after
    normalising by the exact solution sin(pi x).
    """
    x, w = composite_gauss_legendre(graded_breaks(0.0, 1.0, 200, 0), n=5)
    eps, k = 1e-3, 50
    u, du = jnp.sin(pi * x), pi * jnp.cos(pi * x)
    e, de = eps * jnp.sin(k * pi * x), eps * k * pi * jnp.cos(k * pi * x)
    errs = rel_h1_errors(u + e, u, du + de, du, w)
    assert abs(errs["l2_quad"] - eps) < 1e-10
    assert abs(errs["h1_semi"] - k * eps) < 1e-10


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
