"""Quadrature rules, for measuring errors as integrals instead of point sums.

An error norm such as ||u' - u_theta'||_{L2} is an integral. On evenly spaced
points a plain mean approximates it well only if the integrand is smooth; the
derivative of a corner solution, u' ~ x^(alpha - 1), is infinite at x = 0, and
the integral then needs panels that shrink towards the singular point.
"""

import jax.numpy as jnp
from jax import Array


def gauss_legendre(n: int) -> tuple[Array, Array]:
    """The n-point Gauss-Legendre nodes and weights on [-1, 1].

    Computed with the Golub-Welsch algorithm: the nodes are the eigenvalues of
    the symmetric tridiagonal Jacobi matrix of the Legendre polynomials, and
    each weight is 2 times the squared first entry of its eigenvector. Exact
    for polynomials up to degree 2n - 1.
    """
    k = jnp.arange(1, n, dtype=float)
    off = k / jnp.sqrt(4.0 * k**2 - 1.0)
    nodes, vecs = jnp.linalg.eigh(jnp.diag(off, 1) + jnp.diag(off, -1))
    return nodes, 2.0 * vecs[0] ** 2


def composite_gauss_legendre(breaks: Array, n: int = 5) -> tuple[Array, Array]:
    """Nodes and weights of an n-point Gauss rule on every panel
    [breaks[i], breaks[i + 1]], flattened into one rule.

    Every node lies strictly inside its panel, so an integrand that is
    infinite at an end point of the interval is never evaluated there.
    """
    t, w = gauss_legendre(n)
    a, b = breaks[:-1, None], breaks[1:, None]
    x = (a + b) / 2 + (b - a) / 2 * t
    weights = (b - a) / 2 * w
    return x.ravel(), weights.ravel()


def graded_breaks(
    a: float, b: float, n_uniform: int, n_graded: int, ratio: float = 0.5
) -> Array:
    """Panel end points on [a, b], refined towards the end point a.

    [a, b] is split into n_uniform equal panels of width h, and the first of
    them, [a, a + h], is split again into n_graded panels whose widths shrink by
    `ratio` towards a: a + h * ratio^k. An integrand like (x - a)^(-2/3) is then
    smooth on every panel relative to its width, except the last tiny one,
    whose contribution is O((h * ratio^n_graded)^(1/3)).
    """
    h = (b - a) / n_uniform
    uniform = a + h * jnp.arange(1, n_uniform + 1)
    graded = a + h * ratio ** jnp.arange(n_graded, 0, -1, dtype=float)
    return jnp.concatenate([jnp.array([a], dtype=float), graded, uniform])
