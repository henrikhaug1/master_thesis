import jax.numpy as jnp

from src.sampling import Domain, segment_points


def polar(x, y):
    return jnp.sqrt(x**2 + y**2), jnp.mod(jnp.arctan2(y, x), 2 * jnp.pi)


def in_wedge(x, y, omega):
    _, theta = polar(x, y)
    return theta <= omega + 1e-6


def square_radius(theta):
    return 1.0 / jnp.maximum(jnp.abs(jnp.cos(theta)), jnp.abs(jnp.sin(theta)))


def wedge_domain(omega):
    return Domain(
        lo=(-1.0, -1.0),
        hi=(1.0, 1.0),
        inside=lambda x, y: in_wedge(x, y, omega),
        center=(0.0, 0.0),
        theta_range=(0.0, omega),
        r_max_fn=square_radius,
    )


def square_points(h, omega, density):
    corners = [(h, -h), (h, h), (-h, h), (-h, -h), (h, -h)]
    pts = jnp.concatenate(
        [
            segment_points(a, b, density=density, endpoint=False)
            for a, b in zip(corners, corners[1:])
        ]
    )
    _, theta = polar(pts[:, 0], pts[:, 1])
    return pts[(theta > 1e-6) & (theta < omega - 1e-6)]


def edge_points(start, omega, density):
    n = max(8, round(density))
    c, s = float(jnp.cos(omega)), float(jnp.sin(omega))
    exit_r = 1.0 / max(abs(c), abs(s))
    end = (exit_r * c, exit_r * s)
    edge_0 = segment_points((start, 0.0), (1.0, 0.0), n=n)
    edge_omega = segment_points((start * end[0], start * end[1]), end, n=n)
    return jnp.concatenate([edge_0, edge_omega])


def arc_points(r, omega, n):
    theta = jnp.linspace(0.0, omega, n + 2)[1:-1]
    return r * jnp.stack([jnp.cos(theta), jnp.sin(theta)], axis=-1)


def in_wedge_outside(x, y, omega, hole):
    return in_wedge(x, y, omega) & (jnp.maximum(jnp.abs(x), jnp.abs(y)) > hole)
