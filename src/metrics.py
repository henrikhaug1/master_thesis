import jax
import jax.numpy as jnp
import flax.nnx as nnx
from jax import Array


def rel_l2_error(u_pred: Array, u_exact: Array) -> float:
    return float(jnp.linalg.norm(u_pred - u_exact) / jnp.linalg.norm(u_exact))


def max_error(u_pred: Array, u_exact: Array) -> float:
    return float(jnp.max(jnp.abs(u_pred - u_exact)))


def _sq_norm(v: Array, weights: Array) -> Array:
    """sum_i w_i |v_i|^2: the squared L2 norm of v by quadrature. v is (N,) for
    a scalar field or (N, d) for a gradient."""
    v = jnp.reshape(v, (len(weights), -1))
    return jnp.sum(weights * jnp.sum(v**2, axis=1))


def rel_h1_errors(
    u_pred: Array, u_exact: Array, grad_pred: Array, grad_exact: Array, weights: Array
) -> dict[str, float]:
    """Relative errors in the L2 norm, the H1 seminorm and the full H1 norm,
    each an integral evaluated with the quadrature `weights`.

    With e = u_pred - u_exact:
        l2_quad:  ||e||_L2 / ||u||_L2
        h1_semi:  ||grad e||_L2 / ||grad u||_L2  -- the error in the gradient
        h1:       sqrt(||e||^2 + ||grad e||^2) / sqrt(||u||^2 + ||grad u||^2)

    The points must be the nodes of a quadrature rule for the domain, so the
    sums approximate integrals; see src.quadrature. rel_l2_error instead
    compares plain point sums, which equals l2_quad only on an evenly spaced
    grid and a smooth error.
    """
    e2 = _sq_norm(u_pred - u_exact, weights)
    u2 = _sq_norm(u_exact, weights)
    de2 = _sq_norm(grad_pred - grad_exact, weights)
    du2 = _sq_norm(grad_exact, weights)
    return {
        "l2_quad": float(jnp.sqrt(e2 / u2)),
        "h1_semi": float(jnp.sqrt(de2 / du2)),
        "h1": float(jnp.sqrt((e2 + de2) / (u2 + du2))),
    }


def n_params(model: nnx.Module) -> int:
    return sum(
        a.size for a in jax.tree.leaves(nnx.to_pure_dict(nnx.state(model, nnx.Param)))
    )
