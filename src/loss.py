import jax.numpy as jnp


def dirichlet_loss(model, pts, values=0.0):
    """Mean squared misfit between u and the prescribed `values` at `pts`."""
    u = model(pts)[:, 0]
    return jnp.mean((u - values) ** 2)


def loss_fn(
    model,
    collocation,
    residual,
    ic_fn=None,
    bc_fn=None,
    hard_constraints=False,
    w_res=1.0,
    w_ic=1.0,
    w_bc=1.0,
    weights=None,
):
    if ic_fn is None and bc_fn is None and not hard_constraints:
        raise ValueError(
            "Define boundary- or initial conditions, or pass hard_constraints=True "
        )
    r2 = residual(model, collocation) ** 2
    if weights is None:
        loss = w_res * jnp.mean(r2)
    else:
        loss = w_res * jnp.sum(weights * r2) / jnp.sum(weights)
    if ic_fn is not None:
        loss += w_ic * ic_fn(model)
    if bc_fn is not None:
        loss += w_bc * bc_fn(model)
    return loss


def ritz_loss(
    model,
    collocation,
    energy,
    bc_fn=None,
    hard_constraints=False,
    w_bc=1.0,
    weights=None,
):
    """Deep Ritz loss (E and Yu, 2018): the energy of u, plus a boundary term.

    For -u'' = f (or -Laplace(u) = f) the energy is E(v) = int 1/2 |grad v|^2 - f v,
    and the exact u is its minimizer among the v that satisfy the BCs. For any
    such v,
        E(v) - E(u) = 1/2 int |grad(v - u)|^2,
    so the loss sees the error through its gradient. The residual loss sees
    only Laplace(v - u), and is blind to errors with Laplace(e) = 0.

    energy(model, pts) gives the integrand 1/2 |grad v|^2 - f v at each point;
    the loss is its mean, or its weighted mean with `weights`: the integral
    divided by the size of the domain. Unlike the residual loss it is not
    >= 0; its minimum is E(u) < 0.

    Dirichlet BCs are not natural for the energy: without them its minimizer
    has zero normal derivative on the boundary. A soft penalty (bc_fn) has to
    hold the boundary values against the flux of u there, so it needs a large
    w_bc, and cannot hold them where that flux is infinite, as at a corner
    singularity on the boundary. Use hard constraints there.
    """
    if bc_fn is None and not hard_constraints:
        raise ValueError("Define boundary conditions, or pass hard_constraints=True")
    e = energy(model, collocation)
    if weights is None:
        loss = jnp.mean(e)
    else:
        loss = jnp.sum(weights * e) / jnp.sum(weights)
    if bc_fn is not None:
        loss += w_bc * bc_fn(model)
    return loss


def split_loss(model, regions, residual, w_match=1.0):
    total = 0.0
    for k, pts in enumerate(regions):
        u_k = model.local(k)
        loss = jnp.mean(residual(u_k, k, pts["interior"]) ** 2)
        for p, values, weight in pts["dirichlet"]:
            loss += weight * dirichlet_loss(u_k, p, values)
        neighbours = ((k - 1, pts["outer"] if k > 0 else None), (k + 1, pts["inner"]))
        for j, p in neighbours:
            if p is not None:
                u_j = model.region(j, model.zoom(p, model.ratio**k))[:, 0]
                loss += w_match * dirichlet_loss(u_k, p, u_j)
        total += loss / model.ratio ** (2 * model.out_power * k)
    return total
