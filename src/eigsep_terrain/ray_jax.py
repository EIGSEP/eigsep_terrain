import jax
import jax.numpy as jnp
from jax import lax

from .ray import adaptive_setup, bilinear, R_earth, HIT, ESCAPED, LEFT_DEM

dtype_r = jnp.float32
dtype_i = jnp.int32

def ray_trace_basic_jax(E, N, U, start_point, rays, delta_r_m=1.0,
                        r_start=None, max_iter=4096, dtype=dtype_r):
    E = jnp.asarray(E, dtype=dtype)
    N = jnp.asarray(N, dtype=dtype)
    U = jnp.asarray(U, dtype=dtype)
    sp = jnp.asarray(start_point, dtype=dtype)
    rays = jnp.asarray(rays, dtype=dtype)
    delta_r_m = jnp.asarray(delta_r_m, dtype=dtype)

    Ne = E.shape[0]
    Nn = N.shape[0]
    Nr = rays.shape[1]

    E0, Emax = E[0], E[-1]
    N0, Nmax = N[0], N[-1]

    dE = (E[1] - E[0])
    dN = (N[1] - N[0])
    inv_dE = 1.0 / dE
    inv_dN = 1.0 / dN

    u_max = jnp.max(U)

    if r_start is None:
        r0 = jnp.full((Nr,), 0, dtype=dtype)
        active0 = jnp.ones((Nr,), dtype=jnp.bool_)
    else:
        r0 = jnp.asarray(r_start, dtype=dtype)
        active0 = ~jnp.isnan(r0)

    def step_fn(state):
        i, r, active = state

        pts = sp[:, None] + r[None, :] * rays
        px, py, pz = pts[0], pts[1], pts[2]

        in_bounds = (px >= E0) & (px <= Emax) & (py >= N0) & (py <= Nmax)
        live = active & in_bounds
        oob = active & (~in_bounds)

        # E, N are pixel centres: round to the nearest one
        e_px = jnp.floor((px - E0) * inv_dE + 0.5).astype(dtype_i)
        n_px = jnp.floor((py - N0) * inv_dN + 0.5).astype(dtype_i)
        e_px_c = jnp.clip(e_px, 0, Ne - 1)
        n_px_c = jnp.clip(n_px, 0, Nn - 1)
        u_m = U[n_px_c, e_px_c]

        active_next = live & (pz > u_m)
        r_next = jnp.where(active_next, r + delta_r_m, r)
        # check out of bounds
        r_next = jnp.where(oob, jnp.nan, r_next)
        return (i + 1, r_next, active_next)

    def cond_fn(state):
        i, r, active = state
        return (i < max_iter) & jnp.any(active)

    _, r_final, active_final = lax.while_loop(cond_fn, step_fn, (dtype_i(0), r0, active0))
    r_final = jnp.where(active_final, jnp.nan, r_final)
    return r_final

## JIT-compiled callable (max_iter treated as static)
ray_trace_basic_jax_jit = jax.jit(ray_trace_basic_jax, static_argnames=("max_iter",))

def ray_distance_coarse_to_fine(E, N, U, start_point, rays_2d,
                               delta_steps=(5.0, 1.0), max_iters=(4096, 4096),
                               dtype=dtype_r):
    """
    rays_2d: (3, Nr)
    Returns r: (Nr,)
    """
    coarse_delta = jnp.asarray(delta_steps[0], dtype=dtype)
    fine_delta   = jnp.asarray(delta_steps[1], dtype=dtype)
    coarse_iter  = int(max_iters[0])
    fine_iter    = int(max_iters[1])

    r_coarse = ray_trace_basic_jax_jit(
        E, N, U, start_point, rays_2d,
        delta_r_m=coarse_delta, max_iter=coarse_iter
    )
    r_start = jnp.where(
        jnp.isnan(r_coarse),
        jnp.nan,
        jnp.maximum(r_coarse - coarse_delta, fine_delta),
    )
    r_fine = ray_trace_basic_jax_jit(
        E, N, U, start_point, rays_2d,
        delta_r_m=fine_delta, r_start=r_start, max_iter=fine_iter
    )
    return jnp.where(jnp.isnan(r_coarse), jnp.nan, r_fine)

ray_distance_coarse_to_fine_jit = jax.jit(
    ray_distance_coarse_to_fine,
    static_argnames=("delta_steps", "max_iters"),
)


def ray_trace_adaptive_jax(E, N, U, start_point, rays, center_en=None,
                           r_start=0.05, earth_r_m=R_earth, min_step_m=0.5,
                           tol_m=0.05, u_max=None, dtype=None):
    '''ray_trace_adaptive (ray.py) as lax.while_loops over all rays: the
    march, then the bisection of the crossings. dtype defaults to float64
    if jax_enable_x64 is set, else float32 (per-ray origins then raise).'''
    if dtype is None:
        dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    E, N, U, o, rays, s0, s_max, ce, hr, u_max = adaptive_setup(
        E, N, U, start_point, rays, center_en, r_start, earth_r_m, u_max,
        dtype, xp=jnp)
    min_step = jnp.asarray(min_step_m, dtype=dtype)

    def probe(s):
        x, y, z = o + s * rays
        dx, dy = x - ce[0], y - ce[1]
        lift = z + hr * (dx * dx + dy * dy)
        rate = rays[2] + 2 * hr * (dx * rays[0] + dy * rays[1])
        return lift - bilinear(E, N, U, x, y, xp=jnp), lift - u_max, rate

    def march(state):
        s, prev, status, live = state
        h, lift, rate = probe(s)
        hit = live & (h < 0)
        esc = live & ~hit & (lift > 0) & (rate >= 0)
        move = live & ~hit & ~esc
        s_new = jnp.where(move, s + jnp.maximum(min_step, h / 4), s)
        gone = move & (s_new >= s_max)
        status = jnp.where(hit, HIT, status)
        status = jnp.where(esc | (gone & (lift > 0)), ESCAPED, status)
        return s_new, jnp.where(move, s, prev), status, move & ~gone

    status0 = jnp.full(rays.shape[1], LEFT_DEM, dtype=jnp.int8)
    s, lo, status, _ = lax.while_loop(
        lambda st: jnp.any(st[3]), march, (s0, s0, status0, s0 < s_max))

    def bisect(state):
        lo, hi, act = state
        mid = (lo + hi) / 2
        up = probe(mid)[0] >= 0
        lo = jnp.where(act & up, mid, lo)
        hi = jnp.where(act & ~up, mid, hi)
        return lo, hi, act & (hi - lo > tol_m)

    is_hit = status == HIT
    lo, hi, _ = lax.while_loop(lambda st: jnp.any(st[2]), bisect,
                               (lo, s, is_hit & (s - lo > tol_m)))
    return jnp.where(is_hit, (lo + hi) / 2, jnp.nan), status
