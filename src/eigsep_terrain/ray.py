import numpy as np
import healpy

from .utils import R_earth

dtype_r = np.float32
dtype_i = np.int32

# Ray status from the ray_trace_adaptive tracers.
HIT, ESCAPED, LEFT_DEM = 0, 1, 2

def healpix_rays(nside, dtype=dtype_r):
    npix = healpy.nside2npix(nside)
    px = np.arange(npix)
    rays = np.array(healpy.pix2vec(nside, px), dtype=dtype)
    return rays

def calc_maxiter(E, N, U, start_point, delta_r_m=1, r_max=None, dtype=dtype_r):
    '''Return the maximum iterations needed to resolve distances for ray tracing.'''
    if r_max is None:
        corners = np.array([[E[0],  N[0],  U[0, 0]],
                            [E[0],  N[-1], U[-1, 0]],
                            [E[-1], N[0],  U[0, -1]],
                            [E[-1], N[-1], U[-1, -1]]], dtype=dtype)
        r_max = np.linalg.norm(corners - start_point[None, :], axis=1).max()
    if np.isnan(r_max):
        raise ValueError(
            f"r_max is NaN; start_point={start_point} may be outside DEM."
        )
    return int(np.ceil(r_max / delta_r_m))

def ray_trace_basic(E, N, U, start_point, rays, delta_r_m=1,
                    r_start=None, max_iter=4096, dtype=dtype_r):
    '''Return the distance along a ray grid from a ENU start_point until a
    ray intersects the terrain, in steps of delta_r_m [m]. Returns distance
    [m] in ray order, with non-intersecting rays set to NaN.'''
    E = np.asarray(E, dtype=dtype)
    N = np.asarray(N, dtype=dtype)
    U = np.asarray(U, dtype=dtype, order='C')
    start_point = np.asarray(start_point, dtype=dtype)
    rays = np.asarray(rays, dtype=dtype)
    delta_r_m = dtype(delta_r_m)
    dE = E[1] - E[0]
    dN = N[1] - N[0]
    inv_dE = dtype(1.0) / dE
    inv_dN = dtype(1.0) / dN
    Nn, Ne = U.shape
    assert rays.shape[0] == 3
    dr_vec = delta_r_m * rays
    if r_start is None:
        r = np.full(rays.shape[1:], delta_r_m, dtype=dtype)
    else:
        r = np.asarray(r_start, dtype=dtype)
    active = ~np.isnan(r)
    inds = np.flatnonzero(active)
    points_m = start_point[:, None] + r[None, inds] * rays[:, inds]
    for i in range(2, max_iter):
        # E, N are pixel centres: round to the nearest one
        e_px = np.floor((points_m[0] - E[0]) * inv_dE + 0.5)
        e_px = e_px.astype(dtype_i).clip(0, Ne - 1)
        n_px = np.floor((points_m[1] - N[0]) * inv_dN + 0.5)
        n_px = n_px.astype(dtype_i).clip(0, Nn - 1)
        u_m = U[n_px, e_px]
        # prune to points that are above ground
        active = (points_m[2] > u_m)
        inds = inds[active]
        if inds.size == 0:
            break
        # take a step along the ray
        r[inds] += delta_r_m
        points_m = points_m[:, active] + dr_vec[:, inds]
        # check if out of bounds
        active = (E[0] <= points_m[0]) & (points_m[0] <= E[-1])
        active &= (N[0] <= points_m[1]) & (points_m[1] <= N[-1])
        r[inds[~active]] = np.nan  # set newly out-of-bounds rays to nan
        # prune to points that are in bounds
        inds = inds[active]
        points_m = points_m[:, active]
        if inds.size == 0:
            break
    # Any remaining active pixels should be set to nan
    r[inds] = np.nan
    return r


def ray_distance_coarse_to_fine(E, N, U, start_point, rays,
                                 coarse_delta=5.0, fine_delta=1.0,
                                 dtype=dtype_r):
    '''Two-pass coarse-to-fine ray trace. First pass uses coarse_delta step
    size; the second pass refines from just before the coarse hit using
    fine_delta. Returns distances in rays.shape[1:], NaN for misses.'''
    max_iter_coarse = calc_maxiter(E, N, U, start_point, delta_r_m=coarse_delta)
    r_coarse = ray_trace_basic(E, N, U, start_point, rays,
                               delta_r_m=dtype(coarse_delta),
                               max_iter=max_iter_coarse, dtype=dtype)
    r_start = np.where(
        np.isnan(r_coarse),
        np.nan,
        np.maximum(r_coarse - dtype(coarse_delta), dtype(fine_delta)),
    ).astype(dtype)
    max_iter_fine = int(np.ceil(2 * coarse_delta / fine_delta))
    return ray_trace_basic(E, N, U, start_point, rays,
                           delta_r_m=dtype(fine_delta), r_start=r_start,
                           max_iter=max_iter_fine, dtype=dtype)


def bilinear(E, N, U, x, y, xp=np):
    '''Bilinear height at (x, y) between the pixel centres E, N of U.
    Points outside the grid take the edge cell's plane.'''
    fx = (x - E[0]) / (E[1] - E[0])
    fy = (y - N[0]) / (N[1] - N[0])
    i = xp.clip(xp.floor(fx).astype(dtype_i), 0, E.shape[0] - 2)
    j = xp.clip(xp.floor(fy).astype(dtype_i), 0, N.shape[0] - 2)
    fx, fy = fx - i, fy - j
    return ((1 - fx) * ((1 - fy) * U[j, i] + fy * U[j + 1, i])
            + fx * ((1 - fy) * U[j, i + 1] + fy * U[j + 1, i + 1]))


def adaptive_setup(E, N, U, start_point, rays, center_en=None,
                   r_start=0.05, earth_r_m=R_earth, u_max=None,
                   dtype=dtype_r, xp=np):
    '''Arrays for the ray_trace_adaptive tracers: the origins as (3, Nr),
    the start distance and the distance to the DEM edge (the outer pixel
    centres) per ray, the curvature centre, 1/(2R) and the highest
    terrain.'''
    E, N = xp.asarray(E, dtype=dtype), xp.asarray(N, dtype=dtype)
    U = xp.asarray(U)  # a float DEM keeps its dtype: no copy
    rays = xp.asarray(rays, dtype=dtype)
    o = xp.asarray(start_point, dtype=dtype)
    if o.ndim == 1:
        if center_en is None:
            center_en = o[:2]
        o = o[:, None]
    else:
        if center_en is None and np.isfinite(earth_r_m):
            raise ValueError('center_en is needed with per-ray origins')
        if o.dtype != np.float64:
            # origins on the terrain: in float32 the first step can land
            # on either side of the surface (e.g. mirror rays)
            raise ValueError('per-ray origins need float64 (for JAX, '
                             'enable jax_enable_x64)')
    o = xp.broadcast_to(o, rays.shape)
    ce = xp.asarray(center_en[:2] if center_en is not None else (0, 0),
                    dtype=dtype)
    s0 = xp.broadcast_to(xp.asarray(r_start, dtype=dtype), rays.shape[1:])
    s_max = xp.full(rays.shape[1:], xp.inf, dtype=dtype)
    for u, p, A in ((rays[0], o[0], E), (rays[1], o[1], N)):
        safe = xp.where(u == 0, 1, u)
        lim = xp.where(u > 0, (A[-1] - p) / safe, (A[0] - p) / safe)
        s_max = xp.minimum(s_max, xp.where(u == 0, xp.inf, lim))
    half_inv_r = dtype(0.5 / earth_r_m)
    u_max = dtype(U.max() if u_max is None else u_max)
    return E, N, U, o, rays, s0, s_max, ce, half_inv_r, u_max


def ray_trace_adaptive(E, N, U, start_point, rays, center_en=None,
                       r_start=0.05, earth_r_m=R_earth, min_step_m=0.5,
                       tol_m=0.05, u_max=None, dtype=np.float64):
    '''First terrain hit along rays, with a status per ray.

    Marches on the bilinear DEM, lowered by the Earth's curvature
    r_h^2 / (2 earth_r_m) about center_en (r_h the horizontal distance;
    np.inf for none), in steps max(min_step_m, height above terrain / 4),
    then bisects the crossing to tol_m. start_point is (3,) or one origin
    per ray (3, Nr), e.g. mirror rays leaving the terrain; per-ray origins
    need center_en, the point the DEM heights are measured about, and
    float64: from an origin on the terrain, a float32 first step (r_start
    [m]) can land on either side of the surface. A float32 DEM is not
    copied.

    A ray ESCAPED once it is above u_max (default the highest terrain),
    lowered by the curvature, and rising relative to it: the clearance is
    convex along the ray, so it never comes back. A ray that leaves the
    DEM below that height is LEFT_DEM.

    Returns distance [m] (NaN unless HIT) and status (HIT, ESCAPED or
    LEFT_DEM), each of shape (Nr,).'''
    E, N, U, o, rays, s0, s_max, ce, hr, u_max = adaptive_setup(
        E, N, U, start_point, rays, center_en, r_start, earth_r_m, u_max,
        dtype)

    def probe(s, k):
        x, y, z = o[:, k] + s * rays[:, k]
        dx, dy = x - ce[0], y - ce[1]
        lift = z + hr * (dx * dx + dy * dy)
        rate = rays[2, k] + 2 * hr * (dx * rays[0, k] + dy * rays[1, k])
        return lift - bilinear(E, N, U, x, y), lift - u_max, rate

    r = np.full(rays.shape[1], np.nan, dtype=dtype)
    status = np.full(rays.shape[1], LEFT_DEM, dtype=np.int8)
    k = np.flatnonzero(s0 < s_max)
    s = s0[k].copy()
    prev = s.copy()
    hits = [(k[:0], s[:0], s[:0])]  # (ray, lo, hi): the crossings
    while k.size:
        h, lift, rate = probe(s, k)
        hit = h < 0
        esc = ~hit & (lift > 0) & (rate >= 0)
        status[k[hit]] = HIT
        status[k[esc]] = ESCAPED
        hits.append((k[hit], prev[hit], s[hit]))
        prev, s = s, s + np.maximum(dtype(min_step_m), h / 4)
        gone = ~hit & ~esc & (s >= s_max[k])
        status[k[gone & (lift > 0)]] = ESCAPED
        go = ~hit & ~esc & ~gone
        k, s, prev = k[go], s[go], prev[go]
    k, lo, hi = (np.concatenate(a) for a in zip(*hits))
    while k.size:
        done = hi - lo <= tol_m
        r[k[done]] = (lo[done] + hi[done]) / 2
        k, lo, hi = k[~done], lo[~done], hi[~done]
        mid = (lo + hi) / 2
        up = probe(mid, k)[0] >= 0
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return r, status
