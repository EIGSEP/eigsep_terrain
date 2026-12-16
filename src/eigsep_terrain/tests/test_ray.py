"""Tests for eigsep_corr.io"""
import copy
import os
import pytest
import jax
import numpy as np
import healpy
from eigsep_terrain.ray import (ray_trace_basic, healpix_rays, calc_maxiter,
                                  ray_distance_coarse_to_fine)


class TestUtils:

    def test_ray_trace_basic(self):
        '''Unit test for calc_az_bin_range'''
        npnts = 512
        E = np.linspace(-1000, 1000, npnts)
        N = np.linspace(-1000, 1000, npnts)
        U = np.ones((npnts, npnts), dtype=float)
        start_point = np.array([0, 0, 2], dtype=float)
        nside = 128
        rays = healpix_rays(nside)
        rays_2d = rays.reshape(rays.shape[0], -1) 
        r = ray_trace_basic(E, N, U, start_point, rays_2d)
        npix = healpy.nside2npix(nside)
        px = np.arange(npix)
        th, phi = healpy.pix2ang(nside, ipix=px)
        assert np.all(np.isnan(r[th < np.pi/2]))
        assert np.all(r[th > 1.01 * np.pi/2] >= 1)


def _flat_dem(npnts=128, extent=10.0, dtype=np.float32):
    E = np.linspace(-extent, extent, npnts, dtype=dtype)
    N = np.linspace(-extent, extent, npnts, dtype=dtype)
    U = np.zeros((npnts, npnts), dtype=dtype)
    return E, N, U


def _sloped_dem(npnts=128, extent=10.0, a=0.1, b=-0.05, dtype=np.float32):
    E = np.linspace(-extent, extent, npnts, dtype=dtype)
    N = np.linspace(-extent, extent, npnts, dtype=dtype)
    EE, NN = np.meshgrid(E, N)
    U = (a * EE + b * NN).astype(dtype)
    return E, N, U, a, b


def _normalize(rays, eps=1e-12):
    rays = np.asarray(rays, dtype=np.float32)
    n = np.linalg.norm(rays, axis=0, keepdims=True)
    return rays / (n + eps)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ray_trace_basic_flat_ground_downward_matches_analytic_within_step(dtype):
    """Flat ground U=0. Downward rays should hit at r=z0/(-ray_z) within ~1 step."""
    E, N, U = _flat_dem(dtype=dtype)
    start = np.array([0.0, 0.0, 1.0], dtype=dtype)

    rays = np.array(
        [
            [0.0, 0.1, 0.0],   # x
            [0.0, 0.0, 0.1],   # y
            [-1.0, -0.5, -0.2] # z (down)
        ],
        dtype=dtype,
    )
    rays = rays / np.linalg.norm(rays, axis=0, keepdims=True)

    delta = dtype(0.02)
    r = ray_trace_basic(E, N, U, start, rays, delta_r_m=delta, max_iter=20000)
    assert r.shape == (3,)
    assert np.all(np.isfinite(r))

    expected = start[2] / (-rays[2])
    assert np.all(np.abs(r - expected) <= (delta * 1.05))


@pytest.mark.parametrize("dtype", [np.float32])
def test_ray_trace_basic_upward_and_horizontal_return_nan(dtype):
    """Flat ground; upward or horizontal rays should return NaN (no hit)."""
    E, N, U = _flat_dem(dtype=dtype)
    start = np.array([0.0, 0.0, 1.0], dtype=dtype)

    rays_up = np.array([[0.0, 0.1], [0.0, 0.0], [1.0, 0.5]], dtype=dtype)
    rays_up = rays_up / np.linalg.norm(rays_up, axis=0, keepdims=True)

    # avoid div-by-zero in normalization; resulting z=0 rays are still horizontal
    rays_h = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=dtype)
    rays_h = rays_h / np.linalg.norm(rays_h + 1e-12, axis=0, keepdims=True)

    r_up = ray_trace_basic(E, N, U, start, rays_up, delta_r_m=dtype(0.05), max_iter=4000)
    r_h = ray_trace_basic(E, N, U, start, rays_h, delta_r_m=dtype(0.05), max_iter=4000)

    assert np.all(np.isnan(r_up))
    assert np.all(np.isnan(r_h))


@pytest.mark.parametrize("dtype", [np.float32])
def test_ray_trace_basic_leaves_dem_returns_nan(dtype):
    """Small DEM, strong horizontal component: leave bounds before hit -> NaN."""
    E, N, U = _flat_dem(npnts=128, extent=1.0, dtype=dtype)
    start = np.array([0.0, 0.0, 1.0], dtype=dtype)

    rays = np.array([[10.0], [0.0], [-1.0]], dtype=dtype)
    rays = rays / np.linalg.norm(rays, axis=0, keepdims=True)

    r = ray_trace_basic(E, N, U, start, rays, delta_r_m=dtype(0.02), max_iter=2000)
    assert r.shape == (1,)
    assert np.isnan(r[0])


@pytest.mark.parametrize("dtype", [np.float32])
def test_ray_trace_basic_start_below_ground_returns_first_step(dtype):
    """Current behavior: algorithm starts at r=delta_r_m, so below-ground returns delta."""
    E, N, U = _flat_dem(dtype=dtype)
    start = np.array([0.0, 0.0, -1.0], dtype=dtype)

    rays = np.array([[0.0], [0.0], [-1.0]], dtype=dtype)
    rays = rays / np.linalg.norm(rays, axis=0, keepdims=True)

    delta = dtype(0.05)
    r = ray_trace_basic(E, N, U, start, rays, delta_r_m=delta, max_iter=100)
    assert r.shape == (1,)
    assert np.isfinite(r[0])
    assert r[0] == pytest.approx(float(delta), rel=0, abs=0)


@pytest.mark.parametrize("dtype", [np.float32])
def test_ray_trace_basic_sloped_plane_vertical_ray(dtype):
    """Sloped plane U(E,N)=aE+bN; a vertical ray should hit at analytic distance."""
    E, N, U, a, b = _sloped_dem(npnts=256, extent=10.0, a=0.1, b=-0.05, dtype=dtype)

    # Use exact grid points to match U lookup (nearest-neighbor index) behavior.
    x0 = E[100]
    y0 = N[120]
    z0 = dtype(5.0)
    start = np.array([x0, y0, z0], dtype=dtype)

    rays = np.array([[0.0], [0.0], [-1.0]], dtype=dtype)
    delta = dtype(0.01)

    r = ray_trace_basic(E, N, U, start, rays, delta_r_m=delta, max_iter=200000)
    assert r.shape == (1,)
    assert np.isfinite(r[0])

    ground = a * x0 + b * y0
    expected = (z0 - ground)
    assert abs(r[0] - expected) <= float(delta) * 1.05


def test_ray_distance_coarse_to_fine_flat_ground():
    """Coarse-to-fine result agrees with analytic hit on flat ground."""
    dtype = np.float32
    E = np.linspace(-10, 10, 256, dtype=dtype)
    N = np.linspace(-10, 10, 256, dtype=dtype)
    U = np.zeros((256, 256), dtype=dtype)
    start = np.array([0., 0., 2.], dtype=dtype)

    rays = np.array([[0., 0.1, 0.], [0., 0., 0.1], [-1., -1., -0.5]],
                    dtype=dtype)
    rays = rays / np.linalg.norm(rays, axis=0, keepdims=True)

    r = ray_distance_coarse_to_fine(E, N, U, start, rays,
                                    coarse_delta=0.5, fine_delta=0.1)

    assert r.shape == (3,)
    assert np.all(np.isfinite(r))
    # analytic: downward ray hits U=0 at r = z0 / |ray_z|
    expected = start[2] / np.abs(rays[2])
    np.testing.assert_allclose(r, expected, atol=0.5)


def test_ray_distance_coarse_to_fine_sky_rays_are_nan():
    """Upward rays have no intersection and must return NaN."""
    dtype = np.float32
    E = np.linspace(-10, 10, 128, dtype=dtype)
    N = np.linspace(-10, 10, 128, dtype=dtype)
    U = np.zeros((128, 128), dtype=dtype)
    start = np.array([0., 0., 1.], dtype=dtype)

    rays = np.array([[0., 0.1], [0., 0.], [1., 0.5]], dtype=dtype)
    rays = rays / np.linalg.norm(rays, axis=0, keepdims=True)

    r = ray_distance_coarse_to_fine(E, N, U, start, rays,
                                    coarse_delta=1.0, fine_delta=0.2)
    assert np.all(np.isnan(r))


def _tracers():
    out = [ray_trace_basic]
    try:
        from eigsep_terrain.ray_numba import ray_trace_basic_numba, nb
        if nb is not None:
            out.append(ray_trace_basic_numba)
    except ImportError:
        pass
    from eigsep_terrain.ray_jax import ray_trace_basic_jax
    return out + [ray_trace_basic_jax]


@pytest.mark.parametrize("trace", _tracers())
def test_ray_trace_basic_looks_up_the_nearest_pixel_centre(trace):
    """E, N are pixel centres: pixel i covers E[i] +/- dE / 2 (#31)."""
    E = N = np.arange(16, dtype=np.float32)
    U = np.zeros((16, 16), dtype=np.float32)
    U[8, 8] = 5.0
    x = np.array([7.6, 8.4, 7.4, 8.6], dtype=np.float32)
    starts = [np.array([xi, 8.0, 10.0], dtype=np.float32) for xi in x]
    down = np.array([[0.0], [0.0], [-1.0]], dtype=np.float32)
    r = np.array([trace(E, N, U, s, down, delta_r_m=0.01, max_iter=2000)[0]
                  for s in starts])
    np.testing.assert_allclose(r, [5.0, 5.0, 10.0, 10.0], atol=0.02)


def _adaptive():
    from eigsep_terrain.ray import ray_trace_adaptive
    from eigsep_terrain.ray_jax import ray_trace_adaptive_jax
    out = [ray_trace_adaptive, ray_trace_adaptive_jax]
    try:
        from eigsep_terrain.ray_numba import ray_trace_adaptive_numba, nb
        if nb is not None:
            out.append(ray_trace_adaptive_numba)
    except ImportError:
        pass
    return out


def _down(n, el_deg, seed=0):
    rng = np.random.default_rng(seed)
    az = rng.uniform(0, 2 * np.pi, n)
    el = np.radians(el_deg)
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az),
                     -np.sin(el) * np.ones(n)])


@pytest.mark.parametrize("trace", _adaptive())
def test_ray_trace_adaptive_plane_exact(trace):
    """A plane is exact under bilinear lookup: the crossing to tol_m, from
    one origin or from per-ray origins (mirror rays)."""
    from eigsep_terrain.ray import HIT, ESCAPED, LEFT_DEM
    E = N = np.arange(-50.0, 50.5, 0.5)
    a, b = 0.1, -0.05
    U = a * E[None, :] + b * N[:, None]
    rays = np.concatenate([_down(20, np.linspace(10, 89, 20)),
                           [[0.0, -1.0], [0.0, 0.0], [1.0, -0.01]]], axis=1)
    for o, dt in ((np.array([3.0, -2.0, 4.0]), np.float32),
                  (np.array([np.linspace(-5, 5, 22), np.zeros(22),
                             np.full(22, 4.0)]), np.float64)):
        with jax.enable_x64(dt == np.float64):
            r, st = trace(E, N, U, o, rays, center_en=(0, 0),
                          earth_r_m=np.inf, tol_m=1e-3, dtype=dt)
        o2 = o.reshape(3, -1)
        exp = ((o2[2] - a * o2[0] - b * o2[1])
               / (a * rays[0] + b * rays[1] - rays[2]))
        np.testing.assert_array_equal(st, [HIT] * 20 + [ESCAPED, LEFT_DEM])
        np.testing.assert_allclose(r[:20], exp[..., :20].ravel(), atol=1e-3)
        assert np.all(np.isnan(r[20:]))


@pytest.mark.parametrize("trace", _adaptive())
def test_ray_trace_adaptive_per_ray_origins_need_float64(trace):
    """Origins on the terrain: float32 can start a ray below it."""
    E = N = np.arange(-50.0, 50.5, 0.5)
    U = np.zeros((E.size, E.size))
    o = np.zeros((3, 2))
    with pytest.raises(ValueError, match='float64'):
        trace(E, N, U, o, _down(2, 30.0), center_en=(0, 0),
              dtype=np.float32)


@pytest.mark.parametrize("trace", _adaptive())
def test_ray_trace_adaptive_curvature(trace):
    """Flat ground under a curved Earth: hit where z = -r_h^2 / 2R, and a
    ray too shallow for a root escapes."""
    from eigsep_terrain.ray import HIT, ESCAPED
    E = N = np.arange(-3000.0, 3001.0, 10.0)
    U = np.zeros((E.size, E.size))
    R, H = 1e4, 10.0
    el = np.array([30.0, 10.0, 5.0, 2.0])
    rays = _down(4, el)
    r, st = trace(E, N, U, np.array([0, 0, H]), rays, earth_r_m=R,
                  tol_m=1e-3, dtype=np.float64)
    s, c2 = np.sin(np.radians(el[:3])), np.cos(np.radians(el[:3])) ** 2
    exp = (s - np.sqrt(s ** 2 - 2 * H * c2 / R)) * R / c2
    np.testing.assert_array_equal(st, [HIT, HIT, HIT, ESCAPED])
    np.testing.assert_allclose(r[:3], exp, atol=1e-3)


@pytest.mark.parametrize("trace", _adaptive())
def test_ray_trace_adaptive_rotation(trace):
    """Turn terrain, origin and rays by one angle about the origin: the
    distances do not change (to 1e-3) and neither do the statuses."""
    def hills(x, y):
        return (8 * np.exp(-((x - 30) ** 2 + (y - 10) ** 2) / 800)
                + 5 * np.sin(x / 23) * np.cos(y / 31) + 0.03 * x)

    E = N = np.arange(-150.0, 150.25, 0.5)
    o = np.array([2.0, -3.0, 12.0])
    # every outcome falls inside the disk the turned grids share
    el = np.concatenate([np.linspace(-80, -15, 150), np.linspace(10, 80, 150)])
    rays = _down(300, el, seed=1)
    out = []
    for ang in (0.0, 0.7, np.pi / 2):
        c, s = np.cos(ang), np.sin(ang)
        x, y = np.meshgrid(E - o[0], N - o[1])  # rotated frame, about o
        U = hills(o[0] + c * x + s * y, o[1] - s * x + c * y)
        rot = np.array([c * rays[0] - s * rays[1],
                        s * rays[0] + c * rays[1], rays[2]])
        out.append(trace(E, N, U, o, rot, earth_r_m=6371e3, tol_m=1e-4,
                         u_max=20.0, dtype=np.float64))
    for r, st in out[1:]:
        np.testing.assert_array_equal(st, out[0][1])
        np.testing.assert_allclose(r, out[0][0], rtol=1e-3)
    assert np.sum(np.isfinite(out[0][0])) > 100
