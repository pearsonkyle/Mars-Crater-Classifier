"""Simple-crater topography and its degradation by topographic diffusion.

Fresh profile: a paraboloid bowl with a raised rim and an ejecta blanket falling as r^-3
(e.g. Melosh 1989; Fassett & Thomson 2014). Rim-to-floor depth is ``FRESH_DEPTH_RATIO`` * D,
the 1:5 depth-to-diameter of fresh Martian simple craters used by Morgan et al. (2025).
Degradation is linear diffusion dz/dt = kappa * laplacian(z) (Fassett & Thomson 2014), applied
exactly in Fourier space. kappa * t (m^2) is the single degradation parameter.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

FRESH_DEPTH_RATIO = 0.2  # rim-to-floor depth / diameter
RIM_HEIGHT_RATIO = 0.04  # rim height above the surroundings / diameter (Pike 1977: ~0.036)


def crater_profile(r_norm: FloatArray, depth_ratio: float = FRESH_DEPTH_RATIO) -> FloatArray:
    """Height / D at radial distance ``r_norm`` = r / R of a fresh simple crater."""
    r = np.asarray(r_norm, dtype=float)
    h = RIM_HEIGHT_RATIO
    floor = h - depth_ratio
    inside = floor + (h - floor) * r**2
    outside = h * np.maximum(r, 1.0) ** -3
    return np.where(r <= 1.0, inside, outside)


def crater_dem(
    size: int,
    pixel_m: float,
    diameter_m: float,
    center: tuple[float, float] | None = None,
    depth_ratio: float = FRESH_DEPTH_RATIO,
) -> FloatArray:
    """Square elevation grid (m) holding one fresh crater."""
    if size < 8 or pixel_m <= 0 or diameter_m <= 0:
        raise ValueError("need size >= 8, pixel_m > 0 and diameter_m > 0")
    cy, cx = center if center is not None else ((size - 1) / 2, (size - 1) / 2)
    y, x = np.mgrid[:size, :size].astype(float)
    r = np.hypot(x - cx, y - cy) * pixel_m / (diameter_m / 2)
    return crater_profile(r, depth_ratio) * diameter_m


def diffuse(z: FloatArray, pixel_m: float, kappa_t_m2: float) -> FloatArray:
    """Exact linear diffusion of a periodic grid for a time with kappa * t = ``kappa_t_m2``."""
    if kappa_t_m2 < 0:
        raise ValueError("kappa_t_m2 must be >= 0")
    if kappa_t_m2 == 0:
        return np.array(z, dtype=float)
    ny, nx = z.shape
    ky = 2 * np.pi * np.fft.fftfreq(ny, d=pixel_m)
    kx = 2 * np.pi * np.fft.rfftfreq(nx, d=pixel_m)
    k2 = ky[:, None] ** 2 + kx[None, :] ** 2
    return np.fft.irfft2(np.fft.rfft2(z) * np.exp(-kappa_t_m2 * k2), s=z.shape)


def radial_profile(
    z: FloatArray, pixel_m: float, center: tuple[float, float], r_max_m: float, step_m: float
) -> tuple[FloatArray, FloatArray]:
    """Azimuthal mean of ``z`` in rings of width ``step_m`` about ``center`` (row, col)."""
    y, x = np.mgrid[: z.shape[0], : z.shape[1]].astype(float)
    r = np.hypot(x - center[1], y - center[0]) * pixel_m
    edges = np.arange(0.0, r_max_m + step_m, step_m)
    idx = np.digitize(r.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < edges.size - 1)
    sums = np.bincount(idx[ok], weights=z.ravel()[ok], minlength=edges.size - 1)
    counts = np.bincount(idx[ok], minlength=edges.size - 1)
    with np.errstate(invalid="ignore"):
        prof = sums / counts
    return 0.5 * (edges[1:] + edges[:-1]), prof


def measure_depth_ratio(
    z: FloatArray,
    pixel_m: float,
    diameter_m: float,
    center: tuple[float, float] | None = None,
) -> float:
    """Rim-to-floor depth / D from the azimuthal-mean profile.

    Rim: highest ring between 0.7 R and 1.6 R. Floor: lowest ring inside 0.5 R.
    """
    if center is None:
        center = ((z.shape[0] - 1) / 2, (z.shape[1] - 1) / 2)
    radius = diameter_m / 2
    step = max(pixel_m, radius / 30)
    r, prof = radial_profile(z, pixel_m, center, 1.6 * radius, step)
    rim = np.nanmax(prof[(r >= 0.7 * radius) & (r <= 1.6 * radius)])
    floor = np.nanmin(prof[r <= 0.5 * radius])
    return float((rim - floor) / diameter_m)


def depth_ratio_after_diffusion(
    diameter_m: float, kappa_t_m2: float, pixel_m: float = 0.0
) -> float:
    """d/D of a fresh crater after diffusion ``kappa_t_m2``, on a grid of 64 pixels per D."""
    pixel = pixel_m or diameter_m / 64
    size = int(2 ** np.ceil(np.log2(6 * diameter_m / pixel)))
    z = diffuse(crater_dem(size, pixel, diameter_m), pixel, kappa_t_m2)
    return measure_depth_ratio(z, pixel, diameter_m)


@lru_cache(maxsize=64)
def degraded_profile(kappa_t_over_d2: float, samples: int = 400) -> tuple[FloatArray, FloatArray]:
    """Azimuthal-mean profile of a diffused fresh crater: r / R in [0, 3] and height / D.

    Heights are relative to the far field; the rim-to-floor depth of the profile is its d/D.
    """
    d, pixel = 100.0, 100.0 / 96
    size = 1024
    z = diffuse(crater_dem(size, pixel, d), pixel, kappa_t_over_d2 * d * d)
    c = (size - 1) / 2
    r, prof = radial_profile(z, pixel, (c, c), 3.05 * d / 2, pixel)
    r_norm = np.concatenate([[0.0], r / (d / 2)])
    prof = np.concatenate([[prof[0]], prof]) / d
    grid = np.linspace(0.0, 3.0, samples)
    out = np.interp(grid, r_norm, prof)
    out.flags.writeable = False
    grid.flags.writeable = False
    return grid, out
