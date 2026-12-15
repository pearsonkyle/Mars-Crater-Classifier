"""Synthetic crater scenes with known craters, for testing detection and degradation grading.

The terrain is band-limited noise at brain-coral wavelengths (closed cells 10-20 m wide, ~1-2 m
relief) plus craters, each fresh at formation and then diffused by its own kappa * t.
Craters are added as relief anomalies, so overlapping craters superpose linearly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from marscrater.morphology import crater_dem, diffuse, measure_depth_ratio
from marscrater.render import Sun, hillshade

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TrueCrater:
    row: float
    col: float
    diameter_m: float
    kappa_t_m2: float
    depth_ratio: float


@dataclass(frozen=True)
class Scene:
    image: FloatArray
    dem: FloatArray
    pixel_m: float
    sun: Sun
    craters: list[TrueCrater]


def band_noise(
    shape: tuple[int, int],
    pixel_m: float,
    wavelength_m: tuple[float, float],
    rms: float,
    rng: np.random.Generator,
) -> FloatArray:
    """Gaussian random field with power between two wavelengths, scaled to ``rms``."""
    white = rng.standard_normal(shape)
    ky = np.fft.fftfreq(shape[0], d=pixel_m)
    kx = np.fft.rfftfreq(shape[1], d=pixel_m)
    k = np.hypot(ky[:, None], kx[None, :])
    lo, hi = 1 / wavelength_m[1], 1 / wavelength_m[0]
    band = np.exp(-0.5 * (np.log(np.maximum(k, 1e-12) / np.sqrt(lo * hi)) / np.log(hi / lo)) ** 2)
    band[0, 0] = 0
    field = np.fft.irfft2(np.fft.rfft2(white) * band, s=shape)
    return field * rms / field.std()


def brain_coral_relief(
    shape: tuple[int, int], pixel_m: float, rng: np.random.Generator, relief_m: float = 0.5
) -> FloatArray:
    """Labyrinthine ridges: the absolute value of band noise gives sinuous closed cells.

    The crests are rounded by 2 m^2 of diffusion; with ``relief_m`` = 0.5 the ridges stand about
    2 m above the troughs (95 % range) with slopes of 0.1 rms, as brain coral terrain (ridges
    ~2 m high and 10-20 m wide; Noe Dobrea et al. 2007, Levy et al. 2009).
    """
    f = band_noise(shape, pixel_m, (12.0, 30.0), 1.0, rng)
    ridges = diffuse(1.0 - np.abs(f), pixel_m, 2.0)
    return relief_m * (ridges - ridges.mean()) / ridges.std()


def make_scene(
    shape: tuple[int, int] = (1024, 1024),
    pixel_m: float = 1.0,
    sun: Sun | None = None,
    diameters_m: FloatArray | None = None,
    kappa_t_over_d2: FloatArray | None = None,
    terrain_relief_m: float = 0.5,
    haze: float = 0.15,
    albedo_rms: float = 0.03,
    noise_rms: float = 0.01,
    seed: int = 0,
    allow_overlap: bool = False,
    edge_margin: float = 1.2,
) -> Scene:
    """Scene with the given craters (random positions) on brain-coral-like terrain."""
    rng = np.random.default_rng(seed)
    sun = sun or Sun(incidence_deg=55.0, azimuth_deg=270.0)
    if diameters_m is None:
        diameters_m = 30.0 * (1 - rng.random(25)) ** (-1 / 2.0)
        diameters_m = diameters_m[diameters_m < min(shape) * pixel_m / 4]
    diameters_m = np.asarray(diameters_m, dtype=float)
    if kappa_t_over_d2 is None:
        kappa_t_over_d2 = rng.choice([0.0, 0.002, 0.006, 0.015], size=diameters_m.size)
    kappa_t_over_d2 = np.broadcast_to(np.asarray(kappa_t_over_d2, dtype=float), diameters_m.shape)
    dem = (
        brain_coral_relief(shape, pixel_m, rng, terrain_relief_m)
        if terrain_relief_m
        else (np.zeros(shape))
    )
    craters: list[TrueCrater] = []
    for d, ktd in zip(diameters_m, kappa_t_over_d2, strict=True):
        radius_px = d / 2 / pixel_m
        margin = edge_margin * radius_px
        for _ in range(200):  # keep craters apart unless overlaps are asked for
            row = rng.uniform(margin, shape[0] - margin)
            col = rng.uniform(margin, shape[1] - margin)
            if allow_overlap or all(
                np.hypot(row - c.row, col - c.col) * pixel_m > 0.65 * (d + c.diameter_m)
                for c in craters
            ):
                break
        size = int(2 ** np.ceil(np.log2(8 * radius_px + 8)))
        r0, c0 = int(round(row)) - size // 2, int(round(col)) - size // 2
        local = crater_dem(size, pixel_m, d, center=(row - r0, col - c0))
        local = diffuse(local, pixel_m, ktd * d * d)
        dd = measure_depth_ratio(local, pixel_m, d, center=(row - r0, col - c0))
        rs, cs = (
            slice(max(r0, 0), min(r0 + size, shape[0])),
            slice(max(c0, 0), min(c0 + size, shape[1])),
        )
        # A fresh crater excavates the terrain texture; texture returns as the crater degrades
        # (heavily degraded craters are infilled by brain coral, Morgan et al. 2025, Fig. 3).
        yy, xx = np.mgrid[rs, cs]
        r_norm = np.hypot(yy - row, xx - col) / radius_px
        wipe = np.exp(-ktd / 0.004) * np.clip((1.1 - r_norm) / 0.2, 0, 1)
        dem[rs, cs] *= 1 - wipe
        dem[rs, cs] += local[rs.start - r0 : rs.stop - r0, cs.start - c0 : cs.stop - c0]
        craters.append(TrueCrater(row, col, float(d), float(ktd * d * d), dd))
    shade = hillshade(dem, pixel_m, sun, haze=haze)
    albedo = 1.0 + band_noise(shape, pixel_m, (2.0, 50.0), albedo_rms, rng)
    image = shade * albedo + rng.normal(0, noise_rms, shape)
    return Scene(image=image, dem=dem, pixel_m=pixel_m, sun=sun, craters=craters)
