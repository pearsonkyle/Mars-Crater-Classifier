"""Crater degradation from a single image: depth-to-diameter by photoclinometry, and grades.

Each line through the crater parallel to the sun's azimuth is inverted for slope with a
Lambertian law (relative to the flat ground around the crater, after removing atmospheric haze)
and integrated; the line is detrended so the ground on both sides is level. Pixels in shadow get
the slope of the grazing ray, so a shadowed wall gives a lower bound on depth.

Grades follow Morgan et al. (2025): fresh craters keep a bowl near the 1:5 depth-to-diameter,
heavily degraded ones have lost more than half of it, moderately degraded ones lie between.
The fresh/moderate boundary (75 % of the fresh depth) is this code's choice and should be
calibrated against hand-graded craters.
"""

from __future__ import annotations

from enum import Enum

import numpy as np
from numpy.typing import NDArray

from marscrater.morphology import FRESH_DEPTH_RATIO, degraded_profile
from marscrater.render import Sun, _sample

FloatArray = NDArray[np.float64]

SHADOW_LEVEL = 0.05  # relative direct light below which a pixel counts as shadow
PROFILE_STAGES = (0.0, 0.002, 0.004, 0.007, 0.01, 0.015, 0.02, 0.03, 0.045, 0.065)


class Grade(str, Enum):
    FRESH = "fresh"
    MODERATE = "moderate"
    HEAVY = "heavy"


def grade(
    depth_ratio: float,
    fresh_fraction: float = 0.75,
    heavy_fraction: float = 0.5,
    fresh_depth_ratio: float = FRESH_DEPTH_RATIO,
) -> Grade:
    """Degradation grade from d/D as a fraction of the fresh crater's d/D."""
    if not np.isfinite(depth_ratio) or depth_ratio < 0:
        raise ValueError("depth_ratio must be finite and >= 0")
    f = depth_ratio / fresh_depth_ratio
    if f >= fresh_fraction:
        return Grade.FRESH
    if f >= heavy_fraction:
        return Grade.MODERATE
    return Grade.HEAVY


def _slope_from_light(c: FloatArray, incidence_deg: float) -> FloatArray:
    """Slope s = dz/dx (x toward the sun) giving relative direct light ``c`` = cos(i_loc)/cos(i).

    Lambertian in the plane of the sun: cos(i_loc) = (cos i - s sin i) / sqrt(1 + s^2).
    """
    i = np.radians(incidence_deg)
    ci, si = np.cos(i), np.sin(i)
    q = np.clip(c, 0.0, None) * ci  # cos(i_loc)
    a = si**2 - q**2
    b = -2 * si * ci
    cc = ci**2 - q**2
    disc = np.sqrt(np.maximum(b * b - 4 * a * cc, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        r1 = (-b - disc) / (2 * a)
        r2 = (-b + disc) / (2 * a)
    lin = (ci - q) / si
    pick = np.where(np.abs(r1 - lin) <= np.abs(r2 - lin), r1, r2)
    return np.where(np.isfinite(pick), pick, lin)


def depth_ratio_from_image(
    image: FloatArray,
    pixel_m: float,
    sun: Sun,
    row: float,
    col: float,
    diameter_m: float,
    haze: float = 0.15,
    lines: int = 9,
) -> float:
    """Rim-to-floor depth / D of the crater at (row, col) by 1-D photoclinometry.

    ``haze`` is the fraction of flat-ground brightness that is diffuse sky light (the brightness
    of a shadow relative to lit flat ground). Lines span the central 0.5 R across the sun line.
    """
    if diameter_m <= 0 or pixel_m <= 0:
        raise ValueError("diameter_m and pixel_m must be positive")
    if not 0 <= haze < 1:
        raise ValueError("haze must be in [0, 1)")
    radius_px = diameter_m / 2 / pixel_m
    dr, dc = sun.toward_sun  # unit step toward the sun (rows, cols)
    pr, pc = dc, -dr  # across the sun line
    step = max(radius_px / 40, 0.5)
    x = np.arange(-2.0 * radius_px, 2.0 * radius_px + step / 2, step)  # toward the sun
    offsets = np.linspace(-0.25, 0.25, lines) * radius_px
    rr = row + x[None, :] * dr + offsets[:, None] * pr
    cc = col + x[None, :] * dc + offsets[:, None] * pc
    inside = (rr >= 0) & (rr <= image.shape[0] - 1) & (cc >= 0) & (cc <= image.shape[1] - 1)
    if not inside.all():
        return float("nan")
    profile = _sample(np.asarray(image, dtype=float), rr, cc)

    # Flat-ground brightness from an annulus 1.6-2.4 R around the crater.
    ang = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    rad = np.linspace(1.6, 2.4, 5) * radius_px
    ar = row + np.outer(rad, np.cos(ang)).ravel()
    ac = col + np.outer(rad, np.sin(ang)).ravel()
    ok = (ar >= 0) & (ar <= image.shape[0] - 1) & (ac >= 0) & (ac <= image.shape[1] - 1)
    flat = float(np.median(_sample(np.asarray(image, dtype=float), ar[ok], ac[ok])))
    if flat <= 0:
        return float("nan")

    direct = (profile / flat - haze) / (1 - haze)
    slope = _slope_from_light(direct, sun.incidence_deg)
    shadow = direct < SHADOW_LEVEL
    slope[shadow] = 1 / np.tan(np.radians(sun.incidence_deg))
    z = np.cumsum(slope, axis=1) * step * pixel_m
    # Level the ground on both sides: fit a line through the outer quarter-R at each end.
    ends = np.abs(x) >= 1.6 * radius_px
    # Fit the integrated relief with crater profiles at a range of degradation stages (each
    # detrended like the data) rather than taking its extremes: extremes of a random walk through
    # textured terrain are biased deep. d/D comes from the best-fitting profile and its amplitude.
    rho = np.hypot(x[None, :], offsets[:, None]) / radius_px
    best = (np.inf, float("nan"))
    for ktd in PROFILE_STAGES:
        grid, prof = degraded_profile(ktd)
        model = np.interp(rho, grid, prof) * diameter_m
        zz, mm = _detrend(z, x, ends), _detrend(model, x, ends)
        amp = float(np.sum(zz * mm) / np.sum(mm * mm))
        if amp <= 0:
            continue
        resid = float(np.sum((zz - amp * mm) ** 2))
        if resid < best[0]:
            dd = float(np.max(prof[grid <= 1.6]) - np.min(prof[grid <= 0.6]))
            best = (resid, amp * dd)
    return best[1]


def _detrend(z: FloatArray, x: FloatArray, ends: NDArray[np.bool_]) -> FloatArray:
    """Remove from each row the line fitted through its ``ends`` samples."""
    out = np.empty_like(z)
    for k in range(z.shape[0]):
        coef = np.polyfit(x[ends], z[k, ends], 1)
        out[k] = z[k] - np.polyval(coef, x)
    return out


def estimate_haze(
    image: FloatArray,
    pixel_m: float,
    craters: list[tuple[float, float, float]],
    floor_quantile: float = 0.02,
) -> float:
    """Haze fraction from the darkest pixels inside craters relative to the ground around them.

    Valid where craters cast shadows (fresh craters at high incidence); returns the median over
    craters, or NaN when none is usable.
    """
    vals = []
    img = np.asarray(image, dtype=float)
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]]
    for row, col, d in craters:
        rad = d / 2 / pixel_m
        r = np.hypot(yy - row, xx - col)
        inner = img[r <= 0.9 * rad]
        ring = img[(r >= 1.6 * rad) & (r <= 2.4 * rad)]
        if inner.size < 20 or ring.size < 20:
            continue
        flat = np.median(ring)
        if flat > 0:
            vals.append(np.quantile(inner, floor_quantile) / flat)
    return float(np.median(vals)) if vals else float("nan")
