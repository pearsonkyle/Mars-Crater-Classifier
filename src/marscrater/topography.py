"""Is a circle on a DTM an impact crater? Morphometry from stereo topography.

An impact crater, fresh or diffused, is a closed bowl inside a rim that stands above the ground
around it all the way round (Pike 1977; Melosh 1989). Brain coral cells, troughs, mantle hollows
and mounds can be bowls, but none has a raised circular rim. Along ``n_azimuths`` radial lines the
ground is sampled from the centre to 2.4 R after removing the plane fitted to the annulus
1.6 R to 2.4 R (regional slope). On each line the rim is the highest point between 0.7 R and 1.4 R;
it counts as a rim when it stands above both the line's floor (inside 0.5 R) and its own
outer ground (1.6 R to 2.4 R) by more than ``min_rise`` times D.

These numbers are the labels a HiRISE classifier learns from (``scripts/hirise_labels.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from marscrater.render import _sample

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Morphometry:
    depth_ratio: float  # median rim crest to floor depth / D
    rim_height: float  # median rim crest above the outer ground / D
    rim_fraction: float  # fraction of azimuths with a raised rim
    rim_radius_scatter: float  # std / mean of the crest radius (0 for a circle)
    bowl_fraction: float  # fraction of azimuths whose floor lies below their outer ground
    wall_radius: float  # median radius / R where a line falls to half its depth
    wall_scatter: float  # std / mean of that radius over azimuths (0 for a circle)
    valid: bool  # False when the lines leave the DTM or meet missing data

    def is_crater(self, min_fraction: float = 0.75, min_depth: float = 0.03) -> bool:
        """Crater by topography: a raised rim round a bowl, or a circular closed bowl of the
        crater's size (a diffused crater whose rim has gone)."""
        if not self.valid or self.depth_ratio < min_depth:
            return False
        rimmed = self.rim_fraction >= min_fraction
        bowl = (
            self.bowl_fraction >= 0.9
            and self.wall_scatter < 0.15
            and 0.4 <= self.wall_radius <= 1.1
        )
        return rimmed or bowl

    def is_not_crater(self) -> bool:
        """Clearly not a crater: no rim on most azimuths and no circular bowl, or no bowl at all."""
        if not self.valid:
            return False
        if self.depth_ratio < 0.01 or self.bowl_fraction < 0.5:
            return True
        return self.rim_fraction <= 0.4 and (
            self.wall_scatter > 0.3 or not 0.3 <= self.wall_radius <= 1.3
        )


def morphometry(
    z: FloatArray,
    pixel_m: float,
    row: float,
    col: float,
    diameter_m: float,
    n_azimuths: int = 16,
    min_rise: float = 0.005,
) -> Morphometry:
    """Rim and bowl of the circle (row, col, diameter_m) on elevation grid ``z`` (m)."""
    if pixel_m <= 0 or diameter_m <= 0 or n_azimuths < 4:
        raise ValueError("need pixel_m > 0, diameter_m > 0 and n_azimuths >= 4")
    radius = diameter_m / 2 / pixel_m
    n_r = max(24, int(np.ceil(2.4 * radius)))
    r_norm = np.linspace(0.0, 2.4, n_r + 1)
    ang = np.arange(n_azimuths) * 2 * np.pi / n_azimuths
    rr = row + np.outer(np.sin(ang), r_norm * radius)
    cc = col + np.outer(np.cos(ang), r_norm * radius)
    ny, nx = z.shape
    bad = Morphometry(np.nan, np.nan, 0.0, np.nan, 0.0, np.nan, np.nan, False)
    if rr.min() < 0 or cc.min() < 0 or rr.max() > ny - 1 or cc.max() > nx - 1:
        return bad
    prof = _sample(np.asarray(z, dtype=float), rr, cc)
    if not np.isfinite(prof).all():
        return bad
    # Remove the plane fitted to the outer annulus (regional slope).
    outer = r_norm >= 1.6
    a = np.column_stack(
        [np.ones(outer.sum() * n_azimuths), rr[:, outer].ravel(), cc[:, outer].ravel()]
    )
    coef, *_ = np.linalg.lstsq(a, prof[:, outer].ravel(), rcond=None)
    prof = prof - (coef[0] + coef[1] * rr + coef[2] * cc)
    band = (r_norm >= 0.7) & (r_norm <= 1.4)
    k = np.argmax(np.where(band[None, :], prof, -np.inf), axis=1)
    crest = prof[np.arange(n_azimuths), k]
    floor = np.min(prof[:, r_norm <= 0.5], axis=1)
    ground = np.median(prof[:, outer], axis=1)
    rise = min_rise * diameter_m
    has_rim = (crest - floor > rise) & (crest - ground > rise)
    crest_r = r_norm[k]
    bowl_floor = float(np.min(prof[:, r_norm <= 0.5].mean(axis=0)))
    # Wall: first radius, going out from the floor, where each line regains half its depth.
    f_r = r_norm[np.argmin(np.where(r_norm[None, :] <= 0.5, prof, np.inf), axis=1)]
    half = (floor + ground) / 2
    wall = np.full(n_azimuths, np.nan)
    for i in range(n_azimuths):
        out = (r_norm > f_r[i]) & (prof[i] >= half[i])
        if out.any():
            wall[i] = r_norm[np.argmax(out)]
    w = wall[np.isfinite(wall)]
    return Morphometry(
        depth_ratio=float((np.median(crest) - bowl_floor) / diameter_m),
        rim_height=float(np.median(crest - ground) / diameter_m),
        rim_fraction=float(has_rim.mean()),
        rim_radius_scatter=float(np.std(crest_r) / np.mean(crest_r)),
        bowl_fraction=float(np.mean(ground - floor > rise)),
        wall_radius=float(np.median(w)) if w.size else np.nan,
        wall_scatter=float(np.std(w) / np.mean(w)) if w.size == n_azimuths else np.inf,
        valid=True,
    )


def _lines(
    z: FloatArray, pixel_m: float, row: float, col: float, radius_px: float, n_az: int, r_max: float
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray] | None:
    """Radial lines to ``r_max`` R with the plane of the 1.6-2.4 R annulus removed:
    (r / R, rows, cols, heights); None off the grid or through missing data."""
    n_r = max(24, int(np.ceil(r_max * radius_px)))
    r_norm = np.linspace(0.0, r_max, n_r + 1)
    ang = np.arange(n_az) * 2 * np.pi / n_az
    rr = row + np.outer(np.sin(ang), r_norm * radius_px)
    cc = col + np.outer(np.cos(ang), r_norm * radius_px)
    ny, nx = z.shape
    if rr.min() < 0 or cc.min() < 0 or rr.max() > ny - 1 or cc.max() > nx - 1:
        return None
    prof = _sample(np.asarray(z, dtype=float), rr, cc)
    if not np.isfinite(prof).all():
        return None
    outer = (r_norm >= 1.6) & (r_norm <= 2.4)
    a = np.column_stack([np.ones(outer.sum() * n_az), rr[:, outer].ravel(), cc[:, outer].ravel()])
    coef, *_ = np.linalg.lstsq(a, prof[:, outer].ravel(), rcond=None)
    return r_norm, rr, cc, prof - (coef[0] + coef[1] * rr + coef[2] * cc)


PROFILE_RADII = np.linspace(0.1, 2.3, 12)  # r / R of the mean-profile features
SPREAD_BANDS = ((0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.4))


def profile_feature_names() -> list[str]:
    return [f"dtm_h_r{r:.1f}" for r in PROFILE_RADII] + [
        f"dtm_spread_{a:.1f}_{b:.1f}" for a, b in SPREAD_BANDS
    ]


def profile_features(
    z: FloatArray, pixel_m: float, row: float, col: float, diameter_m: float, n_azimuths: int = 16
) -> FloatArray:
    """Scale-free description of a candidate's topography, for a classifier: the azimuthal-mean
    height / D at PROFILE_RADII (outer ground at zero) and the spread across azimuths / D in
    SPREAD_BANDS. NaN where the lines leave the DTM or meet missing data."""
    if pixel_m <= 0 or diameter_m <= 0:
        raise ValueError("need pixel_m > 0 and diameter_m > 0")
    out = np.full(PROFILE_RADII.size + len(SPREAD_BANDS), np.nan)
    got = _lines(z, pixel_m, row, col, diameter_m / 2 / pixel_m, n_azimuths, 2.4)
    if got is None:
        return out
    r_norm, _, _, prof = got
    prof = prof / diameter_m
    mean = prof.mean(axis=0)
    mean = mean - np.median(mean[r_norm >= 1.6])
    out[: PROFILE_RADII.size] = np.interp(PROFILE_RADII, r_norm, mean)
    resid = prof - prof.mean(axis=0)
    for k, (a, b) in enumerate(SPREAD_BANDS):
        band = (r_norm >= a) & (r_norm <= b)
        out[PROFILE_RADII.size + k] = float(np.std(resid[:, band]))
    return out


@dataclass(frozen=True)
class CraterMeasure:
    row: float  # centre of the fitted rim circle
    col: float
    diameter_m: float  # rim crest diameter
    depth_m: float  # median rim crest to lowest point of the mean profile inside 0.5 R
    rim_height_m: float  # median rim crest above the outer ground
    valid: bool


def measure_crater(
    z: FloatArray,
    pixel_m: float,
    row: float,
    col: float,
    diameter_m: float,
    n_azimuths: int = 32,
    iterations: int = 4,
) -> CraterMeasure:
    """Rim diameter, depth and rim height (m) of the crater near (row, col, diameter_m).

    Each pass finds the rim crest on every radial line between 0.5 and 1.6 of the current radius
    and fits a circle to the crest points (least squares); the circle starts the next pass.
    """
    if pixel_m <= 0 or diameter_m <= 0:
        raise ValueError("need pixel_m > 0 and diameter_m > 0")
    bad = CraterMeasure(row, col, np.nan, np.nan, np.nan, False)
    radius = diameter_m / 2 / pixel_m
    for _ in range(iterations):
        got = _lines(z, pixel_m, row, col, radius, n_azimuths, 2.4)
        if got is None:
            return bad
        r_norm, rr, cc, prof = got
        band = (r_norm >= 0.5) & (r_norm <= 1.6)
        k = np.argmax(np.where(band[None, :], prof, -np.inf), axis=1)
        i = np.arange(n_azimuths)
        y, x = rr[i, k], cc[i, k]
        # Kasa circle fit: x^2 + y^2 = 2 a x + 2 b y + c.
        a = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
        (cx, cy, c0), *_ = np.linalg.lstsq(a, x**2 + y**2, rcond=None)
        new_r = float(np.sqrt(max(c0 + cx**2 + cy**2, 0.0)))
        if not np.isfinite(new_r) or new_r <= 1.0:
            return bad
        row, col, radius = float(cy), float(cx), new_r
    got = _lines(z, pixel_m, row, col, radius, n_azimuths, 2.4)
    if got is None:
        return bad
    r_norm, _, _, prof = got
    band = (r_norm >= 0.7) & (r_norm <= 1.3)
    crest = np.max(np.where(band[None, :], prof, -np.inf), axis=1)
    mean = prof.mean(axis=0)
    floor = float(np.min(mean[r_norm <= 0.5]))
    ground = float(np.median(prof[:, r_norm >= 1.6]))
    rim = float(np.median(crest))
    return CraterMeasure(row, col, 2 * radius * pixel_m, rim - floor, rim - ground, True)
