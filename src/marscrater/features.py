"""Features of a crater candidate for the second-stage classifier.

The first stage (``detect``) proposes circles; this module describes each one by numbers that a
trained classifier turns into a crater probability, as the rock detector does for shadows:

- the correlation with each template of the bank at the candidate's own size, and its SNR;
- the brightness pattern in rings and sectors around the centre, rotated so that sector 0 points
  to the sun and normalised by the ground around the crater, so the pattern does not depend on
  the image's gain or the sun's azimuth;
- the size in pixels (how well the image resolves the candidate).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from marscrater.detect import (
    TEMPLATE_DEGRADATION,
    Detection,
    _ncc_window,
    crater_template,
    resample,
    scale_factor,
)
from marscrater.render import Sun, _sample

FloatArray = NDArray[np.float64]

RINGS = (0.0, 0.5, 0.85, 1.15, 1.5)  # ring edges in crater radii
SECTORS = 8
BACKGROUND = (1.6, 2.4)  # ring giving the reference brightness and contrast


def feature_names() -> list[str]:
    names = [f"ncc_k{k:g}" for k in TEMPLATE_DEGRADATION] + ["snr", "log2_radius_px"]
    names += [f"ring{i}_sector{j}" for i in range(len(RINGS) - 1) for j in range(SECTORS)]
    names += ["inner_contrast", "rim_contrast", "sun_axis_asymmetry", "cross_axis_asymmetry"]
    return names


def candidate_features(image: FloatArray, pixel_m: float, sun: Sun, det: Detection) -> FloatArray:
    """Feature vector of ``det`` (length ``len(feature_names())``); NaN where off the image."""
    radius_px = det.diameter_m / 2 / pixel_m
    out: list[float] = []

    # Template correlations at the detection's scale (the detection pass's resolution).
    factor = scale_factor(radius_px, 5.0)
    px = pixel_m * factor
    pad = int(np.ceil((2.0 * radius_px / factor + 3) * factor))
    step = int(factor) if factor >= 1 else 1
    r_lo = max(int(det.row) - pad, 0) // step * step
    c_lo = max(int(det.col) - pad, 0) // step * step
    crop = image[r_lo : int(det.row) + pad + 1, c_lo : int(det.col) + pad + 1]
    patch = resample(crop, factor)
    pr = int(round((det.row - r_lo + 0.5) / factor - 0.5))
    pc = int(round((det.col - c_lo + 0.5) / factor - 0.5))
    for k in TEMPLATE_DEGRADATION:
        t = crater_template(det.diameter_m / 2 / px, sun, k)
        out.append(float(_ncc_window(patch, t, pr, pc, 1).max()))
    out += [float(det.snr), float(np.log2(radius_px))]

    # Sun-aligned polar pattern.
    sun_angle = np.arctan2(sun.toward_sun[0], sun.toward_sun[1])  # in (row, col) plane
    n_ang = 4 * SECTORS
    ang = sun_angle + (np.arange(n_ang) + 0.5) * 2 * np.pi / n_ang - np.pi / SECTORS
    img = np.asarray(image, dtype=float)

    def ring_samples(r0: float, r1: float) -> FloatArray:
        rad = np.linspace(r0, r1, 4) * radius_px
        rr = det.row + np.outer(rad, np.sin(ang))
        cc = det.col + np.outer(rad, np.cos(ang))
        if (
            rr.min() < 0
            or cc.min() < 0
            or rr.max() > img.shape[0] - 1
            or cc.max() > img.shape[1] - 1
        ):
            return np.full(rr.shape, np.nan)
        return _sample(img, rr, cc)

    bg = ring_samples(*BACKGROUND)
    level, spread = np.nanmedian(bg), np.nanstd(bg)
    spread = spread if spread > 0 else 1.0
    sectors = []
    for i in range(len(RINGS) - 1):
        s = (ring_samples(RINGS[i], RINGS[i + 1]) - level) / spread
        sectors.append(s.reshape(4, SECTORS, 4).mean(axis=(0, 2)))
    sec = np.array(sectors)
    out += list(sec.ravel())
    inner = sec[:2]
    out.append(float(np.nanmax(inner) - np.nanmin(inner)))
    out.append(float(np.nanmax(sec[2]) - np.nanmin(sec[2])))
    half = SECTORS // 2
    out.append(float(np.nanmean(inner[:, :half]) - np.nanmean(inner[:, half:])))
    q = SECTORS // 4
    cross = np.roll(inner, q, axis=1)
    out.append(float(np.nanmean(cross[:, :half]) - np.nanmean(cross[:, half:])))
    return np.array(out, dtype=float)
