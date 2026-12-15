"""Multi-scale crater detection by normalised cross-correlation with rendered crater templates.

A simple crater under oblique light is a dark crescent on its sunward inner wall and a bright one
on the far wall. Templates are rendered from the crater model of ``morphology`` under the image's
own sun, for several stages of diffusive degradation, so the detector needs no training data.
Scales are covered by an image pyramid: at each octave the templates span radii of 5 to 10 pixels
in quarter-octave steps, so a 0.25 m HiRISE image covers 20 m craters at its third octave and
1 km craters at its eighth.

The score of a detection is its correlation coefficient (-1 to 1): the detection confidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from marscrater.morphology import crater_dem, diffuse
from marscrater.render import Sun, hillshade

FloatArray = NDArray[np.float64]

TEMPLATE_RADII_PX = (5.0, 5.0 * 2**0.25, 5.0 * 2**0.5, 5.0 * 2**0.75)
TEMPLATE_DEGRADATION = (0.0, 0.004, 0.01, 0.02, 0.035)  # kappa * t / D^2 of the template bank
# Diffusion widens a crater's shading pattern, so a degraded template of diameter D matches a
# fresher crater about 1.25 D across almost as well: size and degradation are degenerate in the
# correlation. Diameters are therefore measured with the fresher templates only, which size a
# crater by its visible rim as a mapper would.
SIZING_DEGRADATION = (0.0, 0.004, 0.01)
SUPPORT = 1.6  # template half-width in crater radii


@dataclass(frozen=True)
class Detection:
    row: float  # full-resolution pixel coordinates
    col: float
    diameter_m: float
    score: float  # normalised cross-correlation, the detection confidence
    template_degradation: float  # kappa*t/D^2 of the best template
    snr: float = float("nan")  # template amplitude over pixel noise at the detection scale


def quantize_radius(radius_px: float) -> float:
    """Round a radius to a 1/32-octave grid so templates can be cached."""
    return float(2.0 ** (np.round(np.log2(radius_px) * 32) / 32))


def crater_template(radius_px: float, sun: Sun, kappa_t_over_d2: float = 0.0) -> FloatArray:
    """Zero-mean, unit-norm shading template of a crater of ``radius_px`` (square support).

    Radii are rounded to a 1/32-octave grid (2 % steps) and the templates cached.
    """
    t = _template(quantize_radius(radius_px), sun, float(kappa_t_over_d2))
    t.flags.writeable = False
    return t


@lru_cache(maxsize=1024)
def _template(radius_px: float, sun: Sun, kappa_t_over_d2: float) -> FloatArray:
    half = int(np.ceil(SUPPORT * radius_px))
    oversample = 4
    size = (2 * half + 1) * oversample
    pixel = 1.0 / oversample
    d = 2 * radius_px
    big = 2 ** int(np.ceil(np.log2(size * 1.3)))
    z = crater_dem(big, pixel, d)
    z = diffuse(z, pixel, kappa_t_over_d2 * d * d)
    shade = hillshade(z, pixel, sun)
    c = (big - 1) / 2
    lo = int(round(c - size / 2 + 0.5))
    shade = shade[lo : lo + size, lo : lo + size]
    t = shade.reshape(2 * half + 1, oversample, 2 * half + 1, oversample).mean(axis=(1, 3))
    t -= t.mean()
    return t / np.sqrt((t**2).sum())


def upsample(image: FloatArray, n: int) -> FloatArray:
    """Bilinear upsampling by an integer factor; output pixel j sits at (j + 0.5) / n - 0.5."""
    img = np.asarray(image, dtype=float)
    if n == 1:
        return img

    def axis_weights(size: int) -> tuple[NDArray[np.int64], NDArray[np.int64], FloatArray]:
        pos = np.clip((np.arange(size * n) + 0.5) / n - 0.5, 0, size - 1)
        lo = (
            np.minimum(np.floor(pos).astype(int), size - 2) if size > 1 else np.zeros_like(pos, int)
        )
        return lo, np.minimum(lo + 1, size - 1), pos - lo

    r0, r1, fr = axis_weights(img.shape[0])
    c0, c1, fc = axis_weights(img.shape[1])
    rows = img[r0] * (1 - fr)[:, None] + img[r1] * fr[:, None]
    return rows[:, c0] * (1 - fc) + rows[:, c1] * fc


def resample(image: FloatArray, factor: float) -> FloatArray:
    """Block-mean by ``factor`` >= 1, or bilinear upsampling by 1 / ``factor`` when below 1."""
    if factor >= 1:
        return downsample(image, int(round(factor)))
    return upsample(image, int(round(1 / factor)))


def scale_factor(radius_px: float, target_px: float) -> float:
    """Power of two (possibly below 1) that brings ``radius_px`` into [target, 2 target)."""
    return float(2.0 ** np.floor(np.log2(radius_px / target_px)))


def downsample(image: FloatArray, factor: int) -> FloatArray:
    """Block mean by an integer factor (trailing rows and columns dropped)."""
    if factor == 1:
        return np.asarray(image, dtype=float)
    ny, nx = (image.shape[0] // factor) * factor, (image.shape[1] // factor) * factor
    return image[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor).mean(axis=(1, 3))


def _box_sum(a: FloatArray, half: int) -> FloatArray:
    """Sum over (2 half + 1)^2 windows, 'same' size, windows clipped at the edges."""
    p = np.pad(a, ((half + 1, half), (half + 1, half)))
    c = p.cumsum(0).cumsum(1)
    w = 2 * half + 1
    return c[w:, w:] - c[:-w, w:] - c[w:, :-w] + c[:-w, :-w]


def noise_sigma(image: FloatArray) -> float:
    """Robust pixel noise from horizontal differences (MAD); terrain texture adds to it."""
    diff = np.diff(np.asarray(image, dtype=float), axis=1).ravel()
    return float(1.4826 * np.median(np.abs(diff - np.median(diff))) / np.sqrt(2.0))


def ncc_map(image: FloatArray, template: FloatArray) -> FloatArray:
    """Normalised cross-correlation of a zero-mean, unit-norm odd-sized template, 'same' size.

    Positions whose window crosses the image edge are set to 0.
    """
    return correlate(image, template)[0]


def correlate(image: FloatArray, template: FloatArray) -> tuple[FloatArray, FloatArray]:
    """NCC and template amplitude (the projection of the image on the unit-norm template).

    For white noise of standard deviation sigma the amplitude has standard deviation sigma, so
    amplitude / sigma is the detection's signal-to-noise ratio.
    """
    th = template.shape[0] // 2
    ny, nx = image.shape
    fy, fx = ny + template.shape[0], nx + template.shape[1]
    num = np.fft.irfft2(
        np.fft.rfft2(image, s=(fy, fx)) * np.conj(np.fft.rfft2(template, s=(fy, fx))), s=(fy, fx)
    )[:ny, :nx]
    num = np.roll(num, (th, th), axis=(0, 1))
    n = template.size
    s1 = _box_sum(image, th)
    s2 = _box_sum(image * image, th)
    var = np.maximum(s2 - s1 * s1 / n, 1e-12)
    out = num / np.sqrt(var)
    for a in (out, num):
        a[:th] = a[-th:] = 0
        a[:, :th] = a[:, -th:] = 0
    return out, num


def _local_maxima(score: FloatArray, threshold: float, half: int) -> tuple[FloatArray, FloatArray]:
    """Positions that are the maximum of their (2 half + 1)^2 neighbourhood and above threshold."""
    padded = np.pad(score, half, constant_values=-np.inf)
    ny, nx = score.shape
    m = np.full(score.shape, -np.inf)
    for dy in range(2 * half + 1):
        for dx in range(2 * half + 1):
            m = np.maximum(m, padded[dy : dy + ny, dx : dx + nx])
    rows, cols = np.nonzero((score >= m) & (score > threshold))
    return rows, cols


def non_max_suppression(
    dets: list[Detection], overlap: float = 0.5, max_ratio: float = 2.0
) -> list[Detection]:
    """Keep the best-scoring detection among those of similar size with nearby centres.

    Two detections clash when their centres are closer than ``overlap`` times the larger radius
    and their diameters differ by less than a factor ``max_ratio`` (a small crater inside a
    large one is kept).
    """
    if not dets:
        return []
    order = sorted(dets, key=lambda x: -x.score)
    rows = np.array([d.row for d in order])
    cols = np.array([d.col for d in order])
    diam = np.array([d.diameter_m for d in order])
    keep = np.zeros(len(order), dtype=bool)
    suppressed = np.zeros(len(order), dtype=bool)
    for i in range(len(order)):
        if suppressed[i]:
            continue
        keep[i] = True
        big = np.maximum(diam, diam[i])
        clash = (big / np.minimum(diam, diam[i]) < max_ratio) & (
            np.hypot(rows - rows[i], cols - cols[i]) < overlap * big / 2
        )
        suppressed |= clash
    return [d for d, k in zip(order, keep, strict=True) if k]


def _ncc_window(patch: FloatArray, template: FloatArray, r: int, c: int, search: int) -> FloatArray:
    """NCC of ``template`` centred at rows r-search..r+search, cols c-search..c+search of ``patch``.

    Direct sums over the few positions needed; positions whose window leaves the patch get -1.
    """
    h = template.shape[0] // 2
    n = template.size
    out = np.full((2 * search + 1, 2 * search + 1), -1.0)
    r_lo, r_hi = max(r - search, h), min(r + search, patch.shape[0] - 1 - h)
    c_lo, c_hi = max(c - search, h), min(c + search, patch.shape[1] - 1 - h)
    if r_lo > r_hi or c_lo > c_hi:
        return out
    region = patch[r_lo - h : r_hi + h + 1, c_lo - h : c_hi + h + 1]
    win = np.lib.stride_tricks.sliding_window_view(region, template.shape)
    num = np.einsum("ijkl,kl->ij", win, template)
    s1 = win.sum(axis=(2, 3))
    s2 = np.einsum("ijkl,ijkl->ij", win, win)
    var = np.maximum(s2 - s1 * s1 / n, 1e-12)
    out[r_lo - r + search : r_hi - r + search + 1, c_lo - c + search : c_hi - c + search + 1] = (
        num / np.sqrt(var)
    )
    return out


def refine_detection(
    image: FloatArray,
    pixel_m: float,
    sun: Sun,
    det: Detection,
    radius_px: float = TEMPLATE_RADII_PX[0],
    steps: int = 13,
) -> Detection:
    """Refine centre and diameter of a detection on a finer grid.

    The image is block-averaged as in the detection pass (the crater spans ``radius_px`` to twice
    that), and the score is maximised over diameters within 3/8 of an octave of the detected one
    (1/16-octave steps) and over centres within half a radius.
    """
    factor = scale_factor(det.diameter_m / 2 / pixel_m, radius_px)
    px = pixel_m * factor
    best = det
    scales = 2.0 ** (np.linspace(-0.375, 0.375, steps))
    half_max = SUPPORT * det.diameter_m * scales[-1] / 2 / px + 1
    search = max(2, int(det.diameter_m / 4 / px))
    pad = int(np.ceil((half_max + search + 1) * factor))
    step = int(factor) if factor >= 1 else 1
    r_lo = max(int(det.row) - pad, 0) // step * step
    c_lo = max(int(det.col) - pad, 0) // step * step
    crop = image[r_lo : int(det.row) + pad + 1, c_lo : int(det.col) + pad + 1]
    patch = resample(crop, factor)
    pr = int(round((det.row - r_lo + 0.5) / factor - 0.5))
    pc = int(round((det.col - c_lo + 0.5) / factor - 0.5))
    for sc, kd in ((sc, kd) for sc in scales for kd in SIZING_DEGRADATION):
        d_m = det.diameter_m * sc
        win = _ncc_window(patch, crater_template(d_m / 2 / px, sun, kd), pr, pc, search)
        y, x = np.unravel_index(np.argmax(win), win.shape)
        if best is det or win[y, x] > best.score:
            fr = r_lo + (pr - search + y + 0.5) * factor - 0.5
            fc = c_lo + (pc - search + x + 0.5) * factor - 0.5
            best = Detection(float(fr), float(fc), float(d_m), float(win[y, x]), kd)
    if best is det:
        return det
    # Score and template stage stay those of the full bank: sizing only moves the circle.
    return Detection(
        best.row,
        best.col,
        best.diameter_m,
        max(det.score, best.score),
        det.template_degradation if det.score >= best.score else best.template_degradation,
        det.snr,
    )


def detect_craters(
    image: FloatArray,
    pixel_m: float,
    sun: Sun,
    d_min_m: float = 20.0,
    d_max_m: float = 1000.0,
    threshold: float = 0.35,
    valid: NDArray[np.bool_] | None = None,
    refine: bool = True,
    snr_min: float = 5.0,
    noise: float | None = None,
    nms_ratio: float = 2.0,
) -> list[Detection]:
    """Detect craters between ``d_min_m`` and ``d_max_m`` in an image of ``pixel_m`` resolution.

    ``valid`` (same shape as the image) marks usable pixels; detections centred elsewhere are
    dropped and invalid pixels are filled with the valid median before correlation.
    A candidate must also stand ``snr_min`` times above the pixel noise (``noise``, estimated
    from the image when not given): correlation alone is blind to contrast, so pure noise can
    correlate well with a small template.
    ``nms_ratio`` is the size ratio below which overlapping detections compete; a value near 1
    keeps one candidate per scale at a place, for a second stage to choose between.
    """
    if pixel_m <= 0 or not 0 < d_min_m < d_max_m:
        raise ValueError("need pixel_m > 0 and 0 < d_min_m < d_max_m")
    if not -1 < threshold < 1:
        raise ValueError("threshold must be in (-1, 1)")
    img = np.asarray(image, dtype=float)
    if valid is not None:
        img = np.where(valid, img, np.median(img[valid]))
    bank = {
        (r, k): crater_template(r, sun, k) for r in TEMPLATE_RADII_PX for k in TEMPLATE_DEGRADATION
    }
    base_noise = noise if noise is not None else noise_sigma(img)
    found: list[Detection] = []
    level = min(0, int(np.floor(np.log2(d_min_m / (2 * TEMPLATE_RADII_PX[0] * pixel_m)))))
    level = max(level, -2)  # at most 4x upsampling: smaller craters are below the image's reach
    while True:
        factor = 2.0**level
        px = pixel_m * factor
        if 2 * TEMPLATE_RADII_PX[0] * px > d_max_m:
            break
        if 2 * TEMPLATE_RADII_PX[-1] * 2**0.25 * px >= d_min_m:
            small = resample(img, factor)
            if min(small.shape) <= 2 * SUPPORT * TEMPLATE_RADII_PX[-1] + 2:
                break
            # Noise of the resampled image: upsampling does not lower it, block means do.
            sigma = base_noise / max(factor, 1.0)
            for r in TEMPLATE_RADII_PX:
                d_m = 2 * r * px
                if not d_min_m <= d_m <= d_max_m:
                    continue
                pairs = [correlate(small, bank[(r, k)]) for k in TEMPLATE_DEGRADATION]
                maps = np.stack([p[0] for p in pairs])
                best = maps.argmax(axis=0)
                score = maps.max(axis=0)
                snr = np.take_along_axis(np.stack([p[1] for p in pairs]), best[None], 0)[0] / sigma
                score = np.where(snr >= snr_min, score, -1.0)
                rows, cols = _local_maxima(score, threshold, max(1, int(r / 2)))
                for y, x in zip(rows, cols, strict=True):
                    fr, fc = (y + 0.5) * factor - 0.5, (x + 0.5) * factor - 0.5
                    if valid is not None and not valid[int(round(fr)), int(round(fc))]:
                        continue
                    found.append(
                        Detection(
                            float(fr),
                            float(fc),
                            float(d_m),
                            float(score[y, x]),
                            TEMPLATE_DEGRADATION[best[y, x]],
                            float(snr[y, x]),
                        )
                    )
        level += 1
    found = non_max_suppression(found, max_ratio=nms_ratio)
    if refine:
        found = non_max_suppression(
            [refine_detection(img, pixel_m, sun, d) for d in found], max_ratio=nms_ratio
        )
    return [d for d in found if d_min_m <= d.diameter_m <= d_max_m and d.score > threshold]


def estimate_sun_azimuth(
    image: FloatArray,
    pixel_m: float,
    incidence_deg: float = 55.0,
    d_min_m: float = 50.0,
    d_max_m: float = 1000.0,
    step_deg: float = 30.0,
    top: int = 10,
    snr_min: float = 5.0,
) -> float:
    """Sun azimuth (deg clockwise from image up) at which crater templates fit the image best.

    Each trial azimuth is scored by the mean of the ``top`` strongest local maxima of the fresh
    template's correlation over the scales between ``d_min_m`` and ``d_max_m``.
    For mosaics, call this per source image.
    """
    img = np.asarray(image, dtype=float)
    base_noise = noise_sigma(img)
    best_az, best_val = 0.0, -np.inf
    for az in np.arange(0.0, 360.0, step_deg):
        sun = Sun(incidence_deg, float(az))
        peaks: list[float] = []
        level = 0
        while True:
            factor = 2**level
            px = pixel_m * factor
            if 2 * TEMPLATE_RADII_PX[0] * px > d_max_m:
                break
            small = downsample(img, factor)
            if min(small.shape) <= 2 * SUPPORT * TEMPLATE_RADII_PX[-1] + 2:
                break
            sigma = base_noise / factor
            for r in TEMPLATE_RADII_PX[::2]:
                if d_min_m <= 2 * r * px <= d_max_m:
                    score, amp = correlate(small, crater_template(r, sun))
                    score = np.where(amp >= snr_min * sigma, score, -1.0)
                    rows, cols = _local_maxima(score, 0.0, max(1, int(r)))
                    peaks += list(score[rows, cols])
            level += 1
        if peaks:
            val = float(np.mean(np.sort(peaks)[-top:]))
            if val > best_val:
                best_az, best_val = float(az), val
    return best_az
