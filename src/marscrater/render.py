"""Lambertian shading of an elevation grid with cast shadows and atmospheric haze.

Image convention: rows run south (down), columns east (right), north up.
``Sun.azimuth_deg`` is the direction toward the sun, clockwise from north (270 = lit from the left).
Brightness is relative to flat ground of the same albedo: 1 on the flat, ``haze`` in shadow.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Sun:
    incidence_deg: float  # angle from the vertical
    azimuth_deg: float  # toward the sun, clockwise from north (image up)

    def __post_init__(self) -> None:
        if not 0 <= self.incidence_deg < 89:
            raise ValueError("incidence_deg must be in [0, 89)")

    @property
    def toward_sun(self) -> tuple[float, float]:
        """Unit step (d_row, d_col) along the ground toward the sun."""
        a = np.radians(self.azimuth_deg)
        return -float(np.cos(a)), float(np.sin(a))

    @property
    def vector(self) -> tuple[float, float, float]:
        """Unit vector to the sun as (east, north, up)."""
        i, a = np.radians(self.incidence_deg), np.radians(self.azimuth_deg)
        return float(np.sin(i) * np.sin(a)), float(np.sin(i) * np.cos(a)), float(np.cos(i))


def _sample(z: FloatArray, rows: FloatArray, cols: FloatArray) -> FloatArray:
    """Bilinear sample with edge clamping."""
    ny, nx = z.shape
    r = np.clip(rows, 0, ny - 1)
    c = np.clip(cols, 0, nx - 1)
    r0 = np.minimum(np.floor(r).astype(int), ny - 2)
    c0 = np.minimum(np.floor(c).astype(int), nx - 2)
    fr, fc = r - r0, c - c0
    return (
        z[r0, c0] * (1 - fr) * (1 - fc)
        + z[r0 + 1, c0] * fr * (1 - fc)
        + z[r0, c0 + 1] * (1 - fr) * fc
        + z[r0 + 1, c0 + 1] * fr * fc
    )


def cast_shadow(z: FloatArray, pixel_m: float, sun: Sun) -> NDArray[np.bool_]:
    """True where the terrain toward the sun rises above the ray to the sun."""
    dr, dc = sun.toward_sun
    rise = pixel_m / np.tan(np.radians(sun.incidence_deg))  # ray rise per pixel stepped
    steps = int(np.ceil((z.max() - z.min()) / rise)) + 1
    rows, cols = np.mgrid[: z.shape[0], : z.shape[1]].astype(float)
    shadow = np.zeros(z.shape, dtype=bool)
    for k in range(1, steps + 1):
        rr, cc = rows + k * dr, cols + k * dc
        inside = (rr >= 0) & (rr <= z.shape[0] - 1) & (cc >= 0) & (cc <= z.shape[1] - 1)
        if not inside.any():
            break
        shadow |= inside & (_sample(z, rr, cc) > z + k * rise + 1e-9)
    return shadow


def hillshade(z: FloatArray, pixel_m: float, sun: Sun, haze: float = 0.0) -> FloatArray:
    """Relative brightness of terrain ``z`` (m) on a grid of ``pixel_m``."""
    if not 0 <= haze < 1:
        raise ValueError("haze must be in [0, 1)")
    dz_drow, dz_dcol = np.gradient(np.asarray(z, dtype=float), pixel_m)
    east, north, up = sun.vector
    # Surface normal (-dz/dx_east, -dz/dy_north, 1); north = -row.
    cos_local = (-dz_dcol * east + dz_drow * north + up) / np.sqrt(1 + dz_dcol**2 + dz_drow**2)
    direct = np.clip(cos_local, 0, None) / up
    direct[cast_shadow(z, pixel_m, sun)] = 0.0
    return (1 - haze) * direct + haze
