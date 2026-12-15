"""Crater size-frequency distributions: cumulative, differential and R-plot presentations.

The binned presentations follow craterstats (Michael 2013) so that counts made here and counts
loaded into CraterStats give the same plots: pseudo-log bins, Poisson error bars of y/sqrt(n),
and the binning-bias correction of the differential form.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from marscrater.chronology import TabularProductionFunction, bin_bias_correction

FloatArray = NDArray[np.float64]
Presentation = tuple[FloatArray, FloatArray, FloatArray]

_PSEUDO_LOG = (
    1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0,
)  # fmt: skip


def pseudo_log_bins(d_km: FloatArray) -> FloatArray:
    """Bin edges (km) of the pseudo-log scheme covering ``d_km``, one edge beyond the largest."""
    lo, hi = np.log10(np.min(d_km)), np.log10(np.max(d_km)) + 0.001
    decades = 10.0 ** np.arange(int(np.floor(lo)), int(np.ceil(hi + 0.1)))
    edges = np.outer(decades, _PSEUDO_LOG).ravel()
    q = np.searchsorted(edges, 10.0 ** np.array([lo, hi]))
    return edges[max(q[0] - 1, 0) : q[1] + 1]


@dataclass(frozen=True)
class CraterCount:
    """Crater diameters (km) counted on an area (km^2)."""

    d_km: FloatArray
    area_km2: float

    def __post_init__(self) -> None:
        d = np.asarray(self.d_km, dtype=float).ravel()
        if np.any(~np.isfinite(d)) or np.any(d <= 0):
            raise ValueError("crater diameters must be finite and positive")
        if not self.area_km2 > 0:
            raise ValueError("area_km2 must be positive")
        object.__setattr__(self, "d_km", d)

    def __len__(self) -> int:
        return int(self.d_km.size)

    def subset(self, mask: NDArray[np.bool_]) -> CraterCount:
        return CraterCount(self.d_km[mask], self.area_km2)

    def _binned(self) -> tuple[FloatArray, NDArray[np.int64]]:
        edges = pseudo_log_bins(self.d_km)
        n, _ = np.histogram(self.d_km, bins=edges)
        return edges, n

    def cumulative(self, binning: str | None = None) -> Presentation:
        """N(>=D) per km^2 with Poisson errors.

        ``binning=None`` gives one point per crater; ``"pseudo-log"`` gives one per occupied bin
        at its lower edge, as CraterStats plots it.
        """
        if binning is None:
            d = np.sort(self.d_km)[::-1]
            ncum = np.arange(1, d.size + 1, dtype=float)
            y = ncum / self.area_km2
            return d, y, y / np.sqrt(ncum)
        if binning != "pseudo-log":
            raise ValueError(f"unknown binning {binning!r}")
        edges, n = self._binned()
        ncum = np.cumsum(n[::-1])[::-1].astype(float)
        q = n > 0
        y = ncum[q] / self.area_km2
        return edges[:-1][q], y, y / np.sqrt(ncum[q])

    def differential(self, pf: TabularProductionFunction | None = None) -> Presentation:
        """dN/dD (km^-3) in pseudo-log bins, corrected for binning bias (Michael 2013, Sec. 5).

        The local slope comes from ``pf`` when given, else a cumulative slope of -3 is assumed.
        """
        edges, n = self._binned()
        q = n > 0
        lo, hi = edges[:-1][q], edges[1:][q]
        d = np.sqrt(lo * hi)
        y = n[q] / (hi - lo) / self.area_km2
        err = y / np.sqrt(n[q])
        beta = (d / lo) ** 2
        if pf is None:
            k = np.full_like(d, -3.0)
        else:
            k = np.log10(
                pf.cumulative(d * np.sqrt(beta), 0.0) / pf.cumulative(d / np.sqrt(beta), 0.0)
            ) / np.log10(beta)
        f = np.array([bin_bias_correction(b, kk) for b, kk in zip(beta, k, strict=True)])
        return d, y / f, err / f

    def r_plot(self) -> Presentation:
        """Relative plot R = D^3 dN/dD (Arvidson et al. 1979), not bias-corrected."""
        edges, n = self._binned()
        q = n > 0
        lo, hi = edges[:-1][q], edges[1:][q]
        d = np.sqrt(lo * hi)
        y = d**3 * n[q] / (hi - lo) / self.area_km2
        return d, y, y / np.sqrt(n[q])


def write_diam_file(count: CraterCount, path: str | Path) -> None:
    """Write a CraterStats ``.diam`` file (diameters in km)."""
    lines = [f"area={count.area_km2!r}", "crater={diameter"]
    lines += [f"{d:.10f}" for d in np.sort(count.d_km)[::-1]]
    lines.append("}")
    Path(path).write_text("\n".join(lines) + "\n")
