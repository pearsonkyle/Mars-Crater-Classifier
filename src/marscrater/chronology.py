"""Mars crater production and chronology functions, and Poisson model ages.

The system is the one used by Morgan et al. (2025): the Hartmann & Daubar (2016) production
function (tabular, incremental root-2 bins) with the Michael (2013) iteration of the Hartmann (2005)
chronology function, and the Poisson age likelihood of Michael et al. (2016).
The tables follow craterstats' ``functions.txt`` (G. Michael, BSD-3).

Diameters are in km unless a name says ``_m``; times in Ga unless a name says ``_ma``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

_HD2016_H = (
    1.10e05, 7.50e04, 4.50e04, 2.40e04, 1.10e04, 4.20e03, 1.60e03, 6.00e02, 1.90e02, 6.70e01,
    2.40e01, 9.44e00, 3.30e00, 1.22e00, 4.37e-01, 1.47e-01, 4.70e-02, 1.38e-02, 4.02e-03, 1.15e-03,
    3.08e-04, 1.28e-04, 6.85e-05, 3.67e-05, 1.98e-05, 1.06e-05, 5.68e-06, 3.04e-06, 1.62e-06,
    8.71e-07, 4.67e-07, 2.40e-07, 1.12e-07, 5.21e-08, 2.43e-08, 1.13e-08, 5.28e-09, 2.47e-09,
    1.15e-09, 5.37e-10,
)  # fmt: skip


def bin_bias_correction(beta: float, k: ArrayLike) -> FloatArray:
    """Ratio of a binned to the true differential density for a power law of slope ``k``.

    Michael (2013), Eq. 2. ``beta`` is the ratio of adjacent bin edges; ``k`` the cumulative slope.
    """
    k = np.asarray(k, dtype=float)
    g = beta**0.5 - beta**-0.5
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = (beta ** (k / 2.0) - beta ** (-k / 2.0)) / (g * k)
    return np.where(np.abs(k) < 1e-5, 1.0, ratio)


@dataclass(frozen=True)
class TabularProductionFunction:
    """Hartmann-style production function tabulated in incremental root-2 bins.

    ``a0`` is log10 of the cumulative density (km^-2) at D = 1 km.
    """

    name: str
    h: tuple[float, ...]
    index_1km: int
    _log_c: FloatArray = field(init=False, repr=False)
    _log_dmin: FloatArray = field(init=False, repr=False)
    _log_dmean: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        h = np.asarray(self.h, dtype=float)
        log_c = np.log10(np.cumsum(h[::-1])[::-1])
        log_c -= log_c[self.index_1km]
        d_min = 2.0 ** ((np.arange(h.size) - self.index_1km) / 2.0)
        object.__setattr__(self, "_log_c", log_c)
        object.__setattr__(self, "_log_dmin", np.log10(d_min))
        object.__setattr__(self, "_log_dmean", np.log10(d_min * 2**0.25))

    @property
    def d_range_km(self) -> tuple[float, float]:
        return float(10 ** self._log_dmean[0]), float(10 ** self._log_dmean[-1])

    def cumulative(self, d_km: ArrayLike, a0: float) -> FloatArray:
        """Cumulative density N(>=D) in km^-2."""
        x = np.log10(np.asarray(d_km, dtype=float))
        return 10 ** (np.interp(x, self._log_dmin, self._log_c) + a0)

    def differential(self, d_km: ArrayLike, a0: float) -> FloatArray:
        """Differential density dN/dD in km^-3, with the root-2 binning bias removed."""
        c = 10 ** (self._log_c + a0)
        h = c - np.concatenate((c[1:], [0.0]))
        beta = math.sqrt(2.0)
        f_bin = h / 10**self._log_dmean / (2**0.25 - 2**-0.25)
        k = (self._log_c - np.roll(self._log_c, -1)) / np.log10(beta)
        k[-1] = k[-2]
        f = f_bin / bin_bias_correction(beta, k)
        x = np.log10(np.asarray(d_km, dtype=float))
        return 10 ** np.interp(x, self._log_dmean, np.log10(f))

    def cumulative_slope(self, d_km: float, a0: float = 0.0) -> float:
        """Local log-log slope of the cumulative function at ``d_km``."""
        lo, hi = d_km / 2**0.25, d_km * 2**0.25
        return float(
            np.log10(self.cumulative(hi, a0) / self.cumulative(lo, a0)) / np.log10(hi / lo)
        )


@dataclass(frozen=True)
class ExponentialChronology:
    """N(1 km) = a (exp(b t) - 1) + c t  (t in Ga), the form of Neukum (1983) and successors."""

    name: str
    a: float
    b: float
    c: float

    def n1(self, t_ga: ArrayLike) -> FloatArray:
        t = np.asarray(t_ga, dtype=float)
        return self.a * (np.exp(self.b * t) - 1.0) + self.c * t

    def rate(self, t_ga: ArrayLike) -> FloatArray:
        """dN(1 km)/dt in km^-2 Ga^-1."""
        t = np.asarray(t_ga, dtype=float)
        return self.a * self.b * np.exp(self.b * t) + self.c

    def time_from_n1(self, n1: ArrayLike, tol: float = 1e-13) -> FloatArray:
        """Invert N1(t) by Newton's method.

        N1 is increasing and convex, and both n1/c and log(n1/a + 1)/b bound the root from above,
        so Newton steps from the smaller bound decrease monotonically onto the root.
        """
        n1 = np.asarray(n1, dtype=float)
        t = np.minimum(n1 / self.c, np.log1p(n1 / self.a) / self.b)
        for _ in range(100):
            step = (self.n1(t) - n1) / self.rate(t)
            t = t - step
            if np.all(np.abs(step) <= tol * np.maximum(t, 1e-9)):
                break
        return t


HARTMANN_DAUBAR_2016 = TabularProductionFunction(
    name="Mars, Hartmann & Daubar (2016)", h=_HD2016_H, index_1km=20
)
MICHAEL_2013_MARS = ExponentialChronology(
    name="Mars, Hartmann (2005) [Michael (2013)]", a=3.79e-14, b=6.93, c=5.84e-4
)


def model_age_from_density(
    n_cum: float,
    d_km: float,
    pf: TabularProductionFunction = HARTMANN_DAUBAR_2016,
    cf: ExponentialChronology = MICHAEL_2013_MARS,
) -> float:
    """Model age (Ga) of a surface whose cumulative density at ``d_km`` is ``n_cum`` km^-2."""
    a0 = math.log10(n_cum) - math.log10(float(pf.cumulative(d_km, 0.0)))
    return float(cf.time_from_n1(10**a0))


@dataclass(frozen=True)
class AgeResult:
    """Poisson model age: median and the 15.9 / 84.1 percentiles, in Ma."""

    median_ma: float
    lower_ma: float
    upper_ma: float
    n: int
    t_ga: FloatArray = field(repr=False)
    pdf: FloatArray = field(repr=False)

    def __str__(self) -> str:
        return (
            f"{self.median_ma:.3g} +{self.upper_ma - self.median_ma:.2g}"
            f" -{self.median_ma - self.lower_ma:.2g} Ma (n={self.n})"
        )


def poisson_age(
    n: int,
    d_min_m: float,
    d_max_m: float,
    area_km2: float,
    pf: TabularProductionFunction = HARTMANN_DAUBAR_2016,
    cf: ExponentialChronology = MICHAEL_2013_MARS,
    samples: int = 20000,
) -> AgeResult:
    """Age likelihood from ``n`` craters with ``d_min_m <= D < d_max_m`` on ``area_km2``.

    Michael et al. (2016): P(t) is proportional to Poisson(n | lambda(t)) * dN1/dt,
    where lambda is the expected count in the diameter range for a surface of age t.
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    if not 0 < d_min_m < d_max_m:
        raise ValueError("need 0 < d_min_m < d_max_m")
    if area_km2 <= 0:
        raise ValueError("area_km2 must be positive")
    x = np.linspace(-10.0, 5.0, samples)  # offsets in a0, evenly spaced in fitting space
    a0 = math.log10(float(cf.n1(1.0))) + x
    t = cf.time_from_n1(10**a0)
    window = pf.cumulative(d_min_m / 1e3, 0.0) - pf.cumulative(d_max_m / 1e3, 0.0)
    lam = window * 10**a0 * area_km2
    log_pmf = n * np.log(lam) - lam - math.lgamma(n + 1)
    weight = np.exp(log_pmf - log_pmf.max()) * cf.rate(t)
    dt = np.gradient(t)
    pdf = weight / np.sum(weight * dt)
    cdf = np.cumsum(pdf * dt)
    lo, med, hi = np.interp([0.15866, 0.5, 0.84134], cdf, t) * 1e3
    return AgeResult(float(med), float(lo), float(hi), n, t, pdf)
