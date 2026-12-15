"""Crater size-frequency presentations against craterstats and analytic limits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from marscrater.chronology import HARTMANN_DAUBAR_2016
from marscrater.csfd import CraterCount, pseudo_log_bins, write_diam_file


def _random_count(n: int = 400, seed: int = 1) -> CraterCount:
    rng = np.random.default_rng(seed)
    d_km = 0.05 * (1.0 - rng.random(n)) ** (-1.0 / 2.0)  # cumulative slope -2 above 50 m
    return CraterCount(d_km=d_km, area_km2=250.0)


def test_pseudo_log_bins_cover_data() -> None:
    bins = pseudo_log_bins(np.array([0.052, 0.9]))
    assert bins[0] <= 0.052 < bins[1]
    assert bins[-2] <= 0.9 < bins[-1]
    assert np.all(np.diff(bins) > 0)


def test_cumulative_of_power_law_recovers_slope() -> None:
    c = _random_count(20000, seed=3)
    d, n, _ = c.cumulative()
    keep = (d > 0.06) & (d < 0.3)
    slope = np.polyfit(np.log10(d[keep]), np.log10(n[keep]), 1)[0]
    assert slope == pytest.approx(-2.0, abs=0.05)


def test_differential_of_production_sample_matches_function() -> None:
    """Craters drawn from the production function give back its differential density."""
    rng = np.random.default_rng(7)
    a0, area = -3.0, 2000.0
    pf = HARTMANN_DAUBAR_2016
    grid = np.geomspace(0.05, 2.0, 4000)
    n_total = (pf.cumulative(0.05, a0) - pf.cumulative(2.0, a0)) * area
    cdf = 1.0 - (pf.cumulative(grid, a0) - pf.cumulative(2.0, a0)) * area / n_total
    d = np.interp(rng.random(int(rng.poisson(n_total))), cdf, grid)
    c = CraterCount(d_km=d, area_km2=area)
    dm, f, err = c.differential(pf=pf)
    model = pf.differential(dm, a0)
    ok = (dm > 0.06) & (dm < 0.5)
    pulls = (f[ok] - model[ok]) / err[ok]
    assert abs(np.mean(pulls)) < 0.5
    assert np.std(pulls) < 1.6


@pytest.mark.parametrize("presentation", ["cumulative", "differential", "R-plot"])
def test_against_craterstats(tmp_path: Path, presentation: str) -> None:
    cst = pytest.importorskip("craterstats")
    c = _random_count()
    path = tmp_path / "count.diam"
    write_diam_file(c, path)
    ref = cst.Cratercount(str(path))
    functions = Path(cst.PATH) / "config" / "functions.txt"
    pf_ref = cst.Productionfn(str(functions), "Mars, Hartmann & Daubar (2016)")
    out = ref.getplotdata(presentation, "pseudo-log", pf=pf_ref)
    if presentation == "cumulative":
        d, y, err = c.cumulative(binning="pseudo-log")
    elif presentation == "differential":
        d, y, err = c.differential(pf=HARTMANN_DAUBAR_2016)
    else:
        d, y, err = c.r_plot()
    assert d == pytest.approx(out["d"], rel=1e-9)
    assert y == pytest.approx(out["y"], rel=1e-6)
    if presentation == "differential":
        # craterstats takes err before the binning-bias correction; ours keeps err/y = 1/sqrt(n).
        assert err / y == pytest.approx(out["err"] / out["y"], rel=0.05)
    else:
        assert err == pytest.approx(out["err"], rel=1e-6)


def test_subset_and_validation() -> None:
    c = _random_count()
    s = c.subset(c.d_km > 0.1)
    assert s.area_km2 == c.area_km2 and np.all(s.d_km > 0.1)
    with pytest.raises(ValueError):
        CraterCount(d_km=np.array([0.1, -1.0]), area_km2=1.0)
    with pytest.raises(ValueError):
        CraterCount(d_km=np.array([0.1]), area_km2=0.0)
