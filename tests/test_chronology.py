"""Chronology and production function against independent references.

References:
- Morgan et al. (2025) Table 1: 22 published Poisson ages from counts, areas and diameter ranges.
- craterstats (G. Michael's code, BSD), when installed: the same functions from another code.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from marscrater.chronology import (
    HARTMANN_DAUBAR_2016,
    MICHAEL_2013_MARS,
    model_age_from_density,
    poisson_age,
)

TABLE1 = Path(__file__).resolve().parents[1] / "data" / "reference" / "morgan2025_table1.csv"


def _table1() -> list[dict[str, str]]:
    with TABLE1.open() as fh:
        rows = [line for line in fh if not line.startswith("#")]
    return list(csv.DictReader(rows))


def _row_id(r: dict[str, str]) -> str:
    return f"{r['region']}-{r['landform']}-{r['population']}-{r['fit']}"


@pytest.mark.parametrize("row", _table1(), ids=_row_id)
def test_poisson_age_reproduces_morgan2025_table1(row: dict[str, str]) -> None:
    age = poisson_age(
        n=int(row["n"]),
        d_min_m=float(row["d_min_m"]),
        d_max_m=float(row["d_max_m"]),
        area_km2=float(row["area_km2"]),
    )
    published = float(row["age_ma"])
    # Published ages are rounded to 2 significant figures and the diameter ranges to round numbers.
    assert age.median_ma == pytest.approx(published, rel=0.05)
    # The quoted 1-sigma is the Poisson width; ours agrees to 30 % (asymmetric vs symmetric quote).
    half_width = 0.5 * (age.upper_ma - age.lower_ma)
    assert half_width == pytest.approx(float(row["err_ma"]), rel=0.3)


def test_chronology_n1_at_1ga_and_inverse() -> None:
    cf = MICHAEL_2013_MARS
    # N(1 km) at 1 Ga from the coefficients: a*(exp(b)-1) + c
    expected = 3.79e-14 * (np.exp(6.93) - 1.0) + 5.84e-4
    assert cf.n1(1.0) == pytest.approx(expected, rel=1e-12)
    t = np.array([1e-4, 0.003, 0.2, 1.0, 3.5])
    assert cf.time_from_n1(cf.n1(t)) == pytest.approx(t, rel=1e-6)


def test_production_function_normalised_at_1km() -> None:
    a0 = -3.0
    assert HARTMANN_DAUBAR_2016.cumulative(1.0, a0) == pytest.approx(1e-3, rel=1e-12)


def test_model_age_from_density_is_inverse_of_isochron() -> None:
    pf, cf = HARTMANN_DAUBAR_2016, MICHAEL_2013_MARS
    for t in (0.003, 0.05, 0.25, 1.0):
        a0 = np.log10(cf.n1(t))
        n = pf.cumulative(0.1, a0)
        assert model_age_from_density(n, 0.1) == pytest.approx(t, rel=1e-6)


def test_against_craterstats() -> None:
    cst = pytest.importorskip("craterstats")
    functions = Path(cst.PATH) / "config" / "functions.txt"
    pf_ref = cst.Productionfn(str(functions), "Mars, Hartmann & Daubar (2016)")
    cf_ref = cst.Chronologyfn(str(functions), "Mars, Hartmann (2005) [Michael (2013)]")
    d = np.geomspace(0.012, 50.0, 60)
    for a0 in (-4.0, -2.5):
        assert HARTMANN_DAUBAR_2016.cumulative(d, a0) == pytest.approx(pf_ref.C(d, a0), rel=1e-9)
        assert HARTMANN_DAUBAR_2016.differential(d, a0) == pytest.approx(pf_ref.F(d, a0), rel=1e-6)
    t = np.linspace(0.001, 4.0, 50)
    assert MICHAEL_2013_MARS.n1(t) == pytest.approx(cf_ref.N1(t), rel=1e-12)
