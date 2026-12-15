"""Write web/test/python_reference.json: Python numbers for the browser port's test."""

from __future__ import annotations

import json
from pathlib import Path

from marscrater.chronology import HARTMANN_DAUBAR_2016, poisson_age

OUT = Path(__file__).resolve().parents[1] / "web" / "test" / "python_reference.json"


def main() -> int:
    cum = [
        {"d_km": d, "a0": a0, "value": float(HARTMANN_DAUBAR_2016.cumulative(d, a0))}
        for d in (0.013, 0.05, 0.1, 0.33, 1.0, 4.2, 40.0)
        for a0 in (-4.0, -2.5)
    ]
    ages = []
    for n, lo, hi, area in (
        (14, 50, 105, 491),
        (0, 100, 500, 100),
        (461, 100, 500, 1527),
        (3, 20, 40, 2),
    ):
        a = poisson_age(n, lo, hi, area)
        ages.append(
            {
                "n": n,
                "d_min_m": lo,
                "d_max_m": hi,
                "area_km2": area,
                "median": a.median_ma,
                "lower": a.lower_ma,
                "upper": a.upper_ma,
            }
        )
    OUT.write_text(json.dumps({"cumulative": cum, "ages": ages}, indent=1))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
