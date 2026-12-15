"""Write docs/VALIDATION.md: every component against its independent reference.

Runs the fast checks itself (chronology against Morgan et al. 2025 Table 1 and craterstats; the
detector and the depth estimate on synthetic scenes) and collects the benchmark outputs that
`ctx_benchmark.py` and `hirise_dtm_check.py` wrote under docs/validation/.

    python scripts/make_validation.py
"""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

import numpy as np

from marscrater import __version__
from marscrater.chronology import HARTMANN_DAUBAR_2016, MICHAEL_2013_MARS, poisson_age
from marscrater.degradation import depth_ratio_from_image
from marscrater.detect import detect_craters
from marscrater.evaluate import Circles, match, pr_curve
from marscrater.render import Sun
from marscrater.synth import make_scene

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def table1() -> tuple[list[str], float]:
    with (ROOT / "data/reference/morgan2025_table1.csv").open() as fh:
        rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    out = [
        "| Region | Landform | Population | D range (m) | n | Published (Ma) | This code (Ma) | Ratio |",
        "|---|---|---|---|---|---|---|---|",
    ]
    ratios = []
    for r in rows:
        a = poisson_age(int(r["n"]), float(r["d_min_m"]), float(r["d_max_m"]), float(r["area_km2"]))
        pub = float(r["age_ma"])
        ratios.append(a.median_ma / pub)
        out.append(
            f"| {r['region']} | {r['landform']} | {r['population']} | {r['d_min_m']}-{r['d_max_m']}"
            f" | {r['n']} | {pub:g} ± {r['err_ma']} | {a.median_ma:.3g}"
            f" +{a.upper_ma - a.median_ma:.2g} −{a.median_ma - a.lower_ma:.2g} | {ratios[-1]:.3f} |"
        )
    return out, float(np.max(np.abs(np.array(ratios) - 1)))


def craterstats_check() -> str:
    try:
        import craterstats as cst
    except ImportError:
        return "craterstats not installed: comparison not run."
    fn = Path(cst.PATH) / "config" / "functions.txt"
    pf = cst.Productionfn(str(fn), "Mars, Hartmann & Daubar (2016)")
    cf = cst.Chronologyfn(str(fn), "Mars, Hartmann (2005) [Michael (2013)]")
    d = np.geomspace(0.012, 50.0, 200)
    c = np.max(np.abs(HARTMANN_DAUBAR_2016.cumulative(d, -3.0) / pf.C(d, -3.0) - 1))
    f = np.max(np.abs(HARTMANN_DAUBAR_2016.differential(d, -3.0) / pf.F(d, -3.0) - 1))
    t = np.linspace(0.001, 4.0, 200)
    n = np.max(np.abs(MICHAEL_2013_MARS.n1(t) / cf.N1(t) - 1))
    return (
        f"craterstats {getattr(cst, '__version__', '')}: largest relative difference over"
        f" D = 12 m to 50 km: cumulative {c:.1e}, differential {f:.1e}; N(1) over 0-4 Ga {n:.1e}."
    )


def synthetic_detection() -> list[str]:
    diam = np.array([30, 40, 50, 60, 80, 100, 130, 160, 200, 250.0])
    deg = np.tile([0.0, 0.004, 0.012, 0.03, 0.0], 2)
    rows = {}
    for lo in (50.0, 80.0):
        scores, matched, n_ref, ratios = [], [], 0, []
        for seed in range(3):
            s = make_scene(shape=(1024, 1024), diameters_m=diam, kappa_t_over_d2=deg, seed=seed)
            dets = detect_craters(s.image, 1.0, s.sun, d_min_m=lo * 0.9, d_max_m=320, threshold=0.3)
            det = Circles(
                np.array([d.row for d in dets]),
                np.array([d.col for d in dets]),
                np.array([d.diameter_m for d in dets]),
                np.array([d.score for d in dets]),
            )
            big = [c for c in s.craters if c.diameter_m >= lo]
            ref = Circles(
                np.array([c.row for c in big]),
                np.array([c.col for c in big]),
                np.array([c.diameter_m for c in big]),
            )
            m = match(det, ref, 1.0)
            scores += list(det.score)
            matched += list(m >= 0)
            n_ref += len(ref)
            ratios += list(det.diameter_m[m >= 0] / ref.diameter_m[m[m >= 0]])
        curve = pr_curve(np.array(scores), np.array(matched), n_ref)
        rows[lo] = (n_ref, *curve.at(0.6), float(np.median(np.abs(np.log(ratios)))))
    out = [
        "| Craters | n | Precision at score 0.6 | Recall at 0.6 | Median diameter error |",
        "|---|---|---|---|---|",
    ]
    for lo, (n, p, r, e) in rows.items():
        out.append(f"| D ≥ {lo:g} m | {n} | {p:.2f} | {r:.2f} | {np.expm1(e) * 100:.0f} % |")
    return out


def synthetic_depth() -> list[str]:
    out = ["| Case | n | Median |image d/D ÷ true − 1| | Pearson r |", "|---|---|---|---|"]
    for label, kw in (
        ("isolated, known haze", {"terrain_relief_m": 0.0, "albedo_rms": 0.0, "noise_rms": 0.0}),
        ("brain-coral texture, albedo and pixel noise", {}),
    ):
        est, true = [], []
        for seed in range(4):
            sun = Sun(55.0, 270.0)
            s = make_scene(
                shape=(1024, 1024),
                sun=sun,
                diameters_m=np.array([80.0, 120.0, 160.0, 200.0]),
                kappa_t_over_d2=np.array([0.0, 0.03, 0.004, 0.012])[np.roll(np.arange(4), seed)],
                seed=seed,
                edge_margin=2.6,
                **kw,
            )
            for c in s.craters:
                est.append(
                    depth_ratio_from_image(s.image, 1.0, sun, c.row, c.col, c.diameter_m, haze=0.15)
                )
                true.append(c.depth_ratio)
        e, t = np.array(est), np.array(true)
        out.append(
            f"| {label} | {len(e)} | {np.median(np.abs(e / t - 1)) * 100:.0f} % | {np.corrcoef(e, t)[0, 1]:.2f} |"
        )
    return out


def ctx_section() -> list[str]:
    path = DOCS / "validation/ctx/benchmark.json"
    if not path.exists():
        return ["Not run yet (`scripts/ctx_benchmark.py`)."]
    b = json.loads(path.read_text())
    out = [
        f"Scored craters: D ≥ {b['d_eval_m']:g} m. Every number below comes from a tile the classifier"
        " did not see (leave one tile out over 12 tiles).",
        "",
        "| Reference | Craters | Stage 1 only, best F1 | Stage 2, best F1 | Precision / recall at p ≥ 0.5 |",
        "|---|---|---|---|---|",
    ]
    for kind, t in b["totals"].items():
        n = next(v for k, v in t.items() if k.startswith("n_ref"))
        pr = t["stage2_by_threshold"]["0.5"]
        out.append(
            f"| {kind} | {n} | {t['stage1_only_best_f1']:.2f} | {t['stage2_best_f1']:.2f} |"
            f" {pr['precision']:.2f} / {pr['recall']:.2f} |"
        )
    out += [
        "",
        "Calibration (clustered marks): fraction of candidates that are marked craters, by predicted probability.",
        "",
    ]
    out += ["| p | n | Marked craters |", "|---|---|---|"]
    for c in b["totals"].get("clustered", {}).get("calibration", []):
        out.append(f"| {c['bin']} | {c['n']} | {c['true_fraction']:.2f} |")
    out += [
        "",
        "Counts and model ages, 200 m to 1 km, per tile (human: clustered marks; automatic: the sum of"
        " probabilities, i.e. the expected number of craters):",
        "",
        "| Tile | Human n | Automatic Σp | Human age (Ma) | Automatic age (Ma) |",
        "|---|---|---|---|---|",
    ]
    for tile, r in b["tiles"].items():
        c = r.get("count_200_1000m", {})
        a = r.get("age_200_1000m_ma", {})
        fmt = lambda v: f"{v[0]} ({v[1]}–{v[2]})" if v else "–"  # noqa: E731
        out.append(
            f"| {tile} | {c.get('human', '–')} | {c.get('auto_sum_p', '–')} | {fmt(a.get('human'))} | {fmt(a.get('auto_sum_p'))} |"
        )
    return out


def hirise_section() -> list[str]:
    files = sorted((DOCS / "validation/hirise").glob("*.json"))
    if not files:
        return ["Not run yet (`scripts/hirise_dtm_check.py`)."]
    out = [
        "| Observation | Sun (inc., az.) | Detections ≥ 0.7: bowl in DTM | Random circles: bowl | 50–100 m ≥ 0.6: bowl | d/D image vs DTM (n, r, median ratio) | Grade agreement |",
        "|---|---|---|---|---|---|---|",
    ]
    for f in files:
        r = json.loads(f.read_text())
        p7 = r["precision_by_score"].get(">=0.7", {})
        mid = r["precision_by_diameter"].get("50-100 m", {})
        dd = r.get("depth_ratio", {})
        out.append(
            f"| {r['observation']} | {r['sun']['incidence_deg']:.0f}°, {r['sun']['azimuth_deg']:.0f}° |"
            f" {p7.get('dtm_bowl_fraction', '–')} (n={p7.get('n', 0)}) | {r.get('chance_bowl_fraction', '–')} |"
            f" {mid.get('dtm_bowl_fraction', '–')} (chance {mid.get('chance_bowl_fraction', '–')}) |"
            f" {dd.get('n', 0)}, {dd.get('pearson_r', '–')}, {dd.get('median_ratio_image_over_dtm', '–')} |"
            f" {dd.get('grade_agreement', '–')} |"
        )
    return out


def main() -> int:
    t1, worst = table1()
    lines = [
        "# Validation",
        "",
        f"marscrater {__version__}, written by `scripts/make_validation.py` on {date.today().isoformat()}."
        " Do not edit by hand.",
        "",
        "## 1. Crater retention ages (chronology, production function, Poisson ages)",
        "",
        "Reference: the 22 ages of Morgan et al. (2025) Table 1, recomputed from their counts, diameter"
        " ranges and areas (Hartmann & Daubar 2016 production function, Michael 2013 chronology,"
        f" Michael et al. 2016 Poisson ages). Largest relative difference: {worst * 100:.1f} %"
        " (published ages are rounded to two figures).",
        "",
        *t1,
        "",
        "Second reference, another code: " + craterstats_check(),
        "",
        "## 2. Crater size-frequency distributions",
        "",
        "Cumulative, differential (binning-bias corrected) and R-plot presentations in pseudo-log bins"
        " match craterstats' `Cratercount.getplotdata` to 1e-6 (`tests/test_csfd.py`); craters drawn"
        " from the production function give back its differential density (pulls of mean < 0.5, width < 1.6).",
        "",
        "## 3. Synthetic craters and shading",
        "",
        "Topographic diffusion reproduces the exact solution for a Gaussian to 1e-9; shading of a tilted"
        " plane equals cos(i − α)/cos(i); a cast shadow in a pit of depth h is h·tan(i) long to two"
        " pixels (`tests/test_morphology.py`, `tests/test_render.py`).",
        "",
        "## 4. Detector on synthetic brain coral terrain",
        "",
        "Three 1 km scenes, ten craters each (30–250 m, fresh to heavily degraded), on labyrinthine"
        " ridges 2 m high with albedo and pixel noise:",
        "",
        *synthetic_detection(),
        "",
        "## 5. Detector on real images: CTX crater catalogue (Francis et al. 2020)",
        "",
        "Twelve 25 × 25 km tiles of the CTX mosaic at 12.5 m/pixel, every crater marked by six"
        " annotators (clustered), four tiles also by an expert. Stage 1: template detector."
        " Stage 2: gradient-boosted classifier on `marscrater.features`.",
        "",
        *ctx_section(),
        "",
        "## 6. Detections and depth on brain coral terrain: HiRISE DTMs",
        "",
        "Each detection on the orthoimage is measured in the stereo DTM of the same scene. A bowl is"
        " rim-to-floor d/D ≥ 0.03; random circles of the same sizes give the chance level, which is"
        " high on brain coral terrain because its cells are closed depressions of crater size."
        " Photoclinometric d/D uses I/F and a sky-light fraction of 0.2 fitted on PSP_001410_2210"
        " (so that scene is not an independent test of the depth scale; ESP_016287_2205 is).",
        "",
        *hirise_section(),
        "",
        "## 7. Degradation (image-based d/D) on synthetic craters",
        "",
        *synthetic_depth(),
        "",
        "## Not validated",
        "",
        "- The grade boundaries (fresh ≥ 75 % and heavy < 50 % of the fresh 1:5 depth) follow the"
        " wording of Morgan et al. (2025) but have not been compared with their hand grades (not public).",
        "- No automatic count has been compared with a hand count on HiRISE images of brain coral"
        " terrain: the CTX catalogue covers 50 m to km craters at 12.5 m/pixel on other terrain.",
        "- Model ages from automatic counts have not been checked against a published age of the same area.",
        "- Image-based d/D is checked on two DTM scenes only, nearly all of whose craters are heavily"
        " degraded; fresh craters are too few there to test the fresh grade.",
        "",
    ]
    (DOCS / "VALIDATION.md").write_text("\n".join(lines))
    print(f"wrote {DOCS / 'VALIDATION.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
