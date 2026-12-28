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
from marscrater.features import PATCH_CELLS, PATCH_WINDOW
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


def completeness_section() -> list[str]:
    path = DOCS / "validation/ctx/benchmark.json"
    b = json.loads(path.read_text()) if path.exists() else {}
    c = b.get("completeness")
    if not c:
        return ["Not run yet (`scripts/ctx_benchmark.py train`)."]
    out = [
        "The sum of probabilities misses craters the first stage never proposed. Each tile's count is"
        " therefore multiplied, bin by bin in diameter (√2 bins), by the ratio of human count to the sum"
        " of probabilities on the other eleven tiles: the tile is left out of both the classifier and"
        " the correction.",
        "",
        "| Range | Tiles | Σp / human (median) | Corrected / human (median) | Range over tiles | Scatter (dex) |",
        "|---|---|---|---|---|---|",
    ]
    for key in ("100-400 m", "200-800 m"):
        r = c[key]
        out.append(
            f"| {key} | {r['tiles']} | {r['median_raw_over_human']:.2f} | {r['median_corrected_over_human']:.2f} |"
            f" {r['range_corrected_over_human'][0]:.2f}–{r['range_corrected_over_human'][1]:.2f} | {r['scatter_corrected_log10']:.2f} |"
        )
    out += [
        "",
        "So corrected counts are unbiased on average, but on one 25 km tile they scatter by a factor of"
        " about 1.7 (0.24 dex) about the human count, and model ages, which scale nearly with the count,"
        " by as much. Figure: `docs/figures/ctx_counts.png`.",
    ]
    return out


def humans_section() -> list[str]:
    path = DOCS / "validation/ctx/humans.json"
    if not path.exists():
        return ["Not run yet (`scripts/ctx_benchmark.py humans`)."]
    h = json.loads(path.read_text())
    out = [
        f"Craters ≥ {h['d_eval_m']:g} m on the four tiles that have an expert's marks and each annotator's own marks."
        " F1 against the expert; count over the expert's count.",
        "",
        "| Tile | Annotators' F1 (min–median–max) | Annotators' count ratio (min–max) | Classifier F1 (p ≥ 0.5) | Classifier Σp / expert |",
        "|---|---|---|---|---|",
    ]
    for t, v in h["tiles"].items():
        f = sorted(x["f1"] for k, x in v.items() if k.startswith("annotator"))
        cr = sorted(x["count_ratio"] for k, x in v.items() if k.startswith("annotator"))
        out.append(
            f"| {t} | {f[0]:.2f}–{np.median(f):.2f}–{f[-1]:.2f} | {cr[0]:.2f}–{cr[-1]:.2f} |"
            f" {v['classifier, p >= 0.5']['f1']:.2f} | {v['classifier, sum of p']['count_ratio']:.2f} |"
        )
    out += [
        "",
        "On K and L the classifier agrees with the expert as well as the median annotator; on D it"
        " equals the weakest annotator and on F it falls below all six. It undercounts on every tile,"
        " where single annotators scatter both ways: their counts differ by almost a factor of three"
        " on tile D."
        " Figure: `docs/figures/ctx_vs_annotators.png`.",
    ]
    return out


def browser_section() -> list[str]:
    return [
        "The Analyze page runs a JavaScript port of the detector, the candidate features and the"
        " classifier. `web/test/detect.test.mjs` compares it with the Python package on two synthetic"
        " scenes written by `scripts/make_web_reference.py` (one at the native scale, one needing"
        " upsampling): templates to 1e-9, every detection's centre and diameter to 1e-6, score to 1e-8,"
        " every feature to 1e-7 relative and every probability to 1e-9. Splitting the image into tiles"
        " or among workers gives the same detections. The label and TIFF readers are checked against"
        " the Python script's sun angles and PIL-written files (`web/test/readers.test.mjs`); the ages"
        " against Table 1 (`web/test/chronology.test.mjs`).",
    ]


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


def dtm_label_section() -> list[str]:
    f = DOCS / "validation/hirise_dtm_labels.json"
    if not f.exists():
        return ["Not run yet (`scripts/hirise_labels.py summary`)."]
    r = json.loads(f.read_text())
    out = [
        "| Scene | Terrain | Area (km²) | 40–100 m: crater by DTM (chance) | 100–200 m: crater by DTM"
        " (chance) | DTM craters ≥ 100 m per km² |",
        "|---|---|---|---|---|---|",
    ]
    for name, v in r["scenes"].items():
        b = v["by_diameter"]
        lo, mid, hi = b["40-100 m"], b["100-200 m"], b["200-1000 m"]
        dens = mid["dtm_craters_per_km2"] + hi["dtm_craters_per_km2"]
        out.append(
            f"| {name} | {v['terrain']} | {v['area_km2']} |"
            f" {lo['dtm_crater_fraction']} ({lo['chance_crater_fraction']}) |"
            f" {mid['dtm_crater_fraction']} ({mid['chance_crater_fraction']}) | {dens:.2f} |"
        )
    out += [
        "",
        "Check by eye of DTM-labelled craters (`data/reference/visual_check.csv`; Claude, looking at"
        " the image and the DTM shading side by side; a second look by a geologist is pending):",
        "",
        "| Sample | DTM craters checked | Craters by eye | Cannot tell | Not craters |",
        "|---|---|---|---|---|",
    ]
    for k, v in r["eye_check"].items():
        out.append(
            f"| {k} | {v['dtm_craters_checked']} | {v['craters_by_eye']} | {v['cannot_tell']} |"
            f" {v['not_craters_by_eye']} |"
        )
    c = DOCS / "validation/hirise_classifier.json"
    if c.exists():
        q = json.loads(c.read_text())
        p5 = q["pooled"]["p>=0.5"]
        out += [
            "",
            f"Image classifier trained on the DTM labels ({q['inputs']}), {q['scheme']}: pooled"
            f" precision {p5['precision']}, recall {p5['recall']} at p ≥ 0.5 against the held-out"
            " scene's DTM labels. Since those labels are themselves wrong on brain coral, this"
            " measures how well the image recovers the DTM test, not crater precision.",
        ]
    return out


def people_section() -> list[str]:
    f = DOCS / "validation/hirise_people_check.json"
    if not f.exists():
        return ["No labels by people yet."]
    r = json.loads(f.read_text())
    out = [
        "| Scene | Labelled | Craters | DTM test: precision, recall | Image only: ROC area, top 10 |"
        " Image + DTM: ROC area, top 10 | Measured d/D of the craters (median, 10–90 %) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, v in r["scenes"].items():
        m = v.get("measured_craters", {})
        rng = m.get("depth_over_rim_diameter_range", ["–", "–"])
        out.append(
            f"| {name} | {v['labelled_by_people']} | {v['craters_by_people']} |"
            f" {v['dtm_test_precision']}, {v['dtm_test_recall']} |"
            f" {v['image']['auc']}, {v['image']['precision_top_10']} |"
            f" {v['image+dtm']['auc']}, {v['image+dtm']['precision_top_10']} |"
            f" {m.get('median_depth_over_rim_diameter', '–')} ({rng[0]}–{rng[1]}) |"
        )
    out += ["", "Pooled over the held-out scenes:", ""]
    out += ["| Model | ROC area | Craters in top 50 | Precision, recall at p ≥ 0.3 | at p ≥ 0.5 |"]
    out += ["|---|---|---|---|---|"]
    for name, v in r["pooled"].items():
        a3, a5 = v["p>=0.3"], v["p>=0.5"]
        out.append(
            f"| {name} | {v['auc']} | {v['precision_top_50']} | {a3['precision']}, {a3['recall']} |"
            f" {a5['precision']}, {a5['recall']} |"
        )
    return out


def ctx_coral_section() -> list[str]:
    f = DOCS / "validation/ctx_coral_check.json"
    if not f.exists():
        return ["No CTX labels by people yet."]
    r = json.loads(f.read_text())
    q = r["pooled"]
    names = (
        ("catalogue_only", "CTX catalogue only (Francis et al. 2020)"),
        ("first_look_ctx", "First look: CTX, catalogue + people's labels of the other images"),
        ("second_look_browse", "Second look alone: HiRISE browse, people's labels"),
        ("both_looks", "Both looks (log odds added)"),
    )
    out = [
        f"Pooled over {len(r['images'])} images, each scored by models that never saw its labels"
        f" ({q['labelled']} labelled candidates, {q['craters']} craters):",
        "",
        "| Model | ROC area | Craters in top 50 | Top 100 | Precision at 50 % / 80 % / 90 % of craters |",
        "|---|---|---|---|---|",
    ]
    for key, name in names:
        m = q[key]
        out.append(
            f"| {name} | {m['auc']} | {m['craters_in_top_50']:.0%} | {m['craters_in_top_100']:.0%}"
            f" | {m['precision_at_recall_0.5']:.2f} / {m['precision_at_recall_0.8']:.2f}"
            f" / {m['precision_at_recall_0.9']:.2f} |"
        )
    tail = "; ".join(
        f"{k}: {v['craters']} craters among {v['labelled']} labelled"
        for k, v in q["low_probability_tail"].items()
    )
    cal = ", ".join(
        f"{c['p']}: {c['share_craters']:.0%} of {c['labelled']} (mean p {c['mean_p']})"
        for c in q["calibration"]
    )
    out += [
        "",
        "The second look measures the same features in the image's HiRISE browse (about 3.7 m/pixel,"
        " the RDR label's sun), at the place near the registered position (within 20 m or D/5) where"
        " the crater templates correlate best (`recentre`, tested on a synthetic crater moved 16–20 m"
        f" off). It is computed for candidates with a first-look p ≥ {r['floor']} and every labelled one."
        f" Below the threshold: {tail}. Share of craters by combined p: {cal}. The labelled"
        " candidates were chosen by earlier rankings, so these numbers describe the ranking on"
        " the kind of candidate people are shown, not on all candidates.",
    ]
    return out


def ctx_counts_section() -> list[str]:
    f = DOCS / "validation/ctx_coral_counts.json"
    if not f.exists():
        return ["Not run yet (`scripts/ctx_coral.py count`)."]
    r = json.loads(f.read_text())
    c = r["completeness"]
    out = [
        f"Craters people marked on CTX (one per crater, ≥ {r['d_min_m']:.0f} m) on"
        f" {r['area_km2']['brain_coral']} km² of brain coral and {r['area_km2']['around']} km² around"
        f" it (images of the same ground merged into one site: {len(r['sites'])} sites from"
        f" {sum(len(x['images']) for x in r['sites'])} images; summed per image the areas were"
        f" {r['area_km2_summed_over_images']['brain_coral']} and"
        f" {r['area_km2_summed_over_images']['around']} km², a merged site taking its largest"
        " image's area and every crater marked in any of its images, so its density leans high),"
        " in the diameter ranges of Morgan et al. (2025) Table 1 (Ismenius Lacus, which these"
        f" images lie in). {r['graded']} craters graded so far, so only the rows for all craters"
        " compare like with like; for the fresh rows the count below is every marked crater, an"
        " upper limit on the fresh ones.",
        "",
        "| Landform | Population | D (m) | Morgan: n / km², age (Ma) | Brain coral (CTX): n, age (Ma, 16–84 %) | Around: n, age (Ma) |",
        "|---|---|---|---|---|---|",
    ]
    for row in r["rows"]:
        m, bc, ar = row["morgan"], row["brain_coral"], row["around"]
        lo, hi = row["d_range_m"]
        use_graded = r["graded"] > 0 or row["population"] == "all"
        pop = row["population"] if use_graded else row["population"] + " (all marked)"
        bc, ar = (bc, ar) if use_graded else (bc["marked"], ar["marked"])
        out.append(
            f"| {row['landform']} | {pop} | {lo:.0f}–{hi:.0f} | {m['n']} / {m['area_km2']:.0f}"
            f" = {m['density_km2']:.3f}, {m['age_ma']} ± {m['err_ma']} | {bc['n']}"
            f" ({bc['density_km2']:.3f}/km²), {bc['age_ma']:.3g}"
            f" ({bc['age_16_84_ma'][0]:.3g}–{bc['age_16_84_ma'][1]:.3g}) | {ar['n']}, {ar['age_ma']:.3g} |"
        )
    out += [
        "",
        f"Completeness: {c['craters_among_them']} craters among {c['random_candidates_labelled']}"
        " unlabelled candidates drawn at random and labelled since (share under"
        f" {c['share_95_upper']:.2%} at 95 %), so at most"
        f" {c['missed_craters_95_upper']['brain_coral']:.0f} craters are missed among the"
        f" {c['unlabelled_candidates']['brain_coral']} unlabelled candidates on brain coral and"
        f" {c['missed_craters_95_upper']['around']:.0f} around it. Not measured: "
        + c["not_measured"]
        + ".",
    ]
    if r.get("by_latitude"):
        out += [
            "",
            "By latitude, every marked crater (graded or not), sites split at"
            f" {r['by_latitude'][0]['lat_deg'][1]:.0f}° N. The two bands are also two places"
            " (Deuteronilus near 22–25° E, Protonilus near 46–50° E), so latitude and place are not"
            " separated. p: exact binomial chance of a north/south split at least this uneven if both"
            " bands had the same density.",
            "",
            "| Ground | D (m) | South: n / km², age (Ma) | North: n / km², age (Ma) | p |",
            "|---|---|---|---|---|",
        ]
        s_, n_ = r["by_latitude"]
        for name, label in (("brain_coral", "Brain coral"), ("around", "Around")):
            for key in (k for k in s_[name] if k.endswith(" m")):
                a, b = s_[name][key], n_[name][key]
                t = r["band_split_test"].get(f"{name} {key}")
                pv = (
                    "–"
                    if t is None
                    else (
                        "< 0.0001" if t["p_equal_density"] < 1e-4 else f"{t['p_equal_density']:.3g}"
                    )
                )
                out.append(
                    f"| {label} | {key[:-2]} | {a['n']} / {s_[name]['area_km2']}, {a['age_ma']:.3g}"
                    f" ({a['age_16_84_ma'][0]:.3g}–{a['age_16_84_ma'][1]:.3g}) | {b['n']} /"
                    f" {n_[name]['area_km2']}, {b['age_ma']:.3g} ({b['age_16_84_ma'][0]:.3g}–"
                    f"{b['age_16_84_ma'][1]:.3g}) | {pv} |"
                )
        out += [
            "",
            "![](figures/small_craters_latitude.png)",
            "",
            "Per site (figure; `docs/figures/small_craters_latitude.csv`), the 50–105 m craters drop"
            " between 39.8° N and 40.6° N, inside Deuteronilus and in the same labelling round, and stay"
            " low through Protonilus. The climate model's freeze-thaw history (copied from"
            " Mars-Liquid-Water-Climatology, `data/reference/freeze_thaw_history.csv`; Laskar et al."
            " 2004 obliquity, 1° grid) steps from about 0.1 % to 3 % of the last 5 Myr near 40° N. A"
            " candidate link, not a result: the northern sites were labelled in a later round, which a"
            " blind re-check (label set `CTX_recheck`, plan in"
            " `data/reference/ctx_labels/recheck_r1_plan.json`) tests; images nobody has labelled"
            f" ({', '.join(r.get('images_not_labelled', [])) or 'none'}) are left out of every count.",
        ]
    return out


def preprocess_section() -> list[str]:
    f = DOCS / "validation/preprocess_check.json"
    if not f.exists():
        return ["Not run yet (`scripts/preprocess_check.py`)."]
    r = json.loads(f.read_text())
    out = [
        f"`scripts/preprocess_check.py`: {r['labelled']} CTX candidates people labelled"
        f" ({r['craters']} craters, {r['images']} images), each image left out, people's labels"
        " only. A patch is a square of w crater diameters resampled to"
        f" {r['patch_px']} × {r['patch_px']}: plain (min–max), standardized as the rock classifier"
        " does ((x − mean) / (1 + std), Mars-Rock-Detector trainer.py), or standardized and turned"
        " so the sun comes from one side.",
        "",
        "| Inputs | ROC area | Craters in top 50 | Precision at recall 0.5 | at 0.8 |",
        "|---|---|---|---|---|",
    ]
    for k, v in sorted(r["models"].items(), key=lambda kv: -kv[1]["auc"]):
        out.append(
            f"| {k} | {v['auc']:.3f} | {v['craters_in_top_50']:.0%} |"
            f" {v['precision_at_recall_0.5']:.2f} | {v['precision_at_recall_0.8']:.2f} |"
        )
    out += [
        "",
        "Standardized patches of 3–4 diameters, added to the template features, lift the ROC area"
        " and the precision at high recall; the patch at 4 diameters alone beats the template"
        " features. Turning patches to the sun made every model worse: the CTX mosaic's sun"
        " azimuth is estimated per image (`estimate_sun_azimuth`), and a wrong one scrambles the"
        " patches, so this variant is not evidence against aligning to a known sun.",
    ]
    check = ROOT / "docs/validation/ctx_coral_check.json"
    if check.exists():
        first = json.loads(check.read_text())["pooled"]["first_look_ctx"]
        bare = ROOT / "docs/validation/ctx_coral_check_nopatch.json"
        was = json.loads(bare.read_text())["pooled"]["first_look_ctx"] if bare.exists() else None
        out += [
            "",
            "The CTX ranking's first look and the browser's CTX model now take the patch at"
            f" {PATCH_WINDOW:g} diameters ({PATCH_CELLS}×{PATCH_CELLS} cells,"
            " `marscrater.features.patch_features`; the browser's port equals it to 1e-9,"
            " `web/test/patch.test.mjs`). Held out by image,"
            f" the first look now has ROC {first['auc']:.3f} and precision"
            f" {first['precision_at_recall_0.8']:.2f} at 80% recall"
            " (`docs/validation/ctx_coral_check.json`"
            + (
                f"; {was['auc']:.3f} and {was['precision_at_recall_0.8']:.2f} without the patch,"
                " `rank --no-patch`, `ctx_coral_check_nopatch.json`)."
                if was
                else ")."
            ),
        ]
    return out


def limits_section() -> list[str]:
    """Size limits of each image source and the biases they bring to the counts."""
    model = json.loads((ROOT / "web/models/ctx_stage2.json").read_text())
    c = model.get("completeness", {})
    pairs = ", ".join(
        f"{a:.0f}–{b:.0f} px: {r:.1f}"
        for a, b, r in zip(
            c.get("edges_px", [])[:-1], c.get("edges_px", [])[1:], c.get("ratio", []), strict=True
        )
        if b <= 32
    )
    return [
        "| Image | Pixel | Smallest crater counted | Why |",
        "|---|---|---|---|",
        "| CTX mosaics (USGS 2016) | 5 m | 50 m | the detector needs about 10 pixels across a crater |",
        "| HiRISE browse | 3.5–4.5 m | 50 m | the same 10–14 pixels; label sets `BR_<lat>N` |",
        "| HiRISE RED | 0.25–0.5 m | 20 m in the DTM scenes | the HiRISE model is the weakest (section 6b) |",
        "",
        "On the CTX benchmark (Francis et al. 2020, six annotators, held out by tile) the human"
        " count over the classifier's expected count does not fall near the limit"
        f" ({pairs}; pixels across), so the classifier loses no more small craters than large"
        " ones there. That benchmark is one mosaic under one sun. Whether a 10–14 pixel crater is"
        " seen, by the detector or by a person, also depends on the sun's incidence, the image's"
        " contrast and haze, which differ between images and so between places. A difference"
        " seen only at 50–70 m, like the north–south one in 6d, is in the size range most exposed to"
        " this; 70 m and larger craters show none. Craters under 50 m, the ones that would date"
        " the last few Myr, are not counted from CTX at all. Rocks are a separate limit: HiRISE"
        " resolves boulders of about 1 m (4 pixels at 0.25 m), so rock counts say nothing about"
        " smaller clasts.",
    ]


def open_sets_section() -> list[str]:
    f = DOCS / "validation/open_sets_check.json"
    if not f.exists():
        return ["Not run yet (`scripts/open_sets.py evaluate`)."]
    r = json.loads(f.read_text())
    a, t = r["ctx_ablation"], r["resolution_transfer"]
    o = r["open_sets"]
    names = {
        "people_and_catalogue_only": "Catalogue + people (no open set)",
        "with_domars_w1": "+ DoMars16k in the CTX look",
        "with_hirise_landmarks_w1": "+ HiRISE landmarks in the browse look",
        "with_both_w0.2": "+ both, weight 0.2",
        "without_pixel_size_feature": "No open set, without the pixel-size feature",
    }
    out = [
        f"Open sets turned into candidates (`scripts/open_sets.py`): DoMars16k"
        f" {o['domars16k']['candidates']} ({o['domars16k']['craters']} craters; {o['domars16k']['used']}),"
        f" HiRISE landmarks v3.2 {o['hirise_landmarks_v3_2']['candidates']}"
        f" ({o['hirise_landmarks_v3_2']['craters']} craters). Scored on the"
        f" {r['ctx_labels']['labelled']} people's CTX labels ({r['ctx_labels']['craters']} craters,"
        f" {r['ctx_labels']['images']} images), each image held out; {r['note']}.",
        "",
        "| Training | CTX look ROC | Browse look ROC | Both: ROC, top 50, precision at 50 % |",
        "|---|---|---|---|",
    ]
    for k, name in names.items():
        v = a[k]
        b = v["both"]
        out.append(
            f"| {name} | {v['first_look_auc']} | {v['second_look_auc']} | {b['auc']},"
            f" {b['craters_in_top_50']:.0%}, {b['precision_at_recall_0.5']:.2f} |"
        )
    out += [
        "",
        "With 107 craters a ROC area is uncertain by about 0.015, so the open sets help each look"
        " alone a little and leave the combined ranking unchanged; they are not used in the"
        " ranking. The pixel-size feature can be dropped at no cost.",
        "",
        f"Resolution: people's HiRISE labels ({t['hirise_labels']['labelled']},"
        f" {t['hirise_labels']['craters']} craters; pixels"
        f" {', '.join(f'{v} m' for v in sorted(set(t['pixel_m'].values())))}), each scene held out.",
        "",
        "| Trained on | ROC (all features) | ROC (without pixel size) |",
        "|---|---|---|",
    ]
    for k, name in (
        ("trained_on_ctx_only", "CTX only (5–6 m/px)"),
        ("trained_on_ctx_and_other_hirise_scenes", "CTX and the other HiRISE scenes"),
        ("trained_on_other_hirise_scenes", "The other HiRISE scenes only"),
    ):
        out.append(
            f"| {name} | {t['all_features'][k]['auc']} | {t['without_pixel_size_feature'][k]['auc']} |"
        )
    out += [
        "",
        "A CTX-trained model ranks HiRISE candidates better than chance but worse than one trained"
        " on HiRISE, and adding CTX to HiRISE training does not help: the image features are"
        " scale-free, but brain coral looks different at 1 m than at 5 m. Each resolution keeps"
        " its own model.",
        "",
        "Topography (figure `docs/figures/model_comparison.png`): on HiRISE the stereo DTM lifts"
        " the ROC area from 0.78 to 0.82 and the top 50 from 26 % to 44 % craters"
        " (`hirise_labels.py rank`). On CTX, MESA's 18 m DEM adds nothing: alone it ranks at"
        " chance and with the two looks the area falls slightly (section 6c's JSON,"
        " `mesa_alone`, `both_looks_and_mesa`). Labelled craters ≥ 150 m find their deepest point in MESA 20–90 m (one 200 m)"
        " from their CTX position with bowls only 1–2 % of D deep there, so the DEM is"
        " registered but too smooth for these craters.",
    ]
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
        "### 5a. Counts corrected for completeness",
        "",
        *completeness_section(),
        "",
        "### 5b. Matching an expert: the classifier beside six annotators",
        "",
        *humans_section(),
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
        "The bowl test is a weak test of precision on brain coral terrain: its cells are closed"
        " depressions of crater size, and the detector's circles sit on them rather than at random."
        " A direct look disagrees with it: on a 2 × 2 km crop of ESP_016287_2205 the template stage"
        " gives 204 circles of score ≥ 0.5 (17 of them ≥ 100 m), where the crater densities of"
        " Morgan et al. (2025) Table 1 predict 0 to 2 craters ≥ 100 m; most circles are cells and"
        " mounds. The CTX-trained classifier keeps 5 of 622 candidates there: it does not carry over"
        " from 12.5 m/pixel CTX to 2 m/pixel HiRISE. Figure: `docs/figures/hirise_example.png`."
        " Counting on HiRISE needs HiRISE labels (the Analyze page's review tool writes them).",
        "",
        "### 6a. Labels from stereo topography, eight scenes",
        "",
        "`marscrater.topography` reads each candidate's circle in the DTM along 16 radial lines: a"
        " crater has a rim raised above both its floor and the ground outside on ≥ 75 % of them, or"
        " (a crater whose rim has diffused away) a closed circular bowl of its size. Tested first on"
        " synthetic rimmed and diffused craters, slopes, troughs and brain coral relief"
        " (`tests/test_topography.py`). Chance: the same test at random places with the same sizes."
        " Scenes: `scripts/fetch_hirise.py` (HiRISE PDS); candidates and labels:"
        " `scripts/hirise_labels.py candidates`, then `summary`.",
        "",
        *dtm_label_section(),
        "",
        "The DTM test beats chance by a factor of 5 to 50, but a look at its craters shows that on"
        " dense brain coral the cells round a candidate make a rim of their own: below 100 m it is"
        " not a crater test there, and above 100 m it is good on smooth ground and poor on brain"
        " coral. The densities above are therefore upper limits. Labels by people are the way on:"
        " the Analyze page's Label HiRISE tab shows 1,140 candidates of these eight scenes ≥ 80 m"
        " (DTM verdict hidden), and `hirise_labels.py train --labels` retrains on them.",
        "",
        "### 6b. Against labels by people",
        "",
        "Labels made in the Label HiRISE tab (`data/reference/hirise_labels/`; candidates ≥ 80 m,"
        " DTM verdict hidden; round 1 random with half of them DTM craters, later rounds most likely"
        " first plus a random fifth). Two models, trained on people's labels only: image features"
        " alone (for images without a DTM) and image + DTM (`marscrater.topography`: morphometry,"
        " the azimuthal-mean profile and its spread, measured depth, all divided by D). Each scene"
        " is scored by models trained on the other scenes: `scripts/hirise_labels.py rank --labels`."
        " Measured d/D: rim crest to floor over the fitted rim diameter (`measure_crater`, within 5 %"
        " on analytic craters, `tests/test_topography.py`).",
        "",
        *people_section(),
        "",
        'The DTM test called none of the craters people found "not" (round 2 showed its "not"'
        " candidates only in the random fifth, so that is a weak test), but it calls more than half of"
        ' them "unsure" (25 of 43; recall of its "crater" 0.24 to 1.0 by scene), and most'
        " of what it calls a crater is not one: it is at best a pre-filter, not a count. The DTM inputs raise the model's precision well"
        " above the image alone; both still miss most craters at a usable threshold, so neither"
        " gives counts yet. The labelled candidates were partly chosen by earlier models, so they"
        " are not a random sample of the scenes.",
        "",
        "### 6c. CTX on brain coral: Deuteronilus and Protonilus Mensae",
        "",
        "The USGS block-adjusted CTX mosaics of the exploration zones (about 5 m/pixel) read by"
        " HTTP range (`scripts/ctx_mosaic.py`). Brain coral: the Brain Coral Network's vetted tiles"
        " in 84 HiRISE images, moved onto CTX by registering each image's map-projected browse to"
        " the mosaic (`scripts/ctx_coral.py register`: masked normalized cross-correlation at 10 m;"
        " shifts of 350–650 m, mostly north; 58 images registered with a distinct peak). Candidates"
        " ≥ 50 m inside the brain coral (one tile in from its edge) and from one tile to 1 km"
        " outside it; 15 images hold 120 km² of brain coral and 278 km² around it. Labels: the"
        " Label tab's CTX sets (`data/reference/ctx_labels/`), the CTX mosaic beside the"
        " registered HiRISE browse; the first set was 80 % most likely and 20 % random, the count"
        " set every candidate the ranking could not rule out plus 15 random ones per image.",
        "",
        *ctx_coral_section(),
        "",
        "### 6d. Crater counts on brain coral from CTX, against Morgan et al. (2025)",
        "",
        *ctx_counts_section(),
        "",
        "### 6e. Open datasets, topography and resolution",
        "",
        *open_sets_section(),
        "",
        "### 6f. What the images can show: size limits and observational bias",
        "",
        *limits_section(),
        "",
        "### 6g. The rock classifier's patch preprocessing in the crater classifier",
        "",
        *preprocess_section(),
        "",
        "## 7. Degradation (image-based d/D) on synthetic craters",
        "",
        *synthetic_depth(),
        "",
        "## 8. Browser port",
        "",
        *browser_section(),
        "",
        "## Not validated",
        "",
        "- The grade boundaries (fresh ≥ 75 % and heavy < 50 % of the fresh 1:5 depth) follow the"
        " wording of Morgan et al. (2025) but have not been compared with their hand grades (not public).",
        "- No automatic count has been compared with a hand count on HiRISE images of brain coral"
        " terrain: the CTX catalogue covers 50 m to km craters at 12.5 m/pixel on other terrain."
        " On HiRISE brain coral neither stage is usable for counts yet (section 6); the DTM test"
        " is not a crater test on brain coral below 100 m (section 6a).",
        "- The completeness correction is measured on CTX at 12.5 m/pixel; the Analyze page applies it"
        " by diameter in pixels to other images, which assumes completeness depends on resolution only.",
        "- CTX tiles have no illumination metadata: each tile's sun azimuth is fitted to the marked"
        " craters and the incidence assumed to be 55°.",
        "- DTM d/D below about 30 m rests on few DTM posts (1–2 m spacing) and is biased shallow.",
        "- Model ages from automatic counts have not been checked against a published age of the same area."
        " The CTX counts of section 6d are people's counts on candidates the classifier proposed, over"
        " 120 km² (Morgan et al. counted 6602 km² on HiRISE), and are not graded yet.",
        "- No HiRISE age yet. On a 4 Ma surface the production function expects 0.04 craters ≥ 50 m"
        " and 0.0014 ≥ 150 m per km², so one scene's 15–40 km² of brain coral holds about one"
        " crater ≥ 50 m; an age needs counts pooled over many scenes (Morgan et al. 2025: 158"
        " images, 6602 km²). `scripts/hirise_labels.py count` (people's labels, brain coral masks)"
        " is ready for that and marks a scene whose candidates are not all labelled.",
        "- Image-based d/D is checked on two DTM scenes only, nearly all of whose craters are heavily"
        " degraded; fresh craters are too few there to test the fresh grade.",
        "",
    ]
    (DOCS / "VALIDATION.md").write_text("\n".join(lines))
    print(f"wrote {DOCS / 'VALIDATION.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
