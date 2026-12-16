"""Two-stage crater detection benchmarked on the CTX crater catalogue of Francis et al. (2020).

Data: https://github.com/aliFrancis/mars-crater-catalogue (CC BY 4.0): twelve 2000 x 2000 tiles of
the iMars CTX mosaic (12.5 m/pixel, MC-11 East), each crater marked by six annotators and the marks
clustered; four tiles also carry an expert's marks.

    git clone --depth 1 https://github.com/aliFrancis/mars-crater-catalogue data/cache/mcc
    python scripts/ctx_benchmark.py candidates data/cache/mcc --workers 4
    python scripts/ctx_benchmark.py train data/cache/mcc --out docs/validation/ctx

Stage 1 is the template detector at a low threshold (candidates). Stage 2 is a gradient-boosted
classifier on ``marscrater.features``, trained and scored by leaving one tile out at a time, so
every reported number comes from a tile the model never saw.

The mosaic has no illumination metadata. Each tile's sun azimuth is taken as the one at which the
fresh template correlates best with the annotated craters (what a label's SUB_SOLAR_AZIMUTH gives
for a HiRISE or CTX product); the incidence is assumed to be 55 degrees.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from marscrater.chronology import poisson_age
from marscrater.detect import (
    Detection,
    _ncc_window,
    crater_template,
    detect_craters,
    non_max_suppression,
)
from marscrater.evaluate import Circles, match, pr_curve
from marscrater.features import candidate_features, feature_names
from marscrater.render import Sun

PIXEL_M = 12.5
NODATA = -32768
INCIDENCE = 55.0
CACHE = Path("data/cache/ctx_candidates")


def read_boxes(path: Path) -> Circles:
    root = ET.parse(path).getroot()
    b = np.array(
        [
            [float(o.find(f"bndbox/{k}").text) for k in ("xmin", "ymin", "xmax", "ymax")]
            for o in root.iter("object")
        ]
    ).reshape(-1, 4)
    return Circles(
        (b[:, 1] + b[:, 3]) / 2,
        (b[:, 0] + b[:, 2]) / 2,
        ((b[:, 2] - b[:, 0]) + (b[:, 3] - b[:, 1])) / 2 * PIXEL_M,
    )


def read_tile(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(path) as im:
        a = np.asarray(im, dtype=np.float64)
    valid = a != NODATA
    return np.where(valid, a, np.median(a[valid])), valid


def azimuth_from_annotations(img: np.ndarray, ref: Circles, step: float = 15.0) -> float:
    """Sun azimuth whose fresh template correlates best, on average, with the marked craters."""
    keep = (ref.diameter_m >= 150) & (ref.diameter_m <= 1500)
    keep &= ref.diameter_m >= np.sort(ref.diameter_m[keep])[-min(80, int(keep.sum()))]  # 80 largest
    best, best_val = 0.0, -np.inf
    for az in np.arange(0.0, 360.0, step):
        sun = Sun(INCIDENCE, float(az))
        vals = []
        for r, c, d in zip(ref.row[keep], ref.col[keep], ref.diameter_m[keep], strict=True):
            rad = d / 2 / PIXEL_M
            t = crater_template(rad, sun)
            vals.append(_ncc_window(img, t, int(round(r)), int(round(c)), 1).max())
        if vals and np.mean(vals) > best_val:
            best, best_val = float(az), float(np.mean(vals))
    return best


def tile_candidates(args: tuple[Path, str]) -> str:
    catalogue, name = args
    img, valid = read_tile(catalogue / "data" / "tifs" / f"{name}.tif")
    ref = read_boxes(catalogue / "data" / "annotations" / "clustered" / f"{name}.xml")
    az = azimuth_from_annotations(img, ref)
    sun = Sun(INCIDENCE, az)
    dets = detect_craters(
        img,
        PIXEL_M,
        sun,
        d_min_m=70,
        d_max_m=3000,
        threshold=0.2,
        valid=valid,
        snr_min=3.0,
        nms_ratio=1.2,
    )
    feats = np.array([candidate_features(img, PIXEL_M, sun, d) for d in dets])
    det = Circles(
        np.array([d.row for d in dets]),
        np.array([d.col for d in dets]),
        np.array([d.diameter_m for d in dets]),
        np.array([d.score for d in dets]),
    )
    m = match(det, ref, PIXEL_M, one_to_one=False)
    out = {
        "row": det.row,
        "col": det.col,
        "diameter_m": det.diameter_m,
        "score": det.score,
        "features": feats,
        "match_clustered": m,
        "sun_azimuth_deg": az,
        "area_km2": valid.sum() * (PIXEL_M / 1e3) ** 2,
    }
    expert = catalogue / "data" / "annotations" / "expert" / f"{name}.xml"
    if expert.exists():
        out["match_expert"] = match(det, read_boxes(expert), PIXEL_M, one_to_one=False)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / f"{name}.npz", **out)
    return f"{name}: azimuth {az:.0f}, {len(dets)} candidates"


def cmd_candidates(args: argparse.Namespace) -> None:
    tiles = sorted(p.stem for p in (args.catalogue / "data" / "tifs").glob("*.tif"))
    if not tiles:
        sys.exit("no tiles found: clone the catalogue first (see the module docstring)")
    todo = [t for t in tiles if args.redo or not (CACHE / f"{t}.npz").exists()]
    print(f"{len(tiles) - len(todo)} tiles cached, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for msg in pool.map(tile_candidates, [(args.catalogue, t) for t in todo]):
            print(msg, flush=True)


def _counts(d: np.ndarray, w: np.ndarray, lo: float, hi: float) -> float:
    return float(np.sum(w[(d >= lo) & (d < hi)]))


def cmd_train(args: argparse.Namespace) -> None:
    from sklearn.ensemble import HistGradientBoostingClassifier

    tiles = sorted(p.stem for p in CACHE.glob("*.npz"))
    if len(tiles) < 3:
        sys.exit(f"need candidates for at least 3 tiles in {CACHE}")
    data = {t: dict(np.load(CACHE / f"{t}.npz")) for t in tiles}
    args.out.mkdir(parents=True, exist_ok=True)
    d_eval = args.d_eval

    def xy(t: str) -> tuple[np.ndarray, np.ndarray]:
        z = data[t]
        return z["features"], (z["match_clustered"] >= 0).astype(int)

    prob = {}
    for t in tiles:
        train = [u for u in tiles if u != t]
        x = np.concatenate([xy(u)[0] for u in train])
        y = np.concatenate([xy(u)[1] for u in train])
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
        clf.fit(x, y)
        prob[t] = clf.predict_proba(data[t]["features"])[:, 1]

    report: dict = {"tiles": {}, "totals": {}}
    pooled: dict[str, dict[str, list]] = {
        k: {"p": [], "m": [], "s": []} for k in ("clustered", "expert")
    }
    n_ref = {"clustered": 0, "expert": 0}
    loo: dict[str, dict] = {}
    for t in tiles:
        z = data[t]
        # Candidates overlap across scales; keep the most probable of each overlapping group.
        dets = [
            Detection(float(r), float(c), float(dm), float(p), 0.0)
            for r, c, dm, p in zip(z["row"], z["col"], z["diameter_m"], prob[t], strict=True)
        ]
        kept = non_max_suppression(dets)
        key = {(d.row, d.col, d.diameter_m): i for i, d in enumerate(dets)}
        idx = np.array([key[(d.row, d.col, d.diameter_m)] for d in kept], dtype=int)
        cand = Circles(z["row"][idx], z["col"][idx], z["diameter_m"][idx], prob[t][idx])
        p_kept = prob[t][idx]
        d = cand.diameter_m
        row = {"sun_azimuth_deg": float(z["sun_azimuth_deg"]), "candidates": int(d.size)}
        for kind in ("clustered", "expert"):
            path = args.catalogue / "data" / "annotations" / kind / f"{t}.xml"
            if not path.exists():
                continue
            ref = read_boxes(path)
            m = match(cand, ref, PIXEL_M)
            ref_big = ref.diameter_m >= d_eval
            hit = m >= 0
            hit_big = hit & np.isin(m, np.flatnonzero(ref_big))
            counted = hit_big | ((~hit) & (d >= d_eval))
            pooled[kind]["p"] += list(p_kept[counted])
            pooled[kind]["s"] += list(z["score"][idx][counted])
            pooled[kind]["m"] += list(hit_big[counted])
            n_ref[kind] += int(ref_big.sum())
            curve = pr_curve(p_kept[counted], hit_big[counted], int(ref_big.sum()))
            thr, f1 = curve.f1_best()
            p5, r5 = curve.at(0.5)
            row[kind] = {
                "n_ref": int(ref_big.sum()),
                "recall_ceiling": round(float(hit_big.sum() / max(ref_big.sum(), 1)), 3),
                "precision_at_0.5": round(p5, 3),
                "recall_at_0.5": round(r5, 3),
                "best_f1": round(f1, 3),
            }
            if kind == "clustered":
                area = float(z["area_km2"])
                for lo, hi in ((200.0, 1000.0),):
                    n_h = int(np.sum((ref.diameter_m >= lo) & (ref.diameter_m < hi)))
                    n_a = _counts(d, p_kept >= 0.5, lo, hi)
                    n_e = _counts(d, p_kept, lo, hi)
                    row["count_200_1000m"] = {
                        "human": n_h,
                        "auto_p>=0.5": int(n_a),
                        "auto_sum_p": round(n_e, 1),
                    }
                    ages = {}
                    for label, n in (("human", n_h), ("auto_sum_p", int(round(n_e)))):
                        if n > 0:
                            a = poisson_age(n, lo, hi, area)
                            ages[label] = [round(a.median_ma), round(a.lower_ma), round(a.upper_ma)]
                    row["age_200_1000m_ma"] = ages
        report["tiles"][t] = row
        loo[t] = {
            "d": d,
            "p": p_kept,
            "ref_d": read_boxes(
                args.catalogue / "data" / "annotations" / "clustered" / f"{t}.xml"
            ).diameter_m,
            "area": float(z["area_km2"]),
            "row": cand.row,
            "col": cand.col,
        }
        print(t, json.dumps(row), flush=True)

    report["completeness"] = completeness_check(loo)
    np.savez(
        CACHE.parent / "ctx_loo.npz",
        **{f"{t}__{k}": v for t, r in loo.items() for k, v in r.items()},
    )

    for kind in ("clustered", "expert"):
        if not pooled[kind]["p"]:
            continue
        p = np.array(pooled[kind]["p"])
        m = np.array(pooled[kind]["m"])
        curve = pr_curve(p, m, n_ref[kind])
        base = pr_curve(np.array(pooled[kind]["s"]), m, n_ref[kind])
        thr, f1 = curve.f1_best()
        bthr, bf1 = base.f1_best()
        report["totals"][kind] = {
            f"n_ref_d_ge_{d_eval:g}_m": n_ref[kind],
            "stage2_best_f1": round(f1, 3),
            "stage2_best_threshold": round(thr, 3),
            "stage1_only_best_f1": round(bf1, 3),
            "stage2_by_threshold": {
                f"{q:.1f}": dict(
                    zip(("precision", "recall"), (round(v, 3) for v in curve.at(q)), strict=True)
                )
                for q in (0.3, 0.5, 0.7, 0.9)
            },
            "calibration": _calibration(p, m),
        }
        np.savetxt(
            args.out / f"pr_stage2_{kind}.csv",
            np.column_stack([curve.threshold, curve.precision, curve.recall]),
            delimiter=",",
            header="probability,precision,recall",
            comments="",
            fmt="%.4f",
        )
    report["features"] = feature_names()
    report["d_eval_m"] = d_eval
    (args.out / "benchmark.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["totals"], indent=1))


COMPLETENESS_EDGES = 100.0 * 2.0 ** (np.arange(0, 11) / 2)  # 100 m to 3.2 km, sqrt(2) bins


def completeness_correction(
    others: list[dict], edges: np.ndarray = COMPLETENESS_EDGES
) -> np.ndarray:
    """Human count over expected automatic count (sum of probabilities) per diameter bin."""
    h = sum(np.histogram(o["ref_d"], edges)[0] for o in others)
    a = sum(np.histogram(o["d"], edges, weights=o["p"])[0] for o in others)
    return np.where(a > 0, h / np.maximum(a, 1e-9), np.nan)


def corrected_count(
    d: np.ndarray,
    p: np.ndarray,
    ratio: np.ndarray,
    lo: float,
    hi: float,
    edges: np.ndarray = COMPLETENESS_EDGES,
) -> float:
    """Sum of probabilities in each bin times that bin's completeness ratio, over [lo, hi)."""
    a = np.histogram(d, edges, weights=p)[0]
    inside = (edges[:-1] >= lo) & (edges[1:] <= hi)
    return float(np.nansum((a * ratio)[inside]))


def completeness_check(loo: dict[str, dict]) -> dict:
    """Counts corrected by the other tiles' completeness, scored against each tile's human count.

    Leave one tile out twice over: the classifier never saw the tile, and the correction comes from
    the other eleven tiles only.
    """
    out: dict = {"edges_m": [round(float(e), 1) for e in COMPLETENESS_EDGES], "tiles": {}}
    ratios = []
    for lo, hi in ((100.0, 400.0), (200.0, 800.0)):
        key = f"{lo:g}-{hi:g} m"
        rows = {}
        for t, r in loo.items():
            ratio = completeness_correction([o for u, o in loo.items() if u != t])
            n_h = int(np.sum((r["ref_d"] >= lo) & (r["ref_d"] < hi)))
            n_raw = float(np.sum(r["p"][(r["d"] >= lo) & (r["d"] < hi)]))
            n_c = corrected_count(r["d"], r["p"], ratio, lo, hi)
            row = {"human": n_h, "auto_sum_p": round(n_raw, 1), "auto_corrected": round(n_c, 1)}
            if n_h > 0:
                row["corrected_over_human"] = round(n_c / n_h, 3)
                ratios.append((key, n_c / n_h, n_raw / n_h))
                ages = {}
                for label, n in (("human", n_h), ("auto_corrected", int(round(n_c)))):
                    a = poisson_age(n, lo, hi, r["area"])
                    ages[label] = [round(a.median_ma), round(a.lower_ma), round(a.upper_ma)]
                row["age_ma"] = ages
            rows[t] = row
        out["tiles"][key] = rows
        c = np.array([x[1] for x in ratios if x[0] == key])
        raw = np.array([x[2] for x in ratios if x[0] == key])
        out[key] = {
            "median_raw_over_human": round(float(np.median(raw)), 3),
            "median_corrected_over_human": round(float(np.median(c)), 3),
            "scatter_corrected_log10": round(float(np.std(np.log10(c))), 3),
            "range_corrected_over_human": [round(float(c.min()), 3), round(float(c.max()), 3)],
            "tiles": int(c.size),
        }
    return out


def _calibration(p: np.ndarray, m: np.ndarray) -> list[dict]:
    """Fraction of true craters among candidates in bins of predicted probability."""
    edges = np.linspace(0, 1, 6)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        k = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if k.sum():
            out.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "n": int(k.sum()),
                    "true_fraction": round(float(m[k].mean()), 3),
                }
            )
    return out


def export_hgb(clf, names: list[str]) -> dict:
    """A fitted binary HistGradientBoostingClassifier as plain arrays (web/js/core/features.js)."""
    trees = []
    for (pred,) in clf._predictors:
        n = pred.nodes
        trees.append(
            {
                "feature": n["feature_idx"].tolist(),
                "threshold": n["num_threshold"].tolist(),
                "missingLeft": n["missing_go_to_left"].astype(bool).tolist(),
                "left": n["left"].tolist(),
                "right": n["right"].tolist(),
                "leaf": n["is_leaf"].astype(bool).tolist(),
                "value": n["value"].tolist(),
            }
        )
    return {
        "baseline": float(np.ravel(clf._baseline_prediction)[0]),
        "features": names,
        "trees": trees,
    }


def cmd_export(args: argparse.Namespace) -> None:
    """Train stage 2 on every tile and write the model the browser applies."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    tiles = sorted(p.stem for p in CACHE.glob("*.npz"))
    if not tiles:
        sys.exit(f"no candidates in {CACHE}: run the candidates step first")
    data = [dict(np.load(CACHE / f"{t}.npz")) for t in tiles]
    x = np.concatenate([z["features"] for z in data])
    y = np.concatenate([(z["match_clustered"] >= 0).astype(int) for z in data])
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
    clf.fit(x, y)
    model = export_hgb(clf, feature_names())
    model["trained_on"] = {
        "data": "Francis et al. (2020) CTX tiles, clustered annotations",
        "tiles": tiles,
        "pixel_m": PIXEL_M,
        "incidence_deg": INCIDENCE,
        "candidates": int(y.size),
        "craters": int(y.sum()),
    }
    loo_path = CACHE.parent / "ctx_loo.npz"
    if loo_path.exists():
        z = np.load(loo_path)
        loo = {
            t: {k: z[f"{t}__{k}"] for k in ("d", "p", "ref_d")}
            for t in sorted({key.split("__")[0] for key in z.files})
        }
        ratio = completeness_correction(list(loo.values()))
        model["completeness"] = {
            "about": "human count / sum of leave-one-tile-out probabilities per diameter bin,"
            " all tiles;"
            " bins in pixels (diameter / pixel scale)",
            "edges_px": [round(float(e / PIXEL_M), 3) for e in COMPLETENESS_EDGES],
            "ratio": [None if not np.isfinite(r) else round(float(r), 4) for r in ratio],
        }
    else:
        print("no ctx_loo.npz (run train first): the model has no completeness table")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, separators=(",", ":")))
    print(f"wrote {args.out}: {len(model['trees'])} trees, {y.size} candidates")


def _f1_against(det: Circles, ref: Circles, d_eval: float) -> dict:
    """Precision, recall, F1 and count ratio of ``det`` against ``ref`` for D >= d_eval."""
    ref_big = ref.diameter_m >= d_eval
    m = match(det, ref, PIXEL_M)
    hit = (m >= 0) & np.isin(m, np.flatnonzero(ref_big))
    counted = hit | ((m < 0) & (det.diameter_m >= d_eval))
    tp, n_det, n_ref = int(hit.sum()), int(counted.sum()), int(ref_big.sum())
    p = tp / max(n_det, 1)
    r = tp / max(n_ref, 1)
    return {
        "precision": round(p, 3),
        "recall": round(r, 3),
        "f1": round(2 * p * r / max(p + r, 1e-9), 3),
        "count_ratio": round(n_det / max(n_ref, 1), 3),
    }


def cmd_humans(args: argparse.Namespace) -> None:
    """Each of the six annotators against the expert, beside the classifier against the expert.

    Tiles with both raw annotations and an expert's marks (D and F). The classifier's probabilities
    are the leave-one-tile-out ones written by ``train`` (data/cache/ctx_loo.npz).
    """
    loo_path = CACHE.parent / "ctx_loo.npz"
    if not loo_path.exists():
        sys.exit("run the train step first (it writes data/cache/ctx_loo.npz)")
    z = np.load(loo_path)
    ann = args.catalogue / "data" / "annotations"
    out: dict = {"d_eval_m": args.d_eval, "tiles": {}}
    for exp in sorted((ann / "expert").glob("*.xml")):
        t = exp.stem
        raw = sorted((ann / "raw" / t).glob("*.xml")) if (ann / "raw" / t).exists() else []
        if not raw:
            continue
        expert = read_boxes(exp)
        people = {
            f"annotator {i + 1}": _f1_against(read_boxes(f), expert, args.d_eval)
            for i, f in enumerate(raw)
        }
        people["clustered (six annotators)"] = _f1_against(
            read_boxes(ann / "clustered" / f"{t}.xml"), expert, args.d_eval
        )
        d, p = z[f"{t}__d"], z[f"{t}__p"]
        rr, cc = z[f"{t}__row"], z[f"{t}__col"]
        for q in (0.5,):
            k = p >= q
            people[f"classifier, p >= {q}"] = _f1_against(
                Circles(rr[k], cc[k], d[k]), expert, args.d_eval
            )
        # the classifier's expected count: sum of probabilities over the expert's count
        n_exp = float(np.sum(expert.diameter_m >= args.d_eval))
        people["classifier, sum of p"] = {
            "count_ratio": round(float(np.sum(p[d >= args.d_eval])) / max(n_exp, 1), 3)
        }
        out["tiles"][t] = people
        print(t, json.dumps(people))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "humans.json").write_text(json.dumps(out, indent=1))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("candidates", help="stage 1 on every tile, with features and matches")
    a.add_argument("catalogue", type=Path)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--redo", action="store_true", help="run tiles already cached again")
    b = sub.add_parser("train", help="stage 2, leave one tile out")
    b.add_argument("catalogue", type=Path)
    b.add_argument("--out", type=Path, default=Path("docs/validation/ctx"))
    b.add_argument("--d-eval", type=float, default=100.0, help="smallest diameter scored (m)")
    e = sub.add_parser("export", help="train stage 2 on every tile, write the browser's model")
    e.add_argument("--out", type=Path, default=Path("web/models/ctx_stage2.json"))
    h = sub.add_parser("humans", help="each annotator and the classifier against the expert")
    h.add_argument("catalogue", type=Path)
    h.add_argument("--out", type=Path, default=Path("docs/validation/ctx"))
    h.add_argument("--d-eval", type=float, default=100.0, help="smallest diameter scored (m)")
    args = ap.parse_args(argv)
    if getattr(args, "workers", 1) < 1:
        sys.exit("--workers must be >= 1")
    if getattr(args, "d_eval", 100.0) <= 0:
        sys.exit("--d-eval must be positive")
    {"candidates": cmd_candidates, "train": cmd_train, "export": cmd_export, "humans": cmd_humans}[
        args.cmd
    ](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
