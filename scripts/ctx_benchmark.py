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
        print(t, json.dumps(row), flush=True)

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
    args = ap.parse_args(argv)
    if getattr(args, "workers", 1) < 1:
        sys.exit("--workers must be >= 1")
    if getattr(args, "d_eval", 100.0) <= 0:
        sys.exit("--d-eval must be positive")
    {"candidates": cmd_candidates, "train": cmd_train}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
