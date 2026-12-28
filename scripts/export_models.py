"""Write the classifiers the browser applies (web/models/) and their manifest (index.json).

- ctx_image: CTX image features; the CTX crater catalogue (Francis et al. 2020) and people's
  CTX labels on brain coral (weight 5), as the first look of `ctx_coral.py rank`.
- hirise_image: HiRISE image features; people's HiRISE labels (`hirise_labels.py rank`).
- hirise_image_dtm: the same plus the stereo DTM's morphometry, profile and measured depth / D.

The manifest gives each model its pixel range and whether it needs a DEM, and the held-out
scores of the same models on people's labels (docs/validation/*_scores.csv), so the page can say
how good the model it picked is. MESA's DEM gave no gain on CTX (VALIDATION.md 6e): there is no
CTX model with topography.

    python scripts/export_models.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = Path("web/models")
SPLIT_M = 3.0  # pixel scale between HiRISE (0.25-2 m) and CTX (5-6 m) models


def _fit(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(
        x, y, sample_weight=w
    )


def _held_out(path: Path, column: str) -> dict | None:
    from ctx_coral import ranking_report

    if not path.exists():
        return None
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    y = np.array([int(r["label"]) for r in rows])
    p = np.array([float(r[column]) if r[column] else 0.0 for r in rows])
    return {"labelled": int(len(y)), "craters": int(y.sum()), **ranking_report(p, y)}


def ctx_model() -> tuple[dict, dict]:
    from ctx_benchmark import export_hgb
    from ctx_coral import CACHE, catalogue_patches, scene_patches
    from hirise_labels import human_labels

    from marscrater.features import PATCH_CELLS, PATCH_WINDOW, feature_names, patch_feature_names

    x0, y0 = [], []
    for f in sorted(Path("data/cache/ctx_candidates").glob("*.npz")):
        with np.load(f) as z:
            zz = {k: z[k] for k in z.files}
        x0.append(np.hstack([zz["features"], catalogue_patches(f, zz)]))
        y0.append((zz["match_clustered"] >= 0).astype(int))
    human = human_labels(sorted(Path("data/reference/ctx_labels").glob("*.csv")))
    xp, yp = [], []
    mosaics: dict = {}
    for f in sorted(CACHE.glob("*/candidates.npz")):
        o = f.parent.name
        keys = [k for k, v in human.items() if k.startswith(f"CTX-{o}:") and v >= 0]
        if not keys:
            continue
        with np.load(f) as z:
            zz = {k: z[k] for k in z.files}
        first = np.hstack([zz["features"], scene_patches(o, zz, mosaics)])
        for k in keys:
            xp.append(first[int(k.split(":")[1])])
            yp.append(human[k])
    x = np.concatenate(x0 + [np.array(xp)])
    y = np.concatenate(y0 + [np.array(yp)])
    w = np.r_[np.ones(sum(len(a) for a in y0)), np.full(len(yp), 5.0)]
    model = export_hgb(_fit(x, y, w), feature_names() + patch_feature_names())
    model["patch"] = {"window_diameters": PATCH_WINDOW, "cells": PATCH_CELLS}
    model["trained_on"] = {
        "data": "CTX crater catalogue (Francis et al. 2020) and people's CTX labels on brain coral",
        "candidates": int(len(y)),
        "craters": int(y.sum()),
        "people_labels": int(len(yp)),
    }
    entry = {
        "id": "ctx_image",
        "file": "ctx_image.json",
        "title": "CTX image",
        "pixel_m": [SPLIT_M, 30.0],
        "dem": False,
        "held_out": _held_out(Path("docs/validation/ctx_coral_scores.csv"), "first"),
    }
    return model, entry


def hirise_models() -> list[tuple[dict, dict]]:
    from ctx_benchmark import export_hgb
    from hirise_labels import MORPH, human_labels, inputs, load_scenes, training_labels

    from marscrater.features import feature_names
    from marscrater.topography import profile_feature_names

    scenes = load_scenes()
    human = human_labels(sorted(Path("data/reference/hirise_labels").glob("*.csv")))
    training_labels(scenes, human)
    out = []
    for dtm, mid, title, column in (
        (False, "hirise_image", "HiRISE image", "image"),
        (True, "hirise_image_dtm", "HiRISE image + stereo DTM", "image_dtm"),
    ):
        xs, ys = [], []
        for s in scenes.values():
            k = s["human_idx"]
            k = k[s["y"][k] >= 0]
            if k.size:
                xs.append(inputs(s, dtm)[k])
                ys.append(s["y"][k])
        x, y = np.concatenate(xs), np.concatenate(ys)
        names = feature_names()
        if dtm:
            names += list(MORPH) + profile_feature_names() + ["measured_depth_over_d"]
        model = export_hgb(_fit(x, y), names)
        if len(names) != x.shape[1]:
            sys.exit(f"{mid}: {len(names)} names for {x.shape[1]} inputs")
        model["trained_on"] = {
            "data": "people's HiRISE labels (Label tab)",
            "candidates": int(len(y)),
            "craters": int(y.sum()),
        }
        entry = {
            "id": mid,
            "file": f"{mid}.json",
            "title": title,
            "pixel_m": [0.2, SPLIT_M],
            "dem": dtm,
            "held_out": _held_out(Path("docs/validation/hirise_people_scores.csv"), column),
        }
        out.append((model, entry))
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    for model, entry in [ctx_model(), *hirise_models()]:
        (OUT / entry["file"]).write_text(json.dumps(model))
        entries.append(entry)
        n = model["trained_on"]["candidates"]
        print(f"{entry['id']}: {n} candidates, held out {entry['held_out']}")
    manifest = {
        "rule": "pixel scale picks CTX (>= 3 m) or HiRISE (< 3 m); a DEM picks the model with"
        " topography where there is one",
        "models": entries,
    }
    (OUT / "index.json").write_text(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
