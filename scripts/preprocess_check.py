"""Does the rock classifier's patch preprocessing help the crater classifier, and at what window?

The rock classifier (Mars-Rock-Detector, trainer.py) classifies the raw pixels of a patch after
subtracting the patch mean and dividing by 1 + its standard deviation. Here each CTX candidate
people labelled gets such a patch: a square of ``w`` crater diameters around it, resampled to
16 x 16, plain (min-max) or standardized, optionally turned so the sun always comes from the
same side. Gradient-boosted models on (a) the package's 43 template features, (b) the patch
alone, (c) both, are scored leaving one image out (people's labels only, no catalogue).
Writes docs/validation/preprocess_check.json.

    python scripts/preprocess_check.py --windows 1.5 2 3 4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ctx_coral import CACHE, label_value, open_mosaic, square_window  # noqa: E402

PATCH = 16


def ctx_image(obs: str, reg: dict, mosaics: dict) -> tuple[np.ndarray, float]:
    """The CTX window of ``obs`` exactly as ``ctx_coral.scene_candidates`` built it (the
    candidates' rows and columns refer to it)."""
    label = (CACHE / obs / "RED.LBL").read_text(errors="replace")
    lat = [float(label_value(label, k)) for k in ("MINIMUM_LATITUDE", "MAXIMUM_LATITUDE")]
    lon = [float(label_value(label, k)) for k in ("WESTERNMOST_LONGITUDE", "EASTERNMOST_LONGITUDE")]
    k_lat = 180 / np.pi / 3396190.0
    dlat = reg["shift_north_m"] * k_lat
    dlon = reg["shift_east_m"] * k_lat / np.cos(np.radians(np.mean(lat)))
    m = mosaics.setdefault(reg["mosaic"], open_mosaic(reg["mosaic"]))
    img, px, _, _ = square_window(m, (lat[0] + dlat, lat[1] + dlat), (lon[0] + dlon, lon[1] + dlon))
    return img, px


def patch(
    img: np.ndarray, px: float, row: float, col: float, d: float, w: float, sun_az: float | None
) -> np.ndarray:
    """A 16 x 16 patch of side ``w`` diameters, turned (if ``sun_az``) so the sun is up."""
    from scipy import ndimage

    side = w * d / px
    t = np.linspace(-0.5, 0.5, PATCH) * side * (1 - 1 / PATCH)
    yy, xx = np.meshgrid(t, t, indexing="ij")
    if sun_az is not None:
        a = np.radians(sun_az)  # rotate sampling so the sun direction maps to "up"
        yy, xx = yy * np.cos(a) - xx * np.sin(a), yy * np.sin(a) + xx * np.cos(a)
    # Average over the pixels a patch cell covers before sampling (no aliasing).
    sm = ndimage.uniform_filter(img.astype(float), size=max(1, int(side / PATCH)))
    return ndimage.map_coordinates(sm, [row + yy, col + xx], order=1, mode="nearest")


def standardize(p: np.ndarray) -> np.ndarray:
    return (p - p.mean()) / (1.0 + p.std())


def minmax(p: np.ndarray) -> np.ndarray:
    return (p - p.min()) / max(float(np.ptp(p)), 1e-9)


def leave_one_out(groups: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingClassifier

    p = np.zeros(len(y))
    for g in np.unique(groups):
        k = groups == g
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=10,
            l2_regularization=1.0,
            random_state=0,
        )
        p[k] = clf.fit(x[~k], y[~k]).predict_proba(x[k])[:, 1]
    return p


def main(argv: list[str] | None = None) -> int:
    from ctx_coral import ranking_report
    from hirise_labels import human_labels

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--windows", type=float, nargs="+", default=[1.5, 2.0, 3.0, 4.0])
    ap.add_argument(
        "--kinds",
        nargs="+",
        default=["plain", "std", "std_sun"],
        choices=["plain", "std", "std_sun"],
    )
    ap.add_argument("--out", type=Path, default=Path("docs/validation/preprocess_check.json"))
    args = ap.parse_args(argv)
    if any(not 1.0 <= w <= 8.0 for w in args.windows):
        sys.exit("--windows must lie between 1 and 8 diameters")
    human = human_labels(sorted(Path("data/reference/ctx_labels").glob("*.csv")))
    shifts = json.loads((CACHE / "shifts.json").read_text())
    mosaics: dict = {}
    feats, groups, ys, raw = (
        [],
        [],
        [],
        {w: {"plain": [], "std": [], "std_sun": []} for w in args.windows},
    )
    for f in sorted(CACHE.glob("*/candidates.npz")):
        obs = f.parent.name
        lab = {
            int(k.split(":")[1]): v
            for k, v in human.items()
            if k.startswith(f"CTX-{obs}:") and v >= 0
        }
        if not lab:
            continue
        z = dict(np.load(f))
        img, px = ctx_image(obs, shifts[obs], mosaics)
        sun = float(z["sun_azimuth_deg"])
        for i, v in sorted(lab.items()):
            r, c, d = float(z["row"][i]), float(z["col"][i]), float(z["diameter_m"][i])
            feats.append(z["features"][i])
            groups.append(obs)
            ys.append(v)
            for w in args.windows:
                p0 = patch(img, px, r, c, d, w, None)
                raw[w]["plain"].append(minmax(p0).ravel())
                raw[w]["std"].append(standardize(p0).ravel())
                raw[w]["std_sun"].append(standardize(patch(img, px, r, c, d, w, sun)).ravel())
        print(f"{obs}: {len(lab)} labelled", flush=True)
    g, y, x0 = np.array(groups), np.array(ys), np.array(feats)
    report = {
        "scheme": "people's CTX labels only, each image left out; HistGradientBoosting",
        "labelled": int(len(y)),
        "craters": int(y.sum()),
        "images": int(len(np.unique(g))),
        "patch_px": PATCH,
        "models": {"template_features": ranking_report(leave_one_out(g, x0, y), y)},
    }
    for w in args.windows:
        for kind in args.kinds:
            xp = np.array(raw[w][kind])
            report["models"][f"patch_{kind}_w{w:g}"] = ranking_report(leave_one_out(g, xp, y), y)
            report["models"][f"features+patch_{kind}_w{w:g}"] = ranking_report(
                leave_one_out(g, np.hstack([x0, xp]), y), y
            )
        print(f"window {w:g} D done", flush=True)
    args.out.write_text(json.dumps(report, indent=1))
    best = sorted(report["models"].items(), key=lambda kv: -kv[1]["auc"])[:8]
    for k, v in best:
        print(k, v["auc"], v["craters_in_top_50"], v["precision_at_recall_0.5"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
