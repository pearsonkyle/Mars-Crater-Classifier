"""Crater candidates on the HiRISE browse images of every brain coral observation, as label sets
spread over latitude.

The CTX mosaics used by ``ctx_coral.py`` cover two places (Deuteronilus, Protonilus) and
38.6-42.7 deg N. The annotated browse of each HiRISE RDR (about 3.5-4 m per pixel, in the RDR's
own map projection) covers every observation the brain coral network mapped, 34-47 deg N, and
the network's tiles fall on it by the label alone (no registration). Craters of 50 m are
12-14 browse pixels across, about what CTX gives at 5 m; smaller ones are not counted here.

    python scripts/browse_survey.py candidates --workers 4
    python scripts/browse_survey.py rank --labels data/reference/ctx_labels/*.csv
    python scripts/browse_survey.py chips

Candidates are scored by the browse model of ``ctx_coral.py rank`` (browse features of the CTX
candidates people labelled; held out by image, ROC area in docs/validation/ctx_coral_check.json,
"second_look_browse"). HiRISE images: NASA/JPL/University of Arizona (public domain).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ctx_coral import (  # noqa: E402
    CACHE as CTX_CACHE,
)
from ctx_coral import (  # noqa: E402
    PDS,
    RdrMap,
    _dilate_px,
    _erode_px,
    _fetch,
    _orbit_dir,
)
from hirise_dtm_check import label_value, read_sun  # noqa: E402

CACHE = Path("data/cache/browse_survey")
TILES = Path("/mnt/project-files/brain-coral-masks/tiles.csv.gz")
LAT_BINS = np.arange(34.0, 48.0, 1.0)  # 1 deg bands, 34-47 N


def footprint(browse: np.ndarray, edge_px: int = 8) -> np.ndarray:
    """Pixels of the image itself in an annotated browse: the largest bright region (the black
    border's captions and scale bar are separate, small regions), trimmed by ``edge_px``."""
    from scipy import ndimage

    if edge_px < 0:
        raise ValueError("edge_px must be >= 0")
    lab, n = ndimage.label(browse > 2)
    if n == 0:
        return np.zeros(browse.shape, bool)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    keep = lab == int(np.argmax(sizes))
    keep = ndimage.binary_fill_holes(keep)
    return _erode_px(keep, edge_px) if edge_px else keep


def tile_mask(shape: tuple[int, int], rmap: RdrMap, lats, lons, sizes_m) -> np.ndarray:
    """Brain coral tiles (centre latitude, east longitude, side in metres) on an image whose
    pixels ``rmap`` maps."""
    m = np.zeros(shape, bool)
    for la, lo, size in zip(lats, lons, sizes_m, strict=True):
        r, c = rmap.pixel(la, lo)
        h = size / 2 / rmap.scale
        r0, r1 = int(round(float(r) - h + 0.5)), int(round(float(r) + h + 0.5))
        c0, c1 = int(round(float(c) - h + 0.5)), int(round(float(c) + h + 0.5))
        m[max(0, r0) : max(0, r1), max(0, c0) : max(0, c1)] = True
    return m


def fetch(obs: str) -> tuple[Path, Path]:
    """The RDR label and annotated browse of ``obs`` (copied from the CTX survey's cache when
    it has them)."""
    out = CACHE / obs
    out.mkdir(parents=True, exist_ok=True)
    for name in ("RED.LBL", "abrowse.jpg"):
        if not (out / name).exists() and (CTX_CACHE / obs / name).exists():
            shutil.copy(CTX_CACHE / obs / name, out / name)
    orb, phase = _orbit_dir(obs), obs.split("_")[0]
    lbl = _fetch(f"{PDS}/RDR/{phase}/{orb}/{obs}/{obs}_RED.LBL", out / "RED.LBL")
    jpg = _fetch(f"{PDS}/EXTRAS/RDR/{phase}/{orb}/{obs}/{obs}_RED.abrowse.jpg", out / "abrowse.jpg")
    return lbl, jpg


def scene(obs: str, tiles: list[tuple[float, float, float]], d_min: float) -> dict:
    """Detect crater candidates in and around brain coral on one browse; cache candidates.npz."""
    from PIL import Image

    from marscrater.detect import detect_craters
    from marscrater.features import candidate_features

    lbl, jpg = fetch(obs)
    label = lbl.read_text(errors="replace")
    browse = np.asarray(Image.open(jpg).convert("L"), dtype=float)
    factor = float(label_value(label, "LINE_SAMPLES")) / browse.shape[1]
    rmap = RdrMap(label, factor)
    px = rmap.scale
    sun = read_sun(lbl)
    foot = footprint(browse, edge_px=int(np.ceil(100.0 / px)))
    la, lo, size = (np.array(v) for v in zip(*tiles, strict=True))
    coral = tile_mask(browse.shape, rmap, la, lo, size)
    tile_px = int(np.ceil(size.max() / px))
    inside = _erode_px(coral, tile_px) & foot
    ring_px = int(np.ceil(1000.0 / px))
    outside = ~_dilate_px(coral, tile_px) & _dilate_px(coral, ring_px) & foot
    if not (inside.any() or outside.any()):
        raise ValueError(f"{obs}: no brain coral inside the footprint")
    use = _dilate_px(inside | outside, ring_px // 4) & foot
    fill = np.where(foot, browse, np.median(browse[foot]))
    dets = detect_craters(
        fill,
        px,
        sun,
        d_min_m=d_min,
        d_max_m=1000.0,
        threshold=0.2,
        valid=use,
        snr_min=3.0,
        nms_ratio=1.2,
    )
    rows = np.array([d.row for d in dets])
    cols = np.array([d.col for d in dets])
    region = np.full(len(dets), -1)
    if len(dets):
        ri, ci = rows.astype(int), cols.astype(int)
        region[inside[ri, ci]] = 1
        region[outside[ri, ci]] = 0
    lat_d, lon_d = rmap.latlon(rows, cols) if len(dets) else (np.zeros(0), np.zeros(0))
    out = {
        "row": rows,
        "col": cols,
        "lat": lat_d,
        "lon": lon_d,
        "diameter_m": np.array([d.diameter_m for d in dets]),
        "score": np.array([d.score for d in dets]),
        "snr": np.array([d.snr for d in dets]),
        "features": np.array([candidate_features(fill, px, sun, d) for d in dets]),
        "region": region,
        "pixel_m": px,
        "sun_azimuth_deg": sun.azimuth_deg,
        "incidence_deg": sun.incidence_deg,
        "area_inside_km2": inside.sum() * (px / 1e3) ** 2,
        "area_outside_km2": outside.sum() * (px / 1e3) ** 2,
    }
    np.savez(CACHE / obs / "candidates.npz", **out)
    return {
        "observation": obs,
        "lat": round(float(np.median(la)), 2),
        "candidates": len(dets),
        "inside": int(np.sum(region == 1)),
        "outside": int(np.sum(region == 0)),
        "area_inside_km2": round(float(out["area_inside_km2"]), 2),
        "area_outside_km2": round(float(out["area_outside_km2"]), 2),
        "pixel_m": round(px, 2),
    }


def _scene_job(item):
    obs, tiles, d_min = item
    try:
        return scene(obs, tiles, d_min)
    except Exception as err:  # noqa: BLE001 - one bad image must not stop the batch
        return {"observation": obs, "error": str(err)}


def coral_tiles(path: Path) -> dict[str, list[tuple[float, float, float]]]:
    import pandas as pd

    t = pd.read_csv(path)
    t = t[(t.status == "vetted_yes") & (t.lat > 0)]
    return {o: list(zip(g.lat, g.lon_east, g.tile_m, strict=True)) for o, g in t.groupby("image")}


def cmd_candidates(args: argparse.Namespace) -> None:
    if args.d_min <= 0 or args.workers < 1:
        sys.exit("--d-min must be positive and --workers at least 1")
    tiles = coral_tiles(args.tiles)
    jobs = [
        (o, t, args.d_min)
        for o, t in sorted(tiles.items())
        if args.redo or not (CACHE / o / "candidates.npz").exists()
    ]
    log = CACHE / "candidates.jsonl"
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool, log.open("a") as fh:
        for r in pool.map(_scene_job, jobs):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(json.dumps(r), flush=True)


def browse_model():
    """The browse look of ``ctx_coral.py rank`` refitted on every labelled CTX candidate: its
    browse features (re-centred, browse.npz) against people's labels."""
    from hirise_labels import human_labels
    from sklearn.ensemble import HistGradientBoostingClassifier

    human = human_labels(sorted(Path("data/reference/ctx_labels").glob("*.csv")))
    xs, ys = [], []
    for f in sorted(CTX_CACHE.glob("*/browse.npz")):
        o = f.parent.name
        with np.load(f) as z:
            for i, x in zip(z["idx"], z["features"], strict=True):
                v = human.get(f"CTX-{o}:{int(i)}", -9)
                if v >= 0:
                    xs.append(x)
                    ys.append(v)
    clf = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=10,
        l2_regularization=1.0,
        random_state=0,
    )
    return clf.fit(np.array(xs), np.array(ys)), len(ys), int(np.sum(ys))


def cmd_rank(args: argparse.Namespace) -> None:
    clf, n, k = browse_model()
    done = 0
    for f in sorted(CACHE.glob("*/candidates.npz")):
        with np.load(f) as z:
            if not len(z["row"]):
                continue
            np.save(f.with_name("p.npy"), clf.predict_proba(z["features"])[:, 1])
            done += 1
    print(f"browse model on {n} labelled CTX candidates ({k} craters); {done} images scored")


def labelled_positions(human: dict) -> np.ndarray:
    """(lat, lon, diameter_m) of every CTX candidate people labelled."""
    rows = []
    for f in sorted(CTX_CACHE.glob("*/candidates.npz")):
        o = f.parent.name
        idx = [int(k.split(":")[1]) for k in human if k.startswith(f"CTX-{o}:")]
        if idx:
            with np.load(f) as z:
                rows += [(z["lat"][i], z["lon"][i], z["diameter_m"][i]) for i in idx]
    return np.array(rows, dtype=float).reshape(-1, 3)


def already_seen(seen: np.ndarray, lat: float, lon: float, d: float) -> bool:
    """A labelled candidate centred within half the larger diameter of this one."""
    if not len(seen):
        return False
    dy = np.radians(seen[:, 0] - lat)
    dx = np.radians((seen[:, 1] - lon + 180) % 360 - 180) * np.cos(np.radians(lat))
    dist = 3396190.0 * np.hypot(dy, dx)
    return bool(np.any(dist < 0.5 * np.maximum(seen[:, 2], d)))


def cmd_chips(args: argparse.Namespace) -> None:
    """Label sets by latitude band: in each band the most likely craters and a random share of
    the rest, one chip per candidate (browse at 3.2 diameters | three times wider), at most
    ``--per-band``."""
    from hirise_labels import CHIP, SPRITE_COLS, _resize, human_labels
    from PIL import Image

    if args.per_band < 1 or not 0 <= args.random_share < 1 or args.d_min <= 0:
        sys.exit("need --per-band >= 1, 0 <= --random-share < 1, --d-min > 0")
    done = human_labels(args.labels) if args.labels else {}
    seen = labelled_positions(done)
    rng = np.random.default_rng(args.seed)
    pool: dict[int, list] = {}
    for f in sorted(CACHE.glob("*/candidates.npz")):
        if not f.with_name("p.npy").exists():
            continue
        obs = f.parent.name
        z = dict(np.load(f))
        p = np.load(f.with_name("p.npy"))
        keep = np.flatnonzero((z["diameter_m"] >= args.d_min) & (z["region"] >= 0))
        lat = float(np.median(z["lat"])) if len(z["lat"]) else np.nan
        b = int(np.floor(lat))
        for i in keep:
            if f"BR-{obs}:{int(i)}" in done:
                continue
            if already_seen(
                seen, float(z["lat"][i]), float(z["lon"][i]), float(z["diameter_m"][i])
            ):
                continue  # labelled on CTX already
            pool.setdefault(b, []).append((float(p[i]), obs, int(i)))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((out / "index.json").read_text()) if (out / "index.json").exists() else []
    browses: dict[str, tuple] = {}
    for b in sorted(pool):
        cands = sorted(pool[b], reverse=True)
        n_top = int(round(args.per_band * (1 - args.random_share)))
        top, rest = cands[:n_top], cands[n_top:]
        extra = (
            [
                rest[j]
                for j in rng.choice(len(rest), min(len(rest), args.per_band - n_top), replace=False)
            ]
            if rest
            else []
        )
        pick = sorted(top + extra, reverse=True)
        chips, items = [], []
        for p, obs, i in pick:
            if obs not in browses:
                im = np.asarray(Image.open(CACHE / obs / "abrowse.jpg").convert("L"), dtype=float)
                browses[obs] = (im, dict(np.load(CACHE / obs / "candidates.npz")))
            im, z = browses[obs]
            r, c, d = float(z["row"][i]), float(z["col"][i]), float(z["diameter_m"][i])
            half = int(np.ceil(1.6 * d / float(z["pixel_m"])))
            wide = 3 * half  # the context panel: three times wider
            r0, c0 = int(round(r)) - wide, int(round(c)) - wide
            if r0 < 0 or c0 < 0 or r0 + 2 * wide > im.shape[0] or c0 + 2 * wide > im.shape[1]:
                continue
            ctx = im[r0 : r0 + 2 * wide, c0 : c0 + 2 * wide]
            win = ctx[wide - half : wide + half, wide - half : wide + half]
            if (win <= 2).mean() > 0.05:
                continue
            panels = []
            for a in (_resize(win, CHIP), _resize(ctx, CHIP)):
                lo_, hi_ = np.percentile(a, [1, 99])
                panels.append(np.clip((a - lo_) / max(hi_ - lo_, 1e-9), 0, 1))
            left, right = panels
            chips.append((np.hstack([left, right]) * 255).astype(np.uint8))
            items.append(
                {
                    "id": f"BR-{obs}:{i}",
                    "row": round(r, 1),
                    "col": round(c, 1),
                    "diameter_m": round(d, 1),
                    "score": round(p, 3),
                    "lat": round(float(z["lat"][i]), 5),
                    "lon": round(float(z["lon"][i]), 5),
                    "region": "brain coral" if z["region"][i] == 1 else "around",
                }
            )
        if not chips:
            continue
        nrow = int(np.ceil(len(chips) / SPRITE_COLS))
        sheet = np.zeros((nrow * CHIP, SPRITE_COLS * 2 * CHIP), np.uint8)
        for k, ch in enumerate(chips):
            rr, cc = divmod(k, SPRITE_COLS)
            sheet[rr * CHIP : (rr + 1) * CHIP, cc * 2 * CHIP : (cc + 1) * 2 * CHIP] = ch
        stem = f"BR_{b}N"
        Image.fromarray(sheet).save(out / f"{stem}.jpg", quality=75)
        n_img = len({it["id"].split(":")[0] for it in items})
        meta = {
            "scene": f"HiRISE browse, {b}-{b + 1}° N",
            "terrain": "HiRISE browse at 3.2 diameters (left) and three times wider for context"
            " (right), brain coral and the ground around it",
            "lat_deg": b + 0.5,
            "lon_deg": None,
            "dtm": "",
            "chip_px": CHIP,
            "crop_over_diameter": 3.2,
            "columns": SPRITE_COLS,
            "items": items,
            "order": "most likely craters first",
            "set": f"Browse {b}-{b + 1}° N: {len(items)} candidates ≥ {args.d_min:.0f} m from"
            f" {n_img} images, most likely first with a random {args.random_share:.0%}",
            "file": stem,
        }
        (out / f"{stem}.json").write_text(json.dumps(meta))
        index = [e for e in index if e.get("file") != stem]
        index.append(
            {k: meta[k] for k in ("scene", "terrain", "lat_deg", "lon_deg", "dtm", "set", "file")}
            | {"n": len(items)}
        )
        print(f"{stem}: {len(items)} chips from {n_img} images", flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--d-min", type=float, default=50.0)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--tiles", type=Path, default=TILES)
    c.add_argument("--redo", action="store_true")
    c.set_defaults(func=cmd_candidates)
    r = sub.add_parser("rank")
    r.set_defaults(func=cmd_rank)
    ch = sub.add_parser("chips")
    ch.add_argument("--labels", type=Path, nargs="*")
    ch.add_argument("--per-band", type=int, default=60)
    ch.add_argument("--random-share", type=float, default=0.25)
    ch.add_argument("--d-min", type=float, default=50.0)
    ch.add_argument("--seed", type=int, default=0)
    ch.add_argument("--out", type=Path, default=Path("web/labelsets/hirise"))
    ch.set_defaults(func=cmd_chips)
    args = ap.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
