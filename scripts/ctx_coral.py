"""Brain coral on the USGS CTX mosaics: register HiRISE images to CTX, then count craters there.

    python scripts/ctx_coral.py register ESP_016287_2205 [more observations]

``register`` reads the observation's map-projected RED browse (HiRISE EXTRAS, about 4 m/pixel)
and its RDR label, resamples the browse onto the CTX mosaic's grid over the browse's footprint
plus a margin, and finds the shift that best aligns the two (masked normalized cross-correlation,
Padfield 2012, on 10 m pixels with the regional brightness removed). The brain coral tiles of the
Brain Coral Network (/mnt/project-files/brain-coral-masks/tiles.csv.gz) come from the same RDR
labels, so the same shift moves them onto CTX. Shifts go to data/cache/ctx_coral/shifts.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ctx_mosaic import TiledTiff, open_mosaic  # noqa: E402
from hirise_dtm_check import label_value  # noqa: E402

PDS = "https://hirise-pds.lpl.arizona.edu/PDS"
CACHE = Path("data/cache/ctx_coral")
MOSAIC_EXTENTS = {  # east longitude, latitude (deg), read from the GeoTIFF headers
    "Deuteronilus1_2": ((19.41, 25.77), (37.23, 42.83)),
    "Protonilus": ((45.79, 50.42), (40.40, 43.94)),
}


def _orbit_dir(obs: str) -> str:
    lo = int(obs.split("_")[1]) // 100 * 100
    return f"ORB_{lo:06d}_{lo + 99:06d}"


def _fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as r:
            dest.write_bytes(r.read())
    return dest


class RdrMap:
    """Pixel <-> planetocentric lat / east lon of a HiRISE equirectangular RDR (PDS3 label),
    for an image ``factor`` times smaller than the RDR (a browse)."""

    def __init__(self, label: str, factor: float = 1.0) -> None:
        if label_value(label, "MAP_PROJECTION_TYPE") != "EQUIRECTANGULAR":
            raise ValueError("only equirectangular RDRs (latitudes below 65°)")
        self.r = float(label_value(label, "A_AXIS_RADIUS")) * 1e3
        self.lat_c = np.radians(float(label_value(label, "CENTER_LATITUDE")))
        self.lon_c = float(label_value(label, "CENTER_LONGITUDE"))
        self.scale = float(label_value(label, "MAP_SCALE")) * factor
        self.loff = float(label_value(label, "LINE_PROJECTION_OFFSET")) / factor
        self.soff = float(label_value(label, "SAMPLE_PROJECTION_OFFSET")) / factor

    def latlon(self, row, col):
        """Pixel centres at integer (row, col), 0-based; the label's offsets count from 1."""
        x = (np.asarray(col) + 1 - self.soff) * self.scale
        y = (self.loff - np.asarray(row) - 1) * self.scale
        lat = np.degrees(y / self.r)
        lon = (self.lon_c + np.degrees(x / (self.r * np.cos(self.lat_c)))) % 360
        return lat, lon

    def pixel(self, lat, lon):
        dlon = (np.asarray(lon) - self.lon_c + 180) % 360 - 180
        x = np.radians(dlon) * self.r * np.cos(self.lat_c)
        y = np.radians(np.asarray(lat)) * self.r
        return self.loff - y / self.scale - 1, x / self.scale + self.soff - 1


def _box(a: np.ndarray, half: int) -> np.ndarray:
    c = np.cumsum(np.cumsum(np.pad(a, ((half + 1, half), (half + 1, half))), 0), 1)
    k = 2 * half + 1
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def masked_ncc(fixed, fmask, moving, mmask, max_shift: int):
    """Masked normalized cross-correlation (Padfield 2012) of ``moving`` against ``fixed``
    (same shape) for integer shifts up to ``max_shift``: NCC[dy, dx] compares
    fixed[y + dy, x + dx] with moving[y, x], where both masks hold."""
    from numpy.fft import irfft2, rfft2

    shape = [int(2 ** np.ceil(np.log2(n + max_shift + 1))) for n in fixed.shape]
    f = np.where(fmask, fixed, 0.0)
    m = np.where(mmask, moving, 0.0)
    fm, mm = fmask.astype(float), mmask.astype(float)

    def xc(a, b):  # sum_y a[y + s] b[y]
        return irfft2(rfft2(a, shape) * np.conj(rfft2(b, shape)), shape)

    n = xc(fm, mm)
    sf, sm = xc(f, mm), xc(fm, m)
    sff, smm = xc(f * f, mm), xc(fm, m * m)
    sfm = xc(f, m)
    with np.errstate(invalid="ignore", divide="ignore"):
        num = sfm - sf * sm / n
        den = np.sqrt(np.maximum(sff - sf**2 / n, 0) * np.maximum(smm - sm**2 / n, 0))
        ncc = np.where((n > 0.25 * min(fm.sum(), mm.sum())) & (den > 0), num / den, -1.0)
    s = np.arange(-max_shift, max_shift + 1)
    return ncc[np.ix_(s % shape[0], s % shape[1])]


def register(obs: str, mosaic: TiledTiff, margin_m: float = 1500.0, step_m: float = 10.0) -> dict:
    from PIL import Image

    orb = _orbit_dir(obs)
    phase = obs.split("_")[0]
    lbl = _fetch(f"{PDS}/RDR/{phase}/{orb}/{obs}/{obs}_RED.LBL", CACHE / obs / "RED.LBL")
    jpg = _fetch(
        f"{PDS}/EXTRAS/RDR/{phase}/{orb}/{obs}/{obs}_RED.abrowse.jpg", CACHE / obs / "abrowse.jpg"
    )
    label = lbl.read_text(errors="replace")
    browse = np.asarray(Image.open(jpg).convert("L"), dtype=float)
    factor = float(label_value(label, "LINE_SAMPLES")) / browse.shape[1]
    rmap = RdrMap(label, factor)
    lat = [float(label_value(label, k)) for k in ("MINIMUM_LATITUDE", "MAXIMUM_LATITUDE")]
    lon = [float(label_value(label, k)) for k in ("WESTERNMOST_LONGITUDE", "EASTERNMOST_LONGITUDE")]
    east_m, north_m = mosaic.metres_per_px(np.mean(lat))
    dlat = margin_m / north_m * mosaic.deg_per_px[1]
    dlon = margin_m / east_m * mosaic.deg_per_px[0]
    ctx, (r0, c0) = mosaic.window((lat[0] - dlat, lat[1] + dlat), (lon[0] - dlon, lon[1] + dlon))
    if not ctx.any():
        raise ValueError(f"{obs}: no CTX data under the image")
    # Both images on a grid of step_m pixels in the mosaic's frame.
    k = max(1, int(round(step_m / north_m)))
    rows = r0 + np.arange(0, ctx.shape[0] - k + 1, k) + (k - 1) / 2
    cols = c0 + np.arange(0, ctx.shape[1] - k + 1, k) + (k - 1) / 2
    ny, nx = rows.size, cols.size
    fixed = ctx[: ny * k, : nx * k].reshape(ny, k, nx, k).mean(axis=(1, 3))
    fmask = ctx[: ny * k, : nx * k].reshape(ny, k, nx, k).min(axis=(1, 3)) > 0
    la, lo = mosaic.latlon(rows[:, None] + 0.5, cols[None, :] + 0.5)
    br, bc = rmap.pixel(la, lo)
    from marscrater.render import _sample

    inside = (br >= 0) & (bc >= 0) & (br <= browse.shape[0] - 1) & (bc <= browse.shape[1] - 1)
    moving = _sample(
        browse, np.clip(br, 0, browse.shape[0] - 1), np.clip(bc, 0, browse.shape[1] - 1)
    )
    mmask = inside & (moving > 2)
    # Remove the regional brightness (albedo, mosaic seams) on a 300 m scale.
    for img, msk in ((fixed, fmask), (moving, mmask)):
        h = int(round(150 / step_m))
        num, den = _box(np.where(msk, img, 0.0), h), _box(msk.astype(float), h)
        img -= np.where(den > 0, num / np.maximum(den, 1), 0)
    max_shift = int(np.ceil(margin_m / step_m))
    ncc = masked_ncc(fixed, fmask, moving, mmask, max_shift)
    i, j = np.unravel_index(np.argmax(ncc), ncc.shape)
    dy, dx = i - max_shift, j - max_shift
    peak = float(ncc[i, j])
    # Second best peak more than 100 m away: how distinct the alignment is.
    yy, xx = np.mgrid[: ncc.shape[0], : ncc.shape[1]]
    far = np.hypot(yy - i, xx - j) * step_m > 100
    second = float(ncc[far].max())
    # A tile placed by the RDR label at (lat, lon) lies on CTX at (lat, lon) moved by the shift.
    shift_north_m, shift_east_m = -dy * k * north_m, dx * k * east_m
    return {
        "observation": obs,
        "shift_north_m": round(shift_north_m, 1),
        "shift_east_m": round(shift_east_m, 1),
        "ncc": round(peak, 3),
        "second_peak": round(second, 3),
        "pixel_m": round(step_m, 1),
        "good": bool(peak > 0.3 and peak - second > 0.05),
    }


def cmd_register(args: argparse.Namespace) -> None:
    import pandas as pd

    out_path = CACHE / "shifts.json"
    done = json.loads(out_path.read_text()) if out_path.exists() else {}
    obs = list(args.observations)
    if args.all:
        tiles = pd.read_csv(args.tiles)
        for name, ((lo0, lo1), (la0, la1)) in MOSAIC_EXTENTS.items():
            k = tiles.lon_east.between(lo0, lo1) & tiles.lat.between(la0, la1)
            k &= tiles.status.isin(["vetted_yes", "vetted_maybe", "flagged"])
            obs += [(o, name) for o in sorted(tiles[k].image.unique())]
    mosaics: dict[str, TiledTiff] = {}
    for item in obs:
        o, name = item if isinstance(item, tuple) else (item, args.mosaic)
        if o in done and not args.redo:
            continue
        m = mosaics.setdefault(name, open_mosaic(name))
        try:
            r = register(o, m)
        except Exception as err:  # noqa: BLE001 - one bad image must not stop the batch
            r = {"observation": o, "error": str(err), "good": False}
        r["mosaic"] = name
        done[o] = r
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(done, indent=1))
        print(json.dumps(r), flush=True)


def square_window(mosaic: TiledTiff, lat: tuple[float, float], lon: tuple[float, float]):
    """CTX between two latitudes and longitudes resampled to square pixels (the mosaic's pixels
    are square in degrees, so narrower east-west by cos(latitude)), with a function giving the
    latitude and longitude of a (row, col) of the result."""
    from marscrater.render import _sample

    img, (r0, c0) = mosaic.window(lat, lon)
    lat_mid = float(np.mean(lat))
    east_m, north_m = mosaic.metres_per_px(lat_mid)
    ny = img.shape[0]
    nx = int(img.shape[1] * east_m / north_m)
    rows = np.arange(ny, dtype=float)
    cols = np.arange(nx) * north_m / east_m
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    sq = _sample(img.astype(float), rr, np.minimum(cc, img.shape[1] - 1))
    sq[_sample((img == 0).astype(float), rr, np.minimum(cc, img.shape[1] - 1)) > 0] = 0

    def latlon(row, col):
        return mosaic.latlon(
            r0 + np.asarray(row) + 0.5, c0 + np.asarray(col) * north_m / east_m + 0.5
        )

    def pixel(la, lo):
        r, c = mosaic.pixel(la, lo)
        return r - r0 - 0.5, (c - c0 - 0.5) * east_m / north_m

    return sq, north_m, latlon, pixel


def scene_candidates(obs: str, reg: dict, tiles, mosaic: TiledTiff, d_min: float) -> dict:
    from marscrater.detect import detect_craters, estimate_sun_azimuth
    from marscrater.features import candidate_features
    from marscrater.render import Sun

    label = (CACHE / obs / "RED.LBL").read_text(errors="replace")
    lat = [float(label_value(label, k)) for k in ("MINIMUM_LATITUDE", "MAXIMUM_LATITUDE")]
    lon = [float(label_value(label, k)) for k in ("WESTERNMOST_LONGITUDE", "EASTERNMOST_LONGITUDE")]
    dn, de = reg["shift_north_m"], reg["shift_east_m"]
    k_lat = 180 / np.pi / 3396190.0
    dlat, dlon = dn * k_lat, de * k_lat / np.cos(np.radians(np.mean(lat)))
    img, px, latlon, pixel = square_window(
        mosaic, (lat[0] + dlat, lat[1] + dlat), (lon[0] + dlon, lon[1] + dlon)
    )
    # Footprint: where the shifted browse has data.
    from PIL import Image

    from marscrater.render import _sample

    browse = np.asarray(Image.open(CACHE / obs / "abrowse.jpg").convert("L"), dtype=float)
    rmap = RdrMap(label, float(label_value(label, "LINE_SAMPLES")) / browse.shape[1])
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]]
    la, lo = latlon(yy, xx)
    br, bc = rmap.pixel(la - dlat, lo - dlon)
    ok = (br >= 0) & (bc >= 0) & (br <= browse.shape[0] - 1) & (bc <= browse.shape[1] - 1)
    foot = ok & (
        _sample(browse, np.clip(br, 0, browse.shape[0] - 1), np.clip(bc, 0, browse.shape[1] - 1))
        > 2
    )
    foot &= img > 0
    # Brain coral tiles of this image (vetted yes), moved by the registration.
    t = tiles[(tiles.image == obs) & (tiles.status == "vetted_yes")]
    coral = np.zeros(img.shape, bool)
    for la_t, lo_t, size in zip(t.lat, t.lon_east, t.tile_m, strict=True):
        r, c = pixel(la_t + dlat, lo_t + dlon)
        h = size / 2 / px
        coral[
            max(0, int(r - h)) : max(0, int(np.ceil(r + h))),
            max(0, int(c - h)) : max(0, int(np.ceil(c + h))),
        ] = True
    tile_px = int(np.ceil((t.tile_m.max() if len(t) else 128.0) / px))
    inside = _erode_px(coral, tile_px) & foot
    # Outside: the ground around the brain coral, from one tile to 1 km beyond its edge.
    ring_px = int(np.ceil(1000.0 / px))
    outside = ~_dilate_px(coral, tile_px) & _dilate_px(coral, ring_px) & foot
    if not (inside.any() or outside.any()):
        raise ValueError(f"{obs}: no brain coral inside the footprint after registration")
    # Detect only in the bounding box of the two regions, with 1 km of context.
    use = _dilate_px(inside | outside, ring_px // 4)
    ys, xs = np.nonzero(use)
    y0, y1 = max(0, ys.min() - ring_px), min(img.shape[0], ys.max() + ring_px)
    x0, x1 = max(0, xs.min() - ring_px), min(img.shape[1], xs.max() + ring_px)
    sub = img[y0:y1, x0:x1]
    valid = foot[y0:y1, x0:x1]
    az = estimate_sun_azimuth(np.where(valid, sub, np.median(sub[valid])), px, d_min_m=d_min)
    sun = Sun(55.0, az)
    dets = detect_craters(
        sub,
        px,
        sun,
        d_min_m=d_min,
        d_max_m=1000.0,
        threshold=0.2,
        valid=valid & use[y0:y1, x0:x1],
        snr_min=3.0,
        nms_ratio=1.2,
    )
    feats = [candidate_features(sub, px, sun, d) for d in dets]
    dets = [type(d)(d.row + y0, d.col + x0, d.diameter_m, d.score, d.snr) for d in dets]
    rows = np.array([d.row for d in dets])
    cols = np.array([d.col for d in dets])
    region = np.full(len(dets), -1)
    if len(dets):
        ri, ci = rows.astype(int), cols.astype(int)
        region[inside[ri, ci]] = 1
        region[outside[ri, ci]] = 0
    lat_d, lon_d = latlon(rows, cols) if len(dets) else (np.zeros(0), np.zeros(0))
    out = {
        "row": rows,
        "col": cols,
        "lat": lat_d,
        "lon": lon_d,
        "diameter_m": np.array([d.diameter_m for d in dets]),
        "score": np.array([d.score for d in dets]),
        "snr": np.array([d.snr for d in dets]),
        "features": np.array(feats),
        "region": region,
        "pixel_m": px,
        "sun_azimuth_deg": az,
        "area_inside_km2": inside.sum() * (px / 1e3) ** 2,
        "area_outside_km2": outside.sum() * (px / 1e3) ** 2,
    }
    np.savez(CACHE / obs / "candidates.npz", **out)
    return {
        "observation": obs,
        "candidates": len(dets),
        "inside": int(np.sum(region == 1)),
        "outside": int(np.sum(region == 0)),
        "area_inside_km2": round(float(out["area_inside_km2"]), 2),
        "area_outside_km2": round(float(out["area_outside_km2"]), 2),
        "sun_azimuth_deg": az,
    }


def _erode_px(a: np.ndarray, n: int) -> np.ndarray:
    """Erosion by a square of half-width n pixels (summed-area table)."""
    c = _box(a.astype(float), n)
    return c >= (2 * n + 1) ** 2 - 0.5


def _dilate_px(a: np.ndarray, n: int) -> np.ndarray:
    return _box(a.astype(float), n) > 0.5


def cmd_candidates(args: argparse.Namespace) -> None:
    import pandas as pd

    if args.d_min <= 0:
        sys.exit("--d-min must be positive")
    shifts = json.loads((CACHE / "shifts.json").read_text())
    tiles = pd.read_csv(args.tiles)
    mosaics: dict[str, TiledTiff] = {}
    for obs, reg in shifts.items():
        if not reg.get("good") or (args.observations and obs not in args.observations):
            continue
        done = CACHE / obs / "candidates.npz"
        skip = CACHE / obs / "skipped.txt"
        if (done.exists() or skip.exists()) and not args.redo:
            continue
        m = mosaics.setdefault(reg["mosaic"], open_mosaic(reg["mosaic"]))
        try:
            print(json.dumps(scene_candidates(obs, reg, tiles, m, args.d_min)), flush=True)
        except ValueError as err:
            skip.write_text(str(err))
            print(f"skipped: {err}", flush=True)


def cmd_rank(args: argparse.Namespace) -> None:
    """Crater probability of every CTX candidate. Training: all twelve tiles of the CTX crater
    catalogue (Francis et al. 2020; scripts/ctx_benchmark.py) plus people's labels on brain coral
    (weight 5). An image with labels is scored by a model that left that image's labels out, and
    those scores are checked against the labels (docs/validation/ctx_coral_check.json)."""
    from hirise_labels import _auc, human_labels
    from sklearn.ensemble import HistGradientBoostingClassifier

    train = sorted(Path("data/cache/ctx_candidates").glob("*.npz"))
    if not train:
        sys.exit("no CTX training candidates: run scripts/ctx_benchmark.py candidates first")
    x0, y0 = [], []
    for f in train:
        with np.load(f) as z:
            x0.append(z["features"])
            y0.append((z["match_clustered"] >= 0).astype(int))
    x0, y0 = np.concatenate(x0), np.concatenate(y0)
    human = human_labels(args.labels) if args.labels else {}
    scenes = {}
    for f in sorted(CACHE.glob("*/candidates.npz")):
        with np.load(f) as z:
            scenes[f.parent.name] = {k: z[k] for k in ("features", "diameter_m", "region")}
    people: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key, lab in human.items():
        if not key.startswith("CTX-") or lab < 0:
            continue
        obs, i = key[4:].split(":")
        if obs in scenes:
            people.setdefault(obs, ([], []))
            people[obs][0].append(int(i))
            people[obs][1].append(lab)
    people = {o: (np.array(i), np.array(y)) for o, (i, y) in people.items()}

    def model(leave_out: str | None):
        xs, ys, ws = [x0], [y0], [np.ones(len(y0))]
        for o, (idx, y) in people.items():
            if o != leave_out:
                xs.append(scenes[o]["features"][idx])
                ys.append(y)
                ws.append(np.full(len(y), 5.0))
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
        return clf.fit(np.concatenate(xs), np.concatenate(ys), sample_weight=np.concatenate(ws))

    full = model(None)
    report: dict = {
        "scheme": "each labelled image scored by a model without its labels",
        "images": {},
    }
    pooled_p, pooled_y, pooled_f = [], [], []
    for obs, sc in scenes.items():
        clf = model(obs) if obs in people else full
        p = clf.predict_proba(sc["features"])[:, 1] if len(sc["features"]) else np.zeros(0)
        np.save(CACHE / obs / "p.npy", p)
        if obs in people:
            idx, y = people[obs]
            # The Francis-only model too, for comparison.
            pooled_p.append(p[idx])
            pooled_y.append(y)
            report["images"][obs] = {
                "labelled": int(len(y)),
                "craters": int(y.sum()),
                "auc": round(_auc(p[idx], y), 3) if 0 < y.sum() < len(y) else None,
            }
    if people:
        clf_f = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
        clf_f.fit(x0, y0)
        for obs in scenes:  # the same order as pooled_p and pooled_y
            if obs in people:
                idx = people[obs][0]
                pooled_f.append(clf_f.predict_proba(scenes[obs]["features"][idx])[:, 1])
        p, y, pf = np.concatenate(pooled_p), np.concatenate(pooled_y), np.concatenate(pooled_f)
        o = np.argsort(-p)
        tail = {}
        for t in (0.05, 0.1, 0.2):
            k = p < t
            tail[f"p<{t}"] = {"labelled": int(k.sum()), "craters": int(y[k].sum())}
        report["pooled"] = {
            "labelled": int(len(y)),
            "craters": int(y.sum()),
            "auc_catalogue_only": round(_auc(pf, y), 3),
            "auc_catalogue_and_people": round(_auc(p, y), 3),
            "craters_in_top_50": round(float(y[o[:50]].mean()), 3),
            "low_probability_tail": tail,
        }
        out = Path("docs/validation/ctx_coral_check.json")
        out.write_text(json.dumps(report, indent=1))
        print(json.dumps(report["pooled"], indent=1))


def cmd_chips(args: argparse.Namespace) -> None:
    """Label set: chips of CTX candidates inside and around brain coral (CTX | HiRISE browse,
    registered), most likely first plus a random fifth, deduplicated by probability."""
    from hirise_labels import CHIP, SPRITE_COLS, _resize, dedupe, human_labels
    from PIL import Image

    if args.n < 1 or args.d_min <= 0 or args.tail < 0:
        sys.exit("need --n >= 1, --d-min > 0 and --tail >= 0")
    if args.threshold is not None and not 0 < args.threshold < 1:
        sys.exit("--threshold must be in (0, 1)")
    shifts = json.loads((CACHE / "shifts.json").read_text())
    done = human_labels(args.labels) if args.labels else {}
    rng = np.random.default_rng(args.seed)
    mosaics: dict[str, TiledTiff] = {}
    chips, items = [], []
    for f in sorted(CACHE.glob("*/candidates.npz")):
        obs = f.parent.name
        z = dict(np.load(f))
        if not (f.with_name("p.npy")).exists() or not len(z["row"]):
            continue
        p = np.load(f.with_name("p.npy"))
        big = np.flatnonzero((z["diameter_m"] >= args.d_min) & (z["region"] >= 0))
        if not big.size:
            continue
        keep = big[dedupe(z["row"][big], z["col"][big], z["diameter_m"][big], p[big])]
        keep = np.array([i for i in keep if f"CTX-{obs}:{i}" not in done], dtype=int)
        order = keep[np.argsort(-p[keep])]
        if args.threshold is not None:
            # A count set: every candidate the model cannot rule out, and a random sample of the
            # rest to measure how many craters lie below the threshold.
            top, tail = order[p[order] >= args.threshold], order[p[order] < args.threshold]
            extra = rng.choice(tail, size=min(args.tail, tail.size), replace=False)
            pick = np.concatenate([top, extra])
        else:
            n_top = int(round(args.n * 0.8))
            tail = order[n_top:]
            extra = rng.choice(tail, size=min(args.n - n_top, tail.size), replace=False)
            pick = np.concatenate([order[:n_top], extra])
        pick = pick[np.argsort(-p[pick])]
        reg = shifts[obs]
        m = mosaics.setdefault(reg["mosaic"], open_mosaic(reg["mosaic"]))
        label = (CACHE / obs / "RED.LBL").read_text(errors="replace")
        browse = np.asarray(Image.open(CACHE / obs / "abrowse.jpg").convert("L"), dtype=float)
        rmap = RdrMap(label, float(label_value(label, "LINE_SAMPLES")) / browse.shape[1])
        k_lat = 180 / np.pi / 3396190.0
        for i in pick:
            la, lo, d = float(z["lat"][i]), float(z["lon"][i]), float(z["diameter_m"][i])
            half = 1.6 * d * k_lat
            win, px, latlon, _ = square_window(
                m,
                (la - half, la + half),
                (lo - half / np.cos(np.radians(la)), lo + half / np.cos(np.radians(la))),
            )
            if win.size == 0 or (win == 0).mean() > 0.05:
                continue
            yy, xx = np.mgrid[: win.shape[0], : win.shape[1]]
            wl, wo = latlon(yy, xx)
            dlat = reg["shift_north_m"] * k_lat
            dlon = reg["shift_east_m"] * k_lat / np.cos(np.radians(la))
            br, bc = rmap.pixel(wl - dlat, wo - dlon)
            from marscrater.render import _sample

            hb = _sample(
                browse, np.clip(br, 0, browse.shape[0] - 1), np.clip(bc, 0, browse.shape[1] - 1)
            )
            panels = []
            for a in (win.astype(float), hb):
                a = _resize(a, CHIP)
                lo_, hi_ = np.percentile(a, [1, 99])
                panels.append(np.clip((a - lo_) / max(hi_ - lo_, 1e-9), 0, 1))
            chips.append((np.hstack(panels) * 255).astype(np.uint8))
            items.append(
                {
                    "id": f"CTX-{obs}:{int(i)}",
                    "row": round(float(z["row"][i]), 1),
                    "col": round(float(z["col"][i]), 1),
                    "diameter_m": round(d, 1),
                    "score": round(float(p[i]), 3),
                    "lat": round(la, 5),
                    "lon": round(lo, 5),
                    "region": "brain coral" if z["region"][i] == 1 else "around",
                }
            )
        print(f"{obs}: {len(pick)} picked", flush=True)
    if not chips:
        sys.exit("no chips")
    order = np.argsort([-it["score"] for it in items])
    chips = [chips[i] for i in order]
    items = [items[i] for i in order]
    nrow = int(np.ceil(len(chips) / SPRITE_COLS))
    sheet = np.zeros((nrow * CHIP, SPRITE_COLS * 2 * CHIP), np.uint8)
    for k, ch in enumerate(chips):
        r, c = divmod(k, SPRITE_COLS)
        sheet[r * CHIP : (r + 1) * CHIP, c * 2 * CHIP : (c + 1) * 2 * CHIP] = ch
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    stem = "CTX_count" if args.threshold is not None else "CTX_Deuteronilus_Protonilus"
    Image.fromarray(sheet).save(out / f"{stem}.jpg", quality=75)
    meta = {
        "scene": "CTX mosaics, Deuteronilus and Protonilus",
        "terrain": "CTX (left) and the HiRISE browse (right), brain coral and the ground around it",
        "lat_deg": None,
        "lon_deg": None,
        "dtm": "",
        "chip_px": CHIP,
        "crop_over_diameter": 3.2,
        "columns": SPRITE_COLS,
        "items": items,
        "order": "most likely craters first",
        "set": (
            f"CTX count set: every candidate ≥ {args.d_min:.0f} m with p ≥ {args.threshold}"
            f" and {args.tail} below per image"
            if args.threshold is not None
            else f"CTX, candidates ≥ {args.d_min:.0f} m in and around brain coral"
        ),
        "threshold": args.threshold,
        "file": stem,
    }
    (out / f"{stem}.json").write_text(json.dumps(meta))
    index = json.loads((out / "index.json").read_text()) if (out / "index.json").exists() else []
    index = [e for e in index if e.get("file") != stem]
    index.insert(
        0, {k: meta[k] for k in ("scene", "terrain", "lat_deg", "lon_deg", "dtm", "set", "file")}
    )
    index[0]["n"] = len(items)
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"{stem}: {len(items)} chips")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register")
    r.add_argument("observations", nargs="*")
    r.add_argument("--mosaic", default="Deuteronilus1_2", choices=sorted(MOSAIC_EXTENTS))
    r.add_argument("--all", action="store_true", help="every observation with tiles in a mosaic")
    r.add_argument(
        "--tiles", type=Path, default=Path("/mnt/project-files/brain-coral-masks/tiles.csv.gz")
    )
    r.add_argument("--redo", action="store_true")
    r.set_defaults(func=cmd_register)
    c = sub.add_parser("candidates")
    c.add_argument("observations", nargs="*")
    c.add_argument("--d-min", type=float, default=50.0)
    c.add_argument(
        "--tiles", type=Path, default=Path("/mnt/project-files/brain-coral-masks/tiles.csv.gz")
    )
    c.add_argument("--redo", action="store_true")
    c.set_defaults(func=cmd_candidates)
    rk = sub.add_parser("rank")
    rk.add_argument("--labels", type=Path, nargs="*", help="label CSVs (CTX- ids are used)")
    rk.set_defaults(func=cmd_rank)
    ch = sub.add_parser("chips")
    ch.add_argument("--n", type=int, default=60, help="chips per image")
    ch.add_argument("--d-min", type=float, default=50.0)
    ch.add_argument("--seed", type=int, default=0)
    ch.add_argument("--labels", type=Path, nargs="*")
    ch.add_argument("--threshold", type=float, help="count set: every candidate with p >= this")
    ch.add_argument("--tail", type=int, default=15, help="count set: random candidates below")
    ch.add_argument("--out", type=Path, default=Path("web/labelsets/hirise"))
    ch.set_defaults(func=cmd_chips)
    args = ap.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
