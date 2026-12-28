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
    "Erebus_Montes": ((189.92, 194.28), (37.31, 40.69)),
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


def search_radius_m(diameter_m: float) -> float:
    """How far from the registered position the second look searches: the registration's
    residual (about 20 m, docs/VALIDATION.md 6c) or a fifth of the crater, whichever is larger."""
    return max(20.0, 0.2 * diameter_m)


def recentre(image: np.ndarray, pixel_m: float, sun, row: float, col: float, diameter_m: float):
    """Features of a candidate in a second image, at the position near (row, col) where the
    crater templates correlate best: a 5 x 5 grid over the search radius, then two 3 x 3 grids
    at half the step. Returns (features, row, col)."""
    from marscrater.detect import TEMPLATE_DEGRADATION, Detection
    from marscrater.features import candidate_features

    n_t = len(TEMPLATE_DEGRADATION)

    def look(r: float, c: float):
        f = candidate_features(image, pixel_m, sun, Detection(r, c, diameter_m, 0.0, 0.0))
        v = f[:n_t]
        return (float(np.nanmax(v)) if np.isfinite(v).any() else -np.inf), f

    s = search_radius_m(diameter_m) / pixel_m
    best = (-np.inf, None, row, col)
    for step, k in ((s / 2, 2), (s / 4, 1), (s / 8, 1)):
        r0, c0 = (row, col) if best[1] is None else (best[2], best[3])
        for dr in np.arange(-k, k + 1) * step:
            for dc in np.arange(-k, k + 1) * step:
                v, f = look(r0 + dr, c0 + dc)
                if v > best[0]:
                    best = (v, f, r0 + dr, c0 + dc)
    return best[1], best[2], best[3]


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


def second_look(obs: str, z: dict, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Features of candidates ``idx`` of image ``obs`` in its HiRISE browse (about 3.7 m/px, the
    sun of the RDR label), each re-centred within ``search_radius_m``. Cached in browse.npz
    (missing rows are computed and added). Returns (features, offset_m)."""
    from hirise_dtm_check import read_sun
    from PIL import Image

    cache = CACHE / obs / "browse.npz"
    have: dict[int, tuple[np.ndarray, float]] = {}
    if cache.exists():
        with np.load(cache) as c:
            have = {
                int(i): (f, o)
                for i, f, o in zip(c["idx"], c["features"], c["offset_m"], strict=True)
            }
    todo = [int(i) for i in idx if int(i) not in have]
    if todo:
        label = (CACHE / obs / "RED.LBL").read_text(errors="replace")
        browse = np.asarray(Image.open(CACHE / obs / "abrowse.jpg").convert("L"), dtype=float)
        factor = float(label_value(label, "LINE_SAMPLES")) / browse.shape[1]
        rmap = RdrMap(label, factor)
        bpx = float(label_value(label, "MAP_SCALE")) * factor
        sun = read_sun(CACHE / obs / "RED.LBL")
        reg = json.loads((CACHE / "shifts.json").read_text())[obs]
        k_lat = 180 / np.pi / 3396190.0
        for i in todo:
            la = float(z["lat"][i])
            dlat = reg["shift_north_m"] * k_lat
            dlon = reg["shift_east_m"] * k_lat / np.cos(np.radians(la))
            r, c = rmap.pixel(la - dlat, float(z["lon"][i]) - dlon)
            f, r2, c2 = recentre(browse, bpx, sun, float(r), float(c), float(z["diameter_m"][i]))
            have[i] = (f, float(np.hypot(r2 - r, c2 - c) * bpx))
        keys = np.array(sorted(have))
        np.savez(
            cache,
            idx=keys,
            features=np.array([have[k][0] for k in keys]),
            offset_m=np.array([have[k][1] for k in keys]),
        )
    return np.array([have[int(i)][0] for i in idx]), np.array([have[int(i)][1] for i in idx])


def dem_look(obs: str, z: dict, idx: np.ndarray) -> np.ndarray:
    """Topography of candidates ``idx`` of image ``obs`` in MESA, the 18 m global DEM (Mitchell
    et al. 2026; predicted from one CTX image, MOLA and the sun by a network trained on CTX
    stereo DEMs, so it is not independent of the CTX image): ``profile_features`` on the DEM
    resampled to square 18 m posts. Cached in mesa.npz; missing rows are computed and added."""
    from ctx_mosaic import MESA_DEM, MESA_PIXEL_M, FloatCog, mesa_pixel

    from marscrater.render import _sample
    from marscrater.topography import profile_features

    cache = CACHE / obs / "mesa.npz"
    have: dict[int, np.ndarray] = {}
    if cache.exists():
        with np.load(cache) as c:
            have = {int(i): f for i, f in zip(c["idx"], c["features"], strict=True)}
    todo = [int(i) for i in idx if int(i) not in have]
    if todo:
        lat, lon = z["lat"][todo], z["lon"][todo]
        pad = 3.0 * float(np.max(z["diameter_m"][todo])) / MESA_PIXEL_M + 4
        coslat = np.cos(np.radians(float(np.mean(lat))))
        (ra, ca), (rb, cb) = mesa_pixel(lat.max(), lon.min()), mesa_pixel(lat.min(), lon.max())
        r0, r1 = int(ra - pad), int(rb + pad) + 1
        c0, c1 = int(ca - pad / coslat), int(cb + pad / coslat) + 1
        cog = FloatCog(MESA_DEM, cache=Path("data/cache/mesa"))
        dem = cog.read(r0, r1, c0, c1).astype(float)
        # Square posts: columns are 18 m x cos(latitude) apart.
        n_c = int((c1 - c0) * coslat)
        cc = np.arange(n_c) / coslat
        rr = np.arange(r1 - r0, dtype=float)
        sq = _sample(dem, *np.meshgrid(rr, np.clip(cc, 0, dem.shape[1] - 1), indexing="ij"))
        for i, la, lo in zip(todo, lat, lon, strict=True):
            r, c = mesa_pixel(float(la), float(lo))
            have[i] = profile_features(
                sq, MESA_PIXEL_M, r - r0 - 0.5, (c - c0 - 0.5) * coslat, float(z["diameter_m"][i])
            )
        keys = np.array(sorted(have))
        np.savez(cache, idx=keys, features=np.array([have[k] for k in keys]))
    return np.array([have[int(i)] for i in idx])


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def ranking_report(p: np.ndarray, y: np.ndarray) -> dict:
    """ROC area, craters among the first 50 and 100, and precision where the ranking has found
    half, 80% and 90% of the craters."""
    from hirise_labels import _auc

    o = np.argsort(-p)
    found = np.cumsum(y[o])
    prec = {}
    for r in (0.5, 0.8, 0.9):
        k = int(np.searchsorted(found, np.ceil(r * y.sum()))) + 1
        prec[f"precision_at_recall_{r}"] = round(float(y.sum() * r / k), 3) if y.sum() else None
    return {
        "auc": round(_auc(p, y), 3),
        "craters_in_top_50": round(float(y[o[:50]].mean()), 3),
        "craters_in_top_100": round(float(y[o[:100]].mean()), 3),
        **prec,
    }


def ctx_window(obs: str, reg: dict, mosaics: dict) -> tuple[np.ndarray, float]:
    """The CTX window of ``obs`` exactly as ``scene_candidates`` built it (the candidates' rows
    and columns refer to it)."""
    label = (CACHE / obs / "RED.LBL").read_text(errors="replace")
    lat = [float(label_value(label, k)) for k in ("MINIMUM_LATITUDE", "MAXIMUM_LATITUDE")]
    lon = [float(label_value(label, k)) for k in ("WESTERNMOST_LONGITUDE", "EASTERNMOST_LONGITUDE")]
    k_lat = 180 / np.pi / 3396190.0
    dlat = reg["shift_north_m"] * k_lat
    dlon = reg["shift_east_m"] * k_lat / np.cos(np.radians(np.mean(lat)))
    m = mosaics.setdefault(reg["mosaic"], open_mosaic(reg["mosaic"]))
    img, px, _, _ = square_window(m, (lat[0] + dlat, lat[1] + dlat), (lon[0] + dlon, lon[1] + dlon))
    return img.astype(float), px


def _patches(img: np.ndarray, px: float, z: dict) -> np.ndarray:
    from marscrater.detect import Detection
    from marscrater.features import patch_features

    return np.array(
        [
            patch_features(img, px, Detection(float(r), float(c), float(d), 0.0, 0.0))
            for r, c, d in zip(z["row"], z["col"], z["diameter_m"], strict=True)
        ]
    ).reshape(len(z["row"]), -1)


def scene_patches(obs: str, z: dict, mosaics: dict) -> np.ndarray:
    """Standardized patches (marscrater.features.patch_features) of every candidate of a CTX
    survey image; cached in patch.npy."""
    path = CACHE / obs / "patch.npy"
    if path.exists():
        return np.load(path)
    shifts = json.loads((CACHE / "shifts.json").read_text())
    img, px = ctx_window(obs, shifts[obs], mosaics)
    out = _patches(img, px, z)
    np.save(path, out)
    return out


def catalogue_patches(f: Path, z: dict, catalogue: Path = Path("data/cache/mcc")) -> np.ndarray:
    """The same for a tile of the CTX crater catalogue (Francis et al. 2020)."""
    from ctx_benchmark import PIXEL_M, read_tile

    path = f.with_suffix(".patch.npy")
    if path.exists():
        return np.load(path)
    img, _ = read_tile(catalogue / "data" / "tifs" / f"{f.stem}.tif")
    out = _patches(img, PIXEL_M, z)
    np.save(path, out)
    return out


def cmd_rank(args: argparse.Namespace) -> None:
    """Crater probability of every CTX candidate, in two looks.

    First look (CTX): trained on all twelve tiles of the CTX crater catalogue (Francis et al.
    2020; scripts/ctx_benchmark.py) plus people's labels on brain coral (weight 5).
    Second look (HiRISE browse): the same features measured in the image's HiRISE browse,
    re-centred (``recentre``), trained on people's labels only. The two are independent images,
    so their log odds add (less the prior's, counted once). Candidates under ``--floor`` in the
    first look keep it. Every labelled image is scored by models that left its labels out, and
    those scores are checked against the labels (docs/validation/ctx_coral_check.json)."""
    from hirise_labels import human_labels
    from sklearn.ensemble import HistGradientBoostingClassifier

    if not 0 <= args.floor < 1:
        sys.exit("--floor must be in [0, 1)")
    train = sorted(Path("data/cache/ctx_candidates").glob("*.npz"))
    if not train:
        sys.exit("no CTX training candidates: run scripts/ctx_benchmark.py candidates first")
    x0, y0 = [], []
    for f in train:
        with np.load(f) as z:
            zz = {k: z[k] for k in z.files}
        x = zz["features"]
        if args.patch:
            x = np.hstack([x, catalogue_patches(f, zz)])
        x0.append(x)
        y0.append((zz["match_clustered"] >= 0).astype(int))
    x0, y0 = np.concatenate(x0), np.concatenate(y0)
    human = human_labels(args.labels) if args.labels else {}
    scenes = {}
    mosaics: dict = {}
    for f in sorted(CACHE.glob("*/candidates.npz")):
        with np.load(f) as z:
            sc = {k: z[k] for k in z.files}
        if len(sc["row"]):
            sc["first"] = (
                np.hstack([sc["features"], scene_patches(f.parent.name, sc, mosaics)])
                if args.patch
                else sc["features"]
            )
        scenes[f.parent.name] = sc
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

    def first_model(leave_out: str | None):
        xs, ys, ws = [x0], [y0], [np.ones(len(y0))]
        for o, (idx, y) in people.items():
            if o != leave_out:
                xs.append(scenes[o]["first"][idx])
                ys.append(y)
                ws.append(np.full(len(y), 5.0))
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
        return clf.fit(np.concatenate(xs), np.concatenate(ys), sample_weight=np.concatenate(ws))

    full = first_model(None)
    p1 = {}
    for obs, sc in scenes.items():
        clf = first_model(obs) if obs in people else full
        p1[obs] = clf.predict_proba(sc["first"])[:, 1] if len(sc["row"]) else np.zeros(0)

    # Second look: candidates that can enter a count, above the floor or labelled.
    looked: dict[str, np.ndarray] = {}
    x2: dict[str, np.ndarray] = {}
    x3: dict[str, np.ndarray] = {}  # MESA topography (--mesa)
    for obs, sc in scenes.items():
        if not len(sc["row"]):
            continue
        need = (sc["region"] >= 0) & (sc["diameter_m"] >= args.d_min) & (p1[obs] >= args.floor)
        if obs in people:
            need[people[obs][0]] = True
        idx = np.flatnonzero(need)
        if not idx.size:
            continue
        fb, off = second_look(obs, sc, idx)
        looked[obs] = idx
        x2[obs] = np.c_[fb, np.log(sc["diameter_m"][idx]), sc["region"][idx], off]
        if args.mesa:
            x3[obs] = np.c_[
                dem_look(obs, sc, idx), np.log(sc["diameter_m"][idx]), sc["region"][idx]
            ]
        print(f"{obs}: second look at {idx.size}", flush=True)

    def second_model(leave_out: str | None, xx: dict | None = None):
        """People-only model on the features ``xx`` (default: the browse look)."""
        xx = x2 if xx is None else xx
        xs, ys = [], []
        for o, (idx, y) in people.items():
            if o != leave_out and o in looked:
                pos = np.searchsorted(looked[o], idx)
                xs.append(xx[o][pos])
                ys.append(y)
        x, y = np.concatenate(xs), np.concatenate(ys)
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=10,
            l2_regularization=1.0,
            random_state=0,
        )
        return clf.fit(x, y), float(y.mean())

    full2 = second_model(None) if people else None
    full3 = second_model(None, x3) if people and args.mesa else None
    report: dict = {
        "scheme": "each labelled image scored by models without its labels",
        "floor": args.floor,
        "images": {},
    }
    pooled: dict[str, list] = {"first": [], "second": [], "both": [], "y": [], "catalogue": []}
    pooled |= {"mesa": [], "with_mesa": [], "image": [], "idx": []}
    clf_cat = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
    clf_cat.fit(x0, y0)
    for obs, sc in scenes.items():
        p = p1[obs].copy()
        p2 = np.full(len(p), np.nan)
        if full2 is not None and obs in looked:
            clf2, prior = second_model(obs) if obs in people else full2
            p2[looked[obs]] = clf2.predict_proba(x2[obs])[:, 1]
            k = looked[obs]
            p[k] = 1 / (1 + np.exp(-(_logit(p1[obs][k]) + _logit(p2[k]) - _logit(prior))))
        p3 = np.full(len(p), np.nan)
        pm = p.copy()  # the two looks and MESA's topography, with a DEM
        if full3 is not None and obs in looked:
            clf3, prior3 = second_model(obs, x3) if obs in people else full3
            k = looked[obs]
            p3[k] = clf3.predict_proba(x3[obs])[:, 1]
            pm[k] = 1 / (1 + np.exp(-(_logit(p[k]) + _logit(p3[k]) - _logit(prior3))))
        if args.patch:  # --no-patch is the comparison run: it leaves the ranking alone
            np.save(CACHE / obs / "p_ctx.npy", p1[obs])
            np.save(CACHE / obs / "p.npy", p)
        if obs in people:
            idx, y = people[obs]
            pooled["first"].append(p1[obs][idx])
            pooled["second"].append(p2[idx])
            pooled["both"].append(p[idx])
            pooled["mesa"].append(p3[idx])
            pooled["with_mesa"].append(pm[idx])
            pooled["image"].append(np.full(len(idx), obs))
            pooled["idx"].append(idx)
            pooled["y"].append(y)
            pooled["catalogue"].append(clf_cat.predict_proba(sc["first"][idx])[:, 1])
            report["images"][obs] = {"labelled": int(len(y)), "craters": int(y.sum())}
    if people:
        pl = {k: np.concatenate(v) for k, v in pooled.items()}
        y = pl["y"]
        tail = {}
        for t in (0.02, 0.05, 0.1):
            k = pl["both"] < t
            tail[f"p<{t}"] = {"labelled": int(k.sum()), "craters": int(y[k].sum())}
        calib = []
        for lo, hi in ((0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.01)):
            k = (pl["both"] >= lo) & (pl["both"] < hi)
            if k.any():
                calib.append(
                    {
                        "p": f"{lo}-{min(hi, 1)}",
                        "labelled": int(k.sum()),
                        "mean_p": round(float(pl["both"][k].mean()), 3),
                        "share_craters": round(float(y[k].mean()), 3),
                    }
                )
        report["pooled"] = {
            "labelled": int(len(y)),
            "craters": int(y.sum()),
            "catalogue_only": ranking_report(pl["catalogue"], y),
            "first_look_ctx": ranking_report(pl["first"], y),
            "second_look_browse": ranking_report(np.nan_to_num(pl["second"], nan=0.0), y),
            "both_looks": ranking_report(pl["both"], y),
            **(
                {
                    "mesa_alone": ranking_report(np.nan_to_num(pl["mesa"], nan=0.0), y),
                    "both_looks_and_mesa": ranking_report(pl["with_mesa"], y),
                }
                if args.mesa
                else {}
            ),
            "low_probability_tail": tail,
            "calibration": calib,
        }
        name = "ctx_coral_check" if args.patch else "ctx_coral_check_nopatch"
        Path(f"docs/validation/{name}.json").write_text(json.dumps(report, indent=1))
        if not args.patch:
            print(json.dumps(report["pooled"], indent=1))
            return
        # Held-out scores of every labelled candidate, for the comparison figure.
        cols = ["catalogue", "first", "second", "both", "mesa", "with_mesa"]
        with Path("docs/validation/ctx_coral_scores.csv").open("w") as fh:
            fh.write("image,idx,label," + ",".join(cols) + "\n")
            for j in range(len(y)):
                vals = ",".join("" if np.isnan(pl[c][j]) else f"{pl[c][j]:.5f}" for c in cols)
                fh.write(f"{pl['image'][j]},{pl['idx'][j]},{y[j]},{vals}\n")
        print(json.dumps(report["pooled"], indent=1))


def one_per_crater(obs: str, z: dict, p: np.ndarray, human: dict, d_min: float) -> np.ndarray:
    """Candidates >= d_min m in or around brain coral, one per crater: where several overlap,
    a labelled crater wins, then any labelled candidate, then the most likely."""
    from hirise_labels import dedupe

    big = np.flatnonzero((z["diameter_m"] >= d_min) & (z["region"] >= 0))
    if not big.size:
        return big
    lab = np.array([human.get(f"CTX-{obs}:{i}", -9) for i in big])
    key = p[big] + 10.0 * (lab == 1) + 5.0 * (lab >= -1)
    return big[dedupe(z["row"][big], z["col"][big], z["diameter_m"][big], key, float(z["pixel_m"]))]


def upper_rate(k: int, n: int, level: float = 0.95) -> float:
    """One-sided upper bound on a share seen as k of n (Clopper-Pearson), by bisection of the
    binomial tail P(X <= k | n, q) = 1 - level."""
    from math import comb

    if not 0 <= k <= n or n < 1:
        raise ValueError("need 0 <= k <= n and n >= 1")
    if k == n:
        return 1.0

    def tail(q: float) -> float:
        return sum(comb(n, j) * q**j * (1 - q) ** (n - j) for j in range(k + 1))

    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tail(mid) > 1 - level else (lo, mid)
    return (lo + hi) / 2


def morgan_rows(region: str = "Ismenius Lacus") -> list[dict]:
    """Rows of Morgan et al. (2025) Table 1 (data/reference/morgan2025_table1.csv)."""
    import csv

    path = Path("data/reference/morgan2025_table1.csv")
    with path.open() as fh:
        rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    return [r for r in rows if r["region"] == region]


def _age_entry(n: int, lo: float, hi: float, area_km2: float) -> dict:
    from marscrater.chronology import poisson_age

    a = poisson_age(n, lo, hi, area_km2)
    return {
        "n": n,
        "density_km2": round(n / area_km2, 4),
        "age_ma": round(a.median_ma, 2),
        "age_16_84_ma": [round(a.lower_ma, 2), round(a.upper_ma, 2)],
    }


POPULATION = {"fresh": {"fresh"}, "fresh+partial": {"fresh", "moderate"}}
MARS_RADIUS_M = 3396190.0
BAND_RANGES = ((50.0, 105.0), (70.0, 130.0), (130.0, 240.0))
SITE_BINS = ((50.0, 70.0), (70.0, 105.0), (105.0, 150.0), (150.0, 300.0), (50.0, 105.0))


def group_sites(boxes: dict[str, tuple], min_overlap: float = 0.3) -> list[list[str]]:
    """Images whose footprints (lat_min, lat_max, lon_min, lon_max) overlap by more than
    `min_overlap` of the smaller one, joined into sites: the same ground counted once."""
    if not 0 < min_overlap <= 1:
        raise ValueError("min_overlap must be in (0, 1]")

    def share(a: tuple, b: tuple) -> float:
        la = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
        lo = max(0.0, min(a[3], b[3]) - max(a[2], b[2]))
        size = min((a[1] - a[0]) * (a[3] - a[2]), (b[1] - b[0]) * (b[3] - b[2]))
        return la * lo / size if size > 0 else 0.0

    names = sorted(boxes)
    site = {n: n for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if share(boxes[a], boxes[b]) > min_overlap and site[a] != site[b]:
                old = site[b]
                for n in names:
                    if site[n] == old:
                        site[n] = site[a]
    groups: dict[str, list[str]] = {}
    for n in names:
        groups.setdefault(site[n], []).append(n)
    return list(groups.values())


def label_rounds(paths: list[Path]) -> dict[str, str]:
    """The file (labelling round) in which each candidate was first labelled."""
    import csv

    first: dict[str, str] = {}
    for path in sorted(paths):
        with Path(path).open() as fh:
            for r in csv.DictReader(fh):
                first.setdefault(r["id"], Path(path).stem)
    return first


def split_p(k: int, n: int, share: float) -> float:
    """Two-sided exact binomial test: chance of a split as uneven as k of n craters falling on
    ground that is `share` of the area, if both parts had the same density (scipy's method:
    the outcomes no more likely than k)."""
    from math import comb

    if not 0 <= k <= n or not 0 < share < 1:
        raise ValueError("need 0 <= k <= n and 0 < share < 1")
    pmf = [comb(n, j) * share**j * (1 - share) ** (n - j) for j in range(n + 1)]
    return min(1.0, sum(q for q in pmf if q <= pmf[k] * (1 + 1e-7)))


def union_craters(craters: list[tuple]) -> list[tuple]:
    """Craters (lat, lon, diameter_m, ...) from several images of one site, a crater seen in
    more than one image kept once (centres closer than half the larger diameter)."""
    out: list[tuple] = []
    for c in craters:
        for d in out:
            dy = np.radians(c[0] - d[0])
            dx = np.radians(c[1] - d[1]) * np.cos(np.radians(c[0]))
            if MARS_RADIUS_M * np.hypot(dy, dx) < 0.5 * max(c[2], d[2]):
                break
        else:
            out.append(c)
    return out


def cmd_count(args: argparse.Namespace) -> None:
    """Crater counts and Poisson ages inside brain coral and on the ground around it, from the
    craters people marked (one per crater), in the diameter ranges of Morgan et al. (2025)
    Table 1, with the share of craters among randomly drawn unlabelled candidates as the
    completeness check. Writes docs/validation/ctx_coral_counts.json."""
    from hirise_labels import human_grades, human_labels

    if args.d_min <= 0:
        sys.exit("--d-min must be positive")
    human = human_labels(args.labels)
    grades = human_grades(args.labels)
    if not 0 < args.min_overlap <= 1:
        sys.exit("--min-overlap must be in (0, 1]")
    if any(not -90 < e < 90 for e in args.lat_edges):
        sys.exit("--lat-edges must lie between -90 and 90")
    rounds = label_rounds(args.labels)
    per_image: dict[str, dict] = {}
    skipped_unlabelled: list[str] = []
    unlabelled = {1: 0, 0: 0}
    for f in sorted(CACHE.glob("*/candidates.npz")):
        obs = f.parent.name
        z = dict(np.load(f))
        if not len(z["row"]) or not f.with_name("p.npy").exists():
            continue
        p = np.load(f.with_name("p.npy"))
        if not any(k.startswith(f"CTX-{obs}:") for k in human):
            skipped_unlabelled.append(obs)  # nobody has looked at it: no count to make
            continue
        marked = []
        for i in one_per_crater(obs, z, p, human, args.d_min):
            key, reg = f"CTX-{obs}:{i}", int(z["region"][i])
            if human.get(key) == 1:
                marked.append(
                    (
                        float(z["lat"][i]),
                        float(z["lon"][i]),
                        float(z["diameter_m"][i]),
                        reg,
                        grades.get(key, ""),
                    )
                )
            elif key not in human and reg >= 0:
                unlabelled[reg] += 1
        per_image[obs] = {
            "mosaic": json.loads((CACHE / "shifts.json").read_text())[obs]["mosaic"],
            "round": min(
                (rounds[k] for k in human if k.startswith(f"CTX-{obs}:") and k in rounds),
                default=None,
            ),
            "box": (z["lat"].min(), z["lat"].max(), z["lon"].min(), z["lon"].max()),
            "lat": float(np.median(z["lat"])),
            "area": {1: float(z["area_inside_km2"]), 0: float(z["area_outside_km2"])},
            "marked": marked,
        }
    # Several HiRISE observations share one CTX window: their ground is counted once, as a site.
    # A site's area is its largest image's (the union is at least that), its craters the union
    # of all its images' marked craters, so a merged site's density leans high.
    sites = []
    for names in group_sites({k: v["box"] for k, v in per_image.items()}, args.min_overlap):
        sites.append(
            {
                "images": names,
                "lat": float(np.median([per_image[n]["lat"] for n in names])),
                "area": {r: max(per_image[n]["area"][r] for n in names) for r in (1, 0)},
                "marked": union_craters([c for n in names for c in per_image[n]["marked"]]),
            }
        )
    area = {r: sum(s_["area"][r] for s_ in sites) for r in (1, 0)}
    found = {r: [(c[2], c[4]) for s_ in sites for c in s_["marked"] if c[3] == r] for r in (1, 0)}
    # Completeness: candidates drawn at random from the unlabelled ones (the count set's tail
    # and the random set), as labelled since.
    drawn = []
    for name, rule in (("CTX_count", lambda it: it["score"] < 0.1), ("CTX_random", None)):
        path = args.sets / f"{name}.json"
        if path.exists():
            items = json.loads(path.read_text())["items"]
            drawn += [it["id"] for it in items if rule is None or rule(it)]
    seen = [human[i] for i in drawn if human.get(i, -9) >= 0]
    k, n = int(sum(seen)), len(seen)
    rate = (k / n, upper_rate(k, n)) if n else (None, None)
    report: dict = {
        "d_min_m": args.d_min,
        "area_km2": {"brain_coral": round(area[1], 1), "around": round(area[0], 1)},
        "area_km2_summed_over_images": {
            "brain_coral": round(sum(v["area"][1] for v in per_image.values()), 1),
            "around": round(sum(v["area"][0] for v in per_image.values()), 1),
        },
        "sites": [
            {
                "images": s_["images"],
                "lat_deg": round(s_["lat"], 2),
                "place": per_image[s_["images"][0]]["mosaic"],
                "labelling_round": per_image[s_["images"][0]]["round"],
                "area_km2": {
                    "brain_coral": round(s_["area"][1], 2),
                    "around": round(s_["area"][0], 2),
                },
                "marked": {
                    name: {
                        f"{lo:.0f}-{hi:.0f} m": sum(
                            1 for c in s_["marked"] if c[3] == reg and lo <= c[2] < hi
                        )
                        for lo, hi in SITE_BINS
                    }
                    for reg, name in ((1, "brain_coral"), (0, "around"))
                },
            }
            for s_ in sites
        ],
        "images_not_labelled": skipped_unlabelled,
        "graded": int(sum(bool(g) for reg in found.values() for _, g in reg)),
        "completeness": {
            "random_candidates_labelled": n,
            "craters_among_them": k,
            "share": None if not n else round(rate[0], 4),
            "share_95_upper": None if not n else round(rate[1], 4),
            "unlabelled_candidates": {"brain_coral": unlabelled[1], "around": unlabelled[0]},
            "missed_craters_95_upper": None
            if not n
            else {
                "brain_coral": round(rate[1] * unlabelled[1], 1),
                "around": round(rate[1] * unlabelled[0], 1),
            },
            "not_measured": "craters the detector never proposed (no complete independent count)",
        },
        "rows": [],
    }
    for r in morgan_rows():
        lo, hi = float(r["d_min_m"]), float(r["d_max_m"])
        pop = r["population"]
        row = {
            "landform": r["landform"],
            "population": pop,
            "d_range_m": [lo, hi],
            "morgan": {
                "n": int(r["n"]),
                "area_km2": float(r["area_km2"]),
                "density_km2": round(int(r["n"]) / float(r["area_km2"]), 4),
                "age_ma": float(r["age_ma"]),
                "err_ma": float(r["err_ma"]),
            },
        }
        for reg, name in ((1, "brain_coral"), (0, "around")):
            inside = [(x, g) for x, g in found[reg] if lo <= x < hi]
            graded = [x for x, g in inside if pop == "all" or g in POPULATION[pop]]
            # "marked": every crater in the range, graded or not (for a fresh row an upper limit).
            row[name] = {
                **_age_entry(len(graded), lo, hi, area[reg]),
                "ungraded_in_range": sum(1 for _, g in inside if not g),
                "marked": _age_entry(len(inside), lo, hi, area[reg]),
            }
        report["rows"].append(row)
    # Latitude: sites south and north of each edge, every crater marked (graded or not).
    edges = [-90.0, *sorted(args.lat_edges), 90.0]
    report["by_latitude"] = []
    for a, b in zip(edges, edges[1:], strict=False):
        band = [s_ for s_ in sites if a <= s_["lat"] < b]
        if not band:
            continue
        entry = {
            "lat_deg": [a, b],
            "site_lats": sorted(round(s_["lat"], 2) for s_ in band),
            "images": sum(len(s_["images"]) for s_ in band),
        }
        for reg, name in ((1, "brain_coral"), (0, "around")):
            a_km2 = sum(s_["area"][reg] for s_ in band)
            ds = [c[2] for s_ in band for c in s_["marked"] if c[3] == reg]
            entry[name] = {"area_km2": round(a_km2, 1)}
            for lo, hi in BAND_RANGES:
                n = sum(lo <= d < hi for d in ds)
                entry[name][f"{lo:.0f}-{hi:.0f} m"] = (
                    _age_entry(n, lo, hi, a_km2) if a_km2 else None
                )
        report["by_latitude"].append(entry)
    # With two bands: is the split of each range's craters between them what equal densities
    # would give (exact binomial on the area share)?
    if len(report["by_latitude"]) == 2:
        s_, n_ = report["by_latitude"]
        report["band_split_test"] = {}
        for name in ("brain_coral", "around"):
            a_s, a_n = s_[name]["area_km2"], n_[name]["area_km2"]
            for lo, hi in BAND_RANGES:
                key = f"{lo:.0f}-{hi:.0f} m"
                k, m = n_[name][key]["n"], s_[name][key]["n"] + n_[name][key]["n"]
                if m:
                    report["band_split_test"][f"{name} {key}"] = {
                        "north": k,
                        "total": m,
                        "north_area_share": round(a_n / (a_s + a_n), 3),
                        "p_equal_density": round(split_p(k, m, a_n / (a_s + a_n)), 4),
                    }
    out = Path("docs/validation/ctx_coral_counts.json")
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
    for row in report["rows"]:
        if row["population"] == "all" or report["graded"]:
            print(
                row["landform"],
                row["population"],
                row["d_range_m"],
                row["morgan"]["age_ma"],
                row["brain_coral"]["n"],
                row["brain_coral"]["age_ma"],
            )


def cmd_chips(args: argparse.Namespace) -> None:
    """Label set: chips of CTX candidates inside and around brain coral (CTX | HiRISE browse,
    registered), most likely first plus a random fifth, deduplicated by probability."""
    from hirise_labels import CHIP, SPRITE_COLS, _resize, human_labels
    from PIL import Image

    if args.n < 1 or args.d_min <= 0 or args.tail < 0:
        sys.exit("need --n >= 1, --d-min > 0 and --tail >= 0")
    if args.threshold is not None and not 0 < args.threshold < 1:
        sys.exit("--threshold must be in (0, 1)")
    if args.random is not None and not 0 < args.random <= 1:
        sys.exit("--random must be in (0, 1]")
    if args.grade and not args.labels:
        sys.exit("--grade needs --labels (it shows the candidates people marked crater)")
    shifts = json.loads((CACHE / "shifts.json").read_text())
    done = human_labels(args.labels) if args.labels else {}
    for path in args.exclude or []:
        # Candidates already waiting in another label set count as seen: no item is asked twice.
        for it in json.loads(Path(path).read_text())["items"]:
            done.setdefault(it["id"], -9)
    rng = np.random.default_rng(args.seed)
    wanted: dict[str, list[int]] = {}
    if args.ids:
        # A re-check set: these candidates again, under new ids (suffix), in random order, so a
        # labeller sees them without their earlier labels.
        for k in json.loads(args.ids.read_text()):
            o, i = k.removeprefix("CTX-").split(":")
            wanted.setdefault(o, []).append(int(i))
    mosaics: dict[str, TiledTiff] = {}
    chips, items = [], []
    for f in sorted(CACHE.glob("*/candidates.npz")):
        obs = f.parent.name
        if args.ids and obs not in wanted:
            continue
        if args.mosaic and shifts.get(obs, {}).get("mosaic") != args.mosaic:
            continue
        z = dict(np.load(f))
        if not (f.with_name("p.npy")).exists() or not len(z["row"]):
            continue
        p = np.load(f.with_name("p.npy"))
        keep = one_per_crater(obs, z, p, done, args.d_min)
        if not keep.size:
            continue
        marked = np.array([i for i in keep if done.get(f"CTX-{obs}:{i}") == 1], dtype=int)
        if args.d_max is not None:
            keep = keep[z["diameter_m"][keep] <= args.d_max]
        keep = np.array([i for i in keep if f"CTX-{obs}:{i}" not in done], dtype=int)
        order = keep[np.argsort(-p[keep])]
        if args.ids:
            pick = np.array(wanted[obs], dtype=int)
        elif args.grade:
            pick = marked  # the craters people marked, to grade (fresh, moderate, heavy)
        elif args.random is not None:
            # A random share of every unlabelled candidate: how many craters the ranking misses.
            pick = rng.choice(order, size=int(round(args.random * order.size)), replace=False)
        elif args.threshold is not None:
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
        if not len(pick):
            continue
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
                    "id": f"CTX-{obs}:{int(i)}{args.id_suffix}",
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
    order = (
        rng.permutation(len(items))
        if args.random is not None or args.ids
        else np.argsort([-it["score"] for it in items])
    )
    chips = [chips[i] for i in order]
    items = [items[i] for i in order]
    nrow = int(np.ceil(len(chips) / SPRITE_COLS))
    sheet = np.zeros((nrow * CHIP, SPRITE_COLS * 2 * CHIP), np.uint8)
    for k, ch in enumerate(chips):
        r, c = divmod(k, SPRITE_COLS)
        sheet[r * CHIP : (r + 1) * CHIP, c * 2 * CHIP : (c + 1) * 2 * CHIP] = ch
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    stem = args.stem or (
        "CTX_grade"
        if args.grade
        else "CTX_random"
        if args.random is not None
        else "CTX_count"
        if args.threshold is not None
        else "CTX_Deuteronilus_Protonilus"
    )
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
        "order": "random" if args.random is not None or args.ids else "most likely craters first",
        "set": args.set_text
        or (
            f"CTX craters you marked, to grade (1 fresh, 2 moderate, 3 heavy), ≥ {args.d_min:.0f} m"
            if args.grade
            else f"CTX random {args.random:.1%} of unlabelled candidates ≥ {args.d_min:.0f} m,"
            " for completeness"
            if args.random is not None
            else f"CTX, every unlabelled candidate ≥ {args.d_min:.0f} m with p ≥ {args.threshold}"
            + (f" and {args.tail} below per image" if args.tail else ", not yet seen")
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
    rk.add_argument("--floor", type=float, default=0.02, help="second look from this first-look p")
    rk.add_argument("--d-min", type=float, default=50.0)
    rk.add_argument(
        "--patch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="add the standardized patch (features.patch_features) to the first look",
    )
    rk.add_argument(
        "--mesa",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also a model with MESA's 18 m topography (reported; label sets use the two looks)",
    )
    rk.set_defaults(func=cmd_rank)
    co = sub.add_parser("count")
    co.add_argument("--labels", type=Path, nargs="+", required=True)
    co.add_argument("--d-min", type=float, default=50.0)
    co.add_argument("--sets", type=Path, default=Path("web/labelsets/hirise"))
    co.add_argument(
        "--min-overlap",
        type=float,
        default=0.3,
        help="images sharing this much ground form one site",
    )
    co.add_argument(
        "--lat-edges", type=float, nargs="*", default=[41.0], help="latitude band edges (deg N)"
    )
    co.set_defaults(func=cmd_count)
    ch = sub.add_parser("chips")
    ch.add_argument("--n", type=int, default=60, help="chips per image")
    ch.add_argument("--d-min", type=float, default=50.0)
    ch.add_argument("--seed", type=int, default=0)
    ch.add_argument("--labels", type=Path, nargs="*")
    ch.add_argument("--threshold", type=float, help="count set: every candidate with p >= this")
    ch.add_argument("--tail", type=int, default=15, help="count set: random candidates below")
    ch.add_argument("--grade", action="store_true", help="the craters people marked, to grade")
    ch.add_argument("--random", type=float, help="random share of unlabelled candidates")
    ch.add_argument("--d-max", type=float, help="largest diameter (m)")
    ch.add_argument("--exclude", type=Path, nargs="*", help="label sets whose items are skipped")
    ch.add_argument("--stem", help="file name of the set (default from the mode)")
    ch.add_argument("--set-text", help="description of the set shown on the Label tab")
    ch.add_argument("--mosaic", choices=sorted(MOSAIC_EXTENTS), help="only images of this mosaic")
    ch.add_argument("--ids", type=Path, help="JSON list of candidate ids to show again (re-check)")
    ch.add_argument("--id-suffix", default="", help="appended to every id (a re-check's new ids)")
    ch.add_argument("--out", type=Path, default=Path("web/labelsets/hirise"))
    ch.set_defaults(func=cmd_chips)
    args = ap.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
