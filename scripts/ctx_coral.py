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
    args = ap.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
