"""Read windows of the USGS CTX mosaics by HTTP range, one 256 x 256 tile at a time.

The block-adjusted CTX mosaics of the Mars human exploration zones (USGS 2016,
https://planetarymaps.usgs.gov/mosaic/Mars/CTX_EZs/, about 5 m/pixel, simple cylindrical in
degrees) are tiled, LZW-compressed GeoTIFFs of several GB. Only the tiles a window needs are
fetched and kept in data/cache/ctx_tiles/<mosaic>/.

    python scripts/ctx_mosaic.py Deuteronilus1_2 --lat 38.6 38.8 --lon 24.2 24.5 --out win.png
"""

from __future__ import annotations

import argparse
import io
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE = "https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/Mars/CTX_EZs"
MOSAICS = {"Deuteronilus1_2", "Protonilus", "Ismenius_Cavus", "Arcadia_Planitia", "Arcadia"}
MARS_RADIUS_M = 3396190.0  # the mosaics' sphere (GeoDoubleParams)


def _http_range(url: str, start: int, stop: int, tries: int = 4) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{stop - 1}"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def _file_range(path: str, start: int, stop: int) -> bytes:
    with open(path, "rb") as fh:
        fh.seek(start)
        return fh.read(stop - start)


@dataclass
class TiledTiff:
    """A tiled, LZW or uncompressed, 8-bit GeoTIFF in degrees, read a tile at a time."""

    source: str
    cache: Path | None = None
    header_bytes: int = 4_000_000

    def __post_init__(self) -> None:
        import tifffile

        self._range = _file_range if Path(self.source).exists() else _http_range
        head = self._range(self.source, 0, self.header_bytes)
        with tifffile.TiffFile(io.BytesIO(head)) as tif:
            page = tif.pages[0]
            tags = {t.code: t for t in page.tags.values()}
            self.shape = (int(tags[257].value), int(tags[256].value))
            self.tile = (int(tags[323].value), int(tags[322].value))
            self.compression = int(tags[259].value)
            if int(tags[258].value) != 8 or int(tags[277].value) != 1:
                raise ValueError("only 8-bit single-band mosaics are read")
            self.offsets = np.asarray(page.dataoffsets, dtype=np.int64)
            self.counts = np.asarray(page.databytecounts, dtype=np.int64)
            scale = tags[33550].value
            tie = tags[33922].value
        if len(self.offsets) == 0 or self.offsets.max() == 0:
            raise ValueError("tile tables lie beyond the header; raise header_bytes")
        self.deg_per_px = (float(scale[0]), float(scale[1]))
        self.lon0, self.lat0 = float(tie[3]), float(tie[4])  # upper-left corner of pixel (0, 0)
        self.tiles_across = -(-self.shape[1] // self.tile[1])

    def pixel(self, lat: float, lon: float) -> tuple[float, float]:
        """(row, col) of a planetocentric latitude and east longitude; pixel centres at x.5."""
        return (self.lat0 - lat) / self.deg_per_px[1], (lon - self.lon0) / self.deg_per_px[0]

    def latlon(self, row: float, col: float) -> tuple[float, float]:
        return self.lat0 - row * self.deg_per_px[1], self.lon0 + col * self.deg_per_px[0]

    def metres_per_px(self, lat: float) -> tuple[float, float]:
        """(along a row, i.e. east; along a column, i.e. north) at latitude ``lat``."""
        k = np.pi / 180 * MARS_RADIUS_M
        return self.deg_per_px[0] * k * np.cos(np.radians(lat)), self.deg_per_px[1] * k

    def _tile(self, ti: int, tj: int) -> np.ndarray:
        import imagecodecs

        k = ti * self.tiles_across + tj
        path = self.cache / f"{ti}_{tj}.bin" if self.cache else None
        if path is not None and path.exists():
            raw = path.read_bytes()
        else:
            off, n = int(self.offsets[k]), int(self.counts[k])
            raw = self._range(self.source, off, off + n) if n else b""
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
        th, tw = self.tile
        if not raw:
            return np.zeros((th, tw), np.uint8)
        data = imagecodecs.lzw_decode(raw) if self.compression == 5 else raw
        return np.frombuffer(data, np.uint8)[: th * tw].reshape(th, tw)

    def read(self, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
        """Pixels [r0:r1, c0:c1] (clipped to the mosaic; 0 outside it and where it has no data)."""
        out = np.zeros((r1 - r0, c1 - c0), np.uint8)
        th, tw = self.tile
        a0, a1 = max(r0, 0), min(r1, self.shape[0])
        b0, b1 = max(c0, 0), min(c1, self.shape[1])
        for ti in range(a0 // th, (a1 - 1) // th + 1 if a1 > a0 else 0):
            for tj in range(b0 // tw, (b1 - 1) // tw + 1 if b1 > b0 else 0):
                t = self._tile(ti, tj)
                y0, x0 = ti * th, tj * tw
                ys, ye = max(a0, y0), min(a1, y0 + th)
                xs, xe = max(b0, x0), min(b1, x0 + tw)
                out[ys - r0 : ye - r0, xs - c0 : xe - c0] = t[ys - y0 : ye - y0, xs - x0 : xe - x0]
        return out

    def window(self, lat: tuple[float, float], lon: tuple[float, float]):
        """Pixels between two latitudes and two east longitudes, with the window's first row and
        column in the mosaic."""
        ra, ca = self.pixel(max(lat), min(lon))
        rb, cb = self.pixel(min(lat), max(lon))
        ra, ca, rb, cb = (round(v, 6) for v in (ra, ca, rb, cb))  # 199.9999999 is 200
        r0, c0, r1, c1 = int(np.floor(ra)), int(np.floor(ca)), int(np.ceil(rb)), int(np.ceil(cb))
        return self.read(r0, r1, c0, c1), (r0, c0)


def open_mosaic(name: str, root: Path = Path("data/cache/ctx_tiles")) -> TiledTiff:
    if name not in MOSAICS:
        raise ValueError(f"unknown mosaic {name!r}; one of {sorted(MOSAICS)}")
    return TiledTiff(f"{BASE}/{name}_CTX_BlockAdj_dd.tif", cache=root / name)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("mosaic")
    ap.add_argument("--lat", type=float, nargs=2, required=True)
    ap.add_argument("--lon", type=float, nargs=2, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if not all(-90 <= v <= 90 for v in args.lat) or not all(0 <= v <= 360 for v in args.lon):
        sys.exit("--lat in [-90, 90] and --lon in [0, 360] (east)")
    from PIL import Image

    m = open_mosaic(args.mosaic)
    img, _ = m.window(tuple(args.lat), tuple(args.lon))
    Image.fromarray(img).save(args.out)
    print(f"{args.out}: {img.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
