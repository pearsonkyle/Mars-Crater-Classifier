"""Write the Analyze page's example: a 1024 x 1024 crop of the HiRISE ortho ESP_016287_2205
(2 m/pixel), a short PDS-style label with its scale, sun and DN scaling, copied from the
product's labels, and the same crop of the stereo DTM (same grid as the 2 m ortho) as an
uncompressed float32 TIFF, so the page's model with topography can be tried.

    python scripts/make_example.py data/hirise/ESP_016287_2205

HiRISE images: NASA/JPL/University of Arizona (public domain).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / "web" / "examples"
ROW0, COL0, SIZE = 1024, 1792, 1024  # brain coral terrain with craters of 40 to 900 m
KEYS = (
    "MAP_SCALE",
    "INCIDENCE_ANGLE",
    "SUB_SOLAR_AZIMUTH",
    "NORTH_AZIMUTH",
    "SCALING_FACTOR",
    "OFFSET",
)


def value(text: str, key: str) -> str:
    m = re.search(rf"^\s*{key}\s*=\s*([^\s<]+)", text, re.MULTILINE)
    if m is None:
        raise KeyError(key)
    return m.group(1)


def write_dtm_crop(folder: Path, ortho: Path, out: Path) -> None:
    """The DTM rows and columns under the image crop; refuses a DTM on another grid."""
    import tifffile
    from hirise_dtm_check import read_dtm

    dtm_path = next(folder.glob("DTE*_*.IMG"), None)
    if dtm_path is None:
        sys.exit(f"no DTM (DTE*.IMG) in {folder}")
    head = dtm_path.open("rb").read(65536).decode("latin-1")
    ortho_label = ortho.with_suffix(".LBL").read_text(errors="replace")
    for key in ("MAP_SCALE", "LINE_PROJECTION_OFFSET", "SAMPLE_PROJECTION_OFFSET"):
        if value(head, key) != value(ortho_label, key):
            sys.exit(f"{dtm_path.name} and {ortho.name} differ in {key}: not the same grid")
    z, _ = read_dtm(dtm_path)
    crop = z[ROW0 : ROW0 + SIZE, COL0 : COL0 + SIZE].astype(np.float32)
    crop[~np.isfinite(crop)] = np.float32(-3.4028227e38)
    tifffile.imwrite(out, crop, compression=None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folder", type=Path)
    args = ap.parse_args(argv)
    import glymur

    obs = args.folder.name
    ortho = next(args.folder.glob(f"{obs}_RED_*_ORTHO.JP2"), None)
    if ortho is None:
        sys.exit(f"no {obs}_RED_*_ORTHO.JP2 in {args.folder}")
    dn = glymur.Jp2k(str(ortho))[ROW0 : ROW0 + SIZE, COL0 : COL0 + SIZE]
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(dn, dtype=np.uint8)).save(OUT / f"{obs}_crop.png", optimize=True)
    texts = [
        ortho.with_suffix(".LBL").read_text(errors="replace"),
        (args.folder / f"{obs}_RED.LBL").read_text(errors="replace"),
    ]
    lines = [
        f'PRODUCT_ID = "{obs}_RED crop rows {ROW0}-{ROW0 + SIZE}, '
        f'columns {COL0}-{COL0 + SIZE} of {ortho.name}"'
    ]
    for k in KEYS:
        for t in texts:
            try:
                lines.append(f"{k} = {value(t, k)}")
                break
            except KeyError:
                continue
    (OUT / f"{obs}_crop.lbl").write_text("\n".join(lines) + "\nEND\n")
    write_dtm_crop(args.folder, ortho, OUT / f"{obs}_crop_dtm.tif")
    print(f"wrote {OUT}/{obs}_crop.png, .lbl and _dtm.tif")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
