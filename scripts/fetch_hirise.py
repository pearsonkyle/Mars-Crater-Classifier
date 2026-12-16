"""Download a HiRISE stereo DTM with its orthoimage and the RDR label that gives the sun.

    python scripts/fetch_hirise.py DTEEC_033653_2225_033363_2225_A01 [more ids] --root data/hirise

For each DTM product the folder data/hirise/<first observation>/ receives:

- the DTM itself (DTEEC_* at 1 m posts with ortho C, DTEED_* at 2 m with ortho D);
- the first observation's RED orthoimage on the DTM's grid (JP2) and its label (I/F scaling);
- the observation's RDR label (SUB_SOLAR_AZIMUTH, NORTH_AZIMUTH, INCIDENCE_ANGLE).

Source: the HiRISE PDS archive, https://hirise-pds.lpl.arizona.edu/PDS/ (DTM/ and RDR/). Files
already present are skipped, so the script can be run again after an interruption.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

PDS = "https://hirise-pds.lpl.arizona.edu/PDS"
DTM_ID = re.compile(r"^DTE([EP])([CD])_(\d{6})_(\d{4})_(\d{6})_(\d{4})_([AU]\d{2})$")


@dataclass(frozen=True)
class Product:
    """The files that make one DTM scene."""

    dtm_id: str
    observation: str
    folder: str

    @property
    def orbit_dir(self) -> str:
        orbit = int(self.observation.split("_")[1])
        lo = orbit // 100 * 100
        return f"ORB_{lo:06d}_{lo + 99:06d}"

    @property
    def phase(self) -> str:
        return self.observation.split("_")[0]

    def urls(self) -> dict[str, str]:
        grid = "C" if self.dtm_id.startswith("DTEEC") else "D"
        dtm_dir = f"{PDS}/DTM/{self.phase}/{self.orbit_dir}/{self.folder}"
        ortho = f"{self.observation}_RED_{grid}_01_ORTHO"
        rdr = f"{PDS}/RDR/{self.phase}/{self.orbit_dir}/{self.observation}"
        return {
            f"{self.dtm_id}.IMG": f"{dtm_dir}/{self.dtm_id}.IMG",
            f"{ortho}.JP2": f"{dtm_dir}/{ortho}.JP2",
            f"{ortho}.LBL": f"{dtm_dir}/{ortho}.LBL",
            f"{self.observation}_RED.LBL": f"{rdr}/{self.observation}_RED.LBL",
        }


def parse_product(dtm_id: str) -> Product:
    """DTM product id -> files. The DTM lives in the folder of its first observation pair."""
    dtm_id = dtm_id.strip().removesuffix(".IMG")
    m = DTM_ID.match(dtm_id)
    if m is None:
        raise ValueError(
            f"{dtm_id!r} is not a HiRISE DTM product id (like DTEEC_033653_2225_033363_2225_A01)"
        )
    _, _, o1, l1, o2, l2, _ = m.groups()
    phase1 = "PSP" if int(o1) < 11000 else "ESP"
    phase2 = "PSP" if int(o2) < 11000 else "ESP"
    first = f"{phase1}_{o1}_{l1}"
    return Product(dtm_id, first, f"{first}_{phase2}_{o2}_{l2}")


def download(url: str, dest: Path, tries: int = 4) -> None:
    """Stream url to dest through a temporary file; retry network errors with backoff."""
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, part.open("wb") as fh:
                shutil.copyfileobj(resp, fh, length=1 << 20)
            part.replace(dest)
            return
        except OSError as err:
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {err}") from err
            time.sleep(2**attempt)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("dtm_ids", nargs="+", help="DTM product ids")
    ap.add_argument("--root", type=Path, default=Path("data/hirise"))
    args = ap.parse_args(argv)
    try:
        products = [parse_product(p) for p in args.dtm_ids]
    except ValueError as err:
        sys.exit(str(err))
    for p in products:
        folder = args.root / p.observation
        folder.mkdir(parents=True, exist_ok=True)
        for name, url in p.urls().items():
            dest = folder / name
            if dest.exists() and dest.stat().st_size > 0:
                continue
            print(f"{p.observation}: {name}", flush=True)
            download(url, dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
