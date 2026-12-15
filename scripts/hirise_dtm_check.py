"""Check detections and image-based depth-to-diameter against a HiRISE DTM of the same scene.

A HiRISE stereo DTM (1 m posts) and the 1 m orthoimage made from it share one grid. Craters are
detected on the orthoimage with the sun geometry of the RDR label; each detection is then
measured in the DTM:

- precision on real terrain: a detection counts as a crater when the DTM shows a bowl
  (rim-to-floor depth / D >= ``--min-dtm-ratio``);
- degradation proxy: d/D from the image (photoclinometry, haze from the craters' shadows) against
  d/D from the DTM.

    python scripts/hirise_dtm_check.py data/hirise/PSP_001410_2210 --out docs/validation/hirise

The folder holds DTEEC_*.IMG, <obs>_RED_C_01_ORTHO.JP2 and the observation's RDR label
<obs>_RED.LBL (URLs: https://www.uahirise.org/PDS/DTM/ and https://hirise-pds.lpl.arizona.edu/PDS/RDR/).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from marscrater.degradation import Grade, depth_ratio_from_image, grade
from marscrater.detect import detect_craters
from marscrater.morphology import measure_depth_ratio
from marscrater.render import Sun


def label_value(text: str, key: str) -> str:
    m = re.search(rf"^\s*{key}\s*=\s*([^\s<]+)", text, re.MULTILINE)
    if m is None:
        raise KeyError(key)
    return m.group(1).strip('"')


def read_sun(rdr_label: Path) -> Sun:
    """Sun from a HiRISE RDR label. Its azimuths run clockwise from the image's +sample axis
    (3 o'clock); ours run clockwise from north, which the label places at NORTH_AZIMUTH."""
    text = rdr_label.read_text(errors="replace")
    inc = float(label_value(text, "INCIDENCE_ANGLE"))
    sub = float(label_value(text, "SUB_SOLAR_AZIMUTH"))
    north = float(label_value(text, "NORTH_AZIMUTH"))
    return Sun(inc, (sub - north) % 360.0)


def read_dtm(path: Path) -> tuple[np.ndarray, float]:
    """PDS3 HiRISE DTM: float32 elevations (NaN where missing) and the post spacing (m)."""
    with path.open("rb") as fh:
        head = fh.read(65536).decode("latin-1")
    rec = int(label_value(head, "RECORD_BYTES"))
    start = int(label_value(head, r"\^IMAGE"))
    lines = int(label_value(head, "LINES"))
    samples = int(label_value(head, "LINE_SAMPLES"))
    scale = float(label_value(head, "MAP_SCALE"))
    z = np.fromfile(path, dtype="<f4", count=lines * samples, offset=rec * (start - 1))
    z = z.reshape(lines, samples).astype(np.float64)
    z[z < -1e30] = np.nan
    return z, scale


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/validation/hirise"))
    ap.add_argument("--d-min", type=float, default=20.0)
    ap.add_argument("--d-max", type=float, default=1000.0)
    ap.add_argument("--threshold", type=float, default=0.5, help="lowest detection score kept")
    ap.add_argument(
        "--haze",
        type=float,
        default=0.2,
        help="sky-light fraction for photoclinometry (0.2: fitted on PSP_001410_2210)",
    )
    ap.add_argument("--min-dtm-ratio", type=float, default=0.03, help="d/D that confirms a bowl")
    args = ap.parse_args(argv)
    if not 0 < args.d_min < args.d_max:
        sys.exit("need 0 < --d-min < --d-max")
    if not 0 <= args.haze < 1:
        sys.exit("--haze must be in [0, 1)")
    if not 0 < args.threshold < 1:
        sys.exit("--threshold must be in (0, 1)")
    import glymur

    dtm_path = next(args.folder.glob("DTEE*_*.IMG"), None)
    ortho_path = next(args.folder.glob("*_RED_[CD]_01_ORTHO.JP2"), None)
    rdr = next(args.folder.glob("*_RED.LBL"), None)
    if not (dtm_path and ortho_path and rdr):
        sys.exit(
            "folder needs DTEE*_*.IMG, the ortho on its grid (*_RED_C_01_ORTHO.JP2 or"
            " *_RED_D_01_ORTHO.JP2) and *_RED.LBL"
        )
    dtm, px = read_dtm(dtm_path)
    dn = glymur.Jp2k(str(ortho_path))[:].astype(np.float64)
    # Photoclinometry needs I/F, not DN: the 8-bit orthoimages carry an offset that would
    # otherwise triple the relative contrast.
    olbl = ortho_path.with_suffix(".LBL").read_text(errors="replace")
    img = dn * float(label_value(olbl, "SCALING_FACTOR")) + float(label_value(olbl, "OFFSET"))
    img[dn == 0] = 0.0
    if img.shape != dtm.shape:
        sys.exit(f"ortho {img.shape} and DTM {dtm.shape} are not on one grid")
    valid = (img > 0) & np.isfinite(dtm)
    sun = read_sun(rdr)
    print(f"sun: incidence {sun.incidence_deg:.1f}, azimuth {sun.azimuth_deg:.1f} (from north)")
    dets = detect_craters(
        img, px, sun, d_min_m=args.d_min, d_max_m=args.d_max, threshold=args.threshold, valid=valid
    )
    print(f"{len(dets)} detections")

    def crop(a: np.ndarray, d) -> tuple[np.ndarray, tuple[float, float]]:
        half = int(np.ceil(1.8 * d.diameter_m / 2 / px)) + 2
        r0, c0 = int(d.row) - half, int(d.col) - half
        if r0 < 0 or c0 < 0 or r0 + 2 * half >= a.shape[0] or c0 + 2 * half >= a.shape[1]:
            return np.empty((0, 0)), (0.0, 0.0)
        return a[r0 : r0 + 2 * half + 1, c0 : c0 + 2 * half + 1], (d.row - r0, d.col - c0)

    haze = args.haze
    rows = []
    for d in dets:
        zc, centre = crop(dtm, d)
        if zc.size == 0 or not np.isfinite(zc).all():
            continue
        dd_dtm = measure_depth_ratio(zc, px, d.diameter_m, centre)
        dd_img = depth_ratio_from_image(img, px, sun, d.row, d.col, d.diameter_m, haze=haze)
        rows.append([d.row, d.col, d.diameter_m, d.score, d.snr, dd_dtm, dd_img])
    a = np.array(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        args.out / f"{rdr.stem}_detections.csv",
        a,
        delimiter=",",
        fmt="%.4f",
        header="row,col,diameter_m,score,snr,depth_ratio_dtm,depth_ratio_image",
        comments="",
    )
    confirmed = a[:, 5] >= args.min_dtm_ratio
    report: dict = {
        "observation": rdr.stem,
        "sun": {"incidence_deg": sun.incidence_deg, "azimuth_deg": sun.azimuth_deg},
        "haze": haze,
        "n_measured": int(len(a)),
        "precision_by_score": {},
        "precision_by_diameter": {},
    }
    for t in (0.5, 0.6, 0.7, 0.8):
        k = a[:, 3] >= t
        if k.any():
            report["precision_by_score"][f">={t}"] = {
                "n": int(k.sum()),
                "dtm_bowl_fraction": round(float(confirmed[k].mean()), 3),
            }
    # Chance level: the same test at random places with the detections' diameters. Brain coral
    # cells are closed depressions of crater size, so random circles often find a "bowl" too.
    rng = np.random.default_rng(0)
    chance = []
    for diameter in a[:, 2]:
        for _ in range(20):
            r = rng.uniform(0, dtm.shape[0])
            c = rng.uniform(0, dtm.shape[1])
            if valid[int(r), int(c)]:
                fake = type(dets[0])(r, c, float(diameter), 0.0, 0.0)
                zc, centre = crop(dtm, fake)
                if zc.size and np.isfinite(zc).all():
                    chance.append(
                        (
                            diameter,
                            measure_depth_ratio(zc, px, diameter, centre) >= args.min_dtm_ratio,
                        )
                    )
                    break
    ch = np.array(chance, dtype=float).reshape(-1, 2)
    report["chance_bowl_fraction"] = round(float(ch[:, 1].mean()), 3) if len(ch) else None
    for lo, hi in ((20, 50), (50, 100), (100, 200), (200, 1000)):
        k = (a[:, 2] >= lo) & (a[:, 2] < hi) & (a[:, 3] >= 0.6)
        kc = (ch[:, 0] >= lo) & (ch[:, 0] < hi)
        if k.any():
            report["precision_by_diameter"][f"{lo}-{hi} m"] = {
                "n": int(k.sum()),
                "dtm_bowl_fraction": round(float(confirmed[k].mean()), 3),
                "chance_bowl_fraction": round(float(ch[kc, 1].mean()), 3) if kc.any() else None,
            }
    # Compare depths only where the DTM resolves the bowl: D >= 50 m is 10 or more of its
    # effective resolution (about 3 posts, i.e. 3-5 m at 1 m posts).
    ok = confirmed & np.isfinite(a[:, 6]) & (a[:, 3] >= 0.6) & (a[:, 2] >= 25 * px)
    if ok.sum() >= 3:
        x, y = a[ok, 5], a[ok, 6]
        g_dtm = [grade(v).value for v in x]
        g_img = [grade(max(v, 0.0)).value for v in y]
        report["depth_ratio"] = {
            "n": int(ok.sum()),
            "pearson_r": round(float(np.corrcoef(x, y)[0, 1]), 3),
            "spearman_r": round(
                float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1]), 3
            ),
            "median_ratio_image_over_dtm": round(float(np.median(y / x)), 3),
            "grade_agreement": round(float(np.mean(np.array(g_dtm) == np.array(g_img))), 3),
            "grades_dtm": {g.value: g_dtm.count(g.value) for g in Grade},
            "grades_image": {g.value: g_img.count(g.value) for g in Grade},
        }
    (args.out / f"{rdr.stem}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
