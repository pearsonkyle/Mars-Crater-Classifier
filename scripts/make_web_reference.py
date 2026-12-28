"""Write the Python numbers that the browser port is tested against (web/test/*.json).

python_reference.json: production function and Poisson ages.
fixtures/: small TIFFs for the TIFF reader; the HiRISE labels there are copies of the products' own.
detect_reference.json: crater templates, detections on two synthetic scenes (one upsampled),
candidate features and the exported classifier's probabilities (web/models/ctx_stage2.json).
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import numpy as np

from marscrater.chronology import HARTMANN_DAUBAR_2016, poisson_age
from marscrater.detect import crater_template, detect_craters
from marscrater.features import candidate_features
from marscrater.render import Sun
from marscrater.synth import make_scene

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "test"
MODEL = ROOT / "web" / "models" / "ctx_stage2.json"


def chronology_reference() -> dict:
    cum = [
        {"d_km": d, "a0": a0, "value": float(HARTMANN_DAUBAR_2016.cumulative(d, a0))}
        for d in (0.013, 0.05, 0.1, 0.33, 1.0, 4.2, 40.0)
        for a0 in (-4.0, -2.5)
    ]
    ages = []
    for n, lo, hi, area in (
        (14, 50, 105, 491),
        (0, 100, 500, 100),
        (461, 100, 500, 1527),
        (3, 20, 40, 2),
    ):
        a = poisson_age(n, lo, hi, area)
        ages.append(
            {
                "n": n,
                "d_min_m": lo,
                "d_max_m": hi,
                "area_km2": area,
                "median": a.median_ma,
                "lower": a.lower_ma,
                "upper": a.upper_ma,
            }
        )
    return {"cumulative": cum, "ages": ages}


def predict(model: dict, x: np.ndarray) -> float:
    raw = model["baseline"]
    for t in model["trees"]:
        i = 0
        while not t["leaf"][i]:
            v = x[t["feature"][i]]
            left = t["missingLeft"][i] if math.isnan(v) else v <= t["threshold"][i]
            i = t["left"][i] if left else t["right"][i]
        raw += t["value"][i]
    return 1 / (1 + math.exp(-raw))


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f8").tobytes()).decode()


def detect_reference() -> dict:
    templates = []
    for inc, az in ((55.0, 270.0), (40.0, 120.0)):
        for r in (5.0, 5.0 * 2**0.5):
            for k in (0.0, 0.02):
                t = crater_template(r, Sun(inc, az), k)
                templates.append(
                    {
                        "incidence": inc,
                        "azimuth": az,
                        "radius": r,
                        "kd": k,
                        "data": t.ravel().tolist(),
                    }
                )
    model = json.loads(MODEL.read_text()) if MODEL.exists() else None
    scenes = []
    cases = (
        (
            "ctx_like",
            (256, 256),
            1.0,
            Sun(55.0, 270.0),
            np.array([24.0, 30, 40, 55, 70, 90]),
            20.0,
            120.0,
        ),
        (
            "upsampled",
            (128, 128),
            2.0,
            Sun(48.0, 200.0),
            np.array([16.0, 20, 26, 34, 44]),
            15.0,
            60.0,
        ),
    )
    for name, shape, px, sun, diam, dmin, dmax in cases:
        sc = make_scene(shape, px, sun, diameters_m=diam, seed=3)
        img = sc.image
        dets = detect_craters(img, px, sun, d_min_m=dmin, d_max_m=dmax, threshold=0.3, snr_min=3.0)
        rows = []
        for d in dets:
            f = candidate_features(img, px, sun, d)
            rows.append(
                {
                    "row": d.row,
                    "col": d.col,
                    "diameter_m": d.diameter_m,
                    "score": d.score,
                    "kd": d.template_degradation,
                    "snr": d.snr,
                    "features": [None if math.isnan(v) else float(v) for v in f],
                    "p": predict(model, f) if model else None,
                }
            )
        scenes.append(
            {
                "name": name,
                "ny": shape[0],
                "nx": shape[1],
                "pixel_m": px,
                "incidence": sun.incidence_deg,
                "azimuth": sun.azimuth_deg,
                "d_min_m": dmin,
                "d_max_m": dmax,
                "threshold": 0.3,
                "snr_min": 3.0,
                "image_b64": b64(img),
                "detections": rows,
                "truth": [
                    {"row": c.row, "col": c.col, "diameter_m": c.diameter_m} for c in sc.craters
                ],
            }
        )
    return {"templates": templates, "scenes": scenes}


def tiff_fixtures() -> None:
    """Small TIFFs from PIL and tifffile (strips, tiles, big-endian, float): readers.test.mjs."""
    import tifffile
    from PIL import Image

    fx = OUT / "fixtures"
    fx.mkdir(exist_ok=True)
    rng = np.random.default_rng(1)
    cases = (
        ("u8_strips.tif", rng.integers(0, 255, (37, 53)).astype(np.uint8), False),
        ("u16_tiles_be.tif", rng.integers(0, 65535, (70, 90)).astype(np.uint16), True),
        ("f32.tif", rng.random((20, 31)).astype(np.float32), False),
    )
    ref = []
    for name, arr, tiled in cases:
        if tiled:
            tifffile.imwrite(fx / name, arr, tile=(16, 16), byteorder=">")
        else:
            Image.fromarray(arr).save(fx / name)
        at = [(0, 0), (3, 7), (arr.shape[0] - 1, arr.shape[1] - 1), (11, 19)]
        ref.append(
            {
                "file": name,
                "width": arr.shape[1],
                "height": arr.shape[0],
                "pixels": [[y, x, float(arr[y, x])] for y, x in at],
            }
        )
    (fx / "tiff_reference.json").write_text(json.dumps(ref))


def patch_reference() -> dict:
    """The standardized patch (marscrater.features.patch_features) of candidates in the middle,
    at the edge and half off a synthetic scene, at two windows."""
    from marscrater.detect import Detection
    from marscrater.features import patch_features

    sc = make_scene((180, 200), 2.0, Sun(55.0, 120.0), diameters_m=np.array([50.0, 80.0]), seed=9)
    img = sc.image
    cases = [(c.row + 0.4, c.col - 0.3, c.diameter_m) for c in sc.craters]
    cases += [(3.0, 190.0, 40.0), (90.0, 2.5, 120.0)]
    out = []
    for r, c, d in cases:
        for w in (4.0, 1.5):
            p = patch_features(img, 2.0, Detection(r, c, d, 0.5, 5.0), w)
            out.append({"row": r, "col": c, "diameter_m": d, "window": w, "patch": p.tolist()})
    return {
        "ny": img.shape[0],
        "nx": img.shape[1],
        "pixel_m": 2.0,
        "image_b64": base64.b64encode(np.ascontiguousarray(img, "<f8").tobytes()).decode(),
        "cases": out,
    }


def topography_reference() -> dict:
    """A synthetic DEM (the scene generator's, with a tilt) and candidates on and off its
    craters: morphometry, profile features and the measured crater (marscrater.topography)."""
    from marscrater.topography import measure_crater, morphometry, profile_features

    sc = make_scene((200, 220), 1.5, Sun(50.0, 250.0), diameters_m=np.array([60.0, 90, 45]), seed=5)
    yy, xx = np.mgrid[: sc.dem.shape[0], : sc.dem.shape[1]]
    dem = sc.dem + 0.01 * yy - 0.004 * xx
    cases = [(c.row + 1.3, c.col - 0.7, c.diameter_m * 1.1) for c in sc.craters]
    cases += [(100.0, 30.0, 40.0), (5.0, 5.0, 60.0)]  # flat ground; off the grid
    out = []
    for r, c, d in cases:
        m = morphometry(dem, 1.5, r, c, d)
        mc = measure_crater(dem, 1.5, r, c, d)
        out.append(
            {
                "row": r,
                "col": c,
                "diameter_m": d,
                "morph": [
                    None if not math.isfinite(v) else float(v)
                    for v in (
                        m.depth_ratio,
                        m.rim_height,
                        m.rim_fraction,
                        m.rim_radius_scatter,
                        m.bowl_fraction,
                        m.wall_radius,
                        m.wall_scatter,
                    )
                ],
                "morph_inf": [math.isinf(v) for v in (m.wall_scatter,)],
                "profile": [
                    None if math.isnan(v) else float(v) for v in profile_features(dem, 1.5, r, c, d)
                ],
                "measure": None
                if not mc.valid
                else [mc.row, mc.col, mc.diameter_m, mc.depth_m, mc.rim_height_m],
            }
        )
    return {
        "ny": dem.shape[0],
        "nx": dem.shape[1],
        "pixel_m": 1.5,
        "dem_b64": b64(dem),
        "cases": out,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "python_reference.json").write_text(json.dumps(chronology_reference(), indent=1))
    (OUT / "detect_reference.json").write_text(json.dumps(detect_reference()))
    (OUT / "topography_reference.json").write_text(json.dumps(topography_reference()))
    (OUT / "patch_reference.json").write_text(json.dumps(patch_reference()))
    tiff_fixtures()
    print(f"wrote {OUT}/python_reference.json and detect_reference.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
