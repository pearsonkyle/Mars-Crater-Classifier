"""The browser's model list (web/models/index.json, scripts/export_models.py) is consistent:
every file exists, inputs match the package's feature names, and the pixel ranges meet."""

from __future__ import annotations

import json
from pathlib import Path

from marscrater.features import feature_names, patch_feature_names
from marscrater.topography import profile_feature_names

MODELS = Path(__file__).resolve().parents[1] / "web" / "models"


def _manifest() -> dict:
    return json.loads((MODELS / "index.json").read_text())


def test_every_model_file_matches_its_inputs() -> None:
    n_image = len(feature_names())
    n_dem = 7 + len(profile_feature_names()) + 1  # morphometry, scale-free profile, depth / D
    for m in _manifest()["models"]:
        model = json.loads((MODELS / m["file"]).read_text())
        n_patch = 0
        if "patch" in model:
            names = patch_feature_names(model["patch"]["cells"])
            assert model["features"][n_image : n_image + len(names)] == names, m["id"]
            n_patch = len(names)
        assert len(model["features"]) == n_image + n_patch + (n_dem if m["dem"] else 0), m["id"]
        assert model["features"][:n_image] == feature_names(), m["id"]
        assert m["held_out"]["labelled"] > m["held_out"]["craters"] > 0, m["id"]


def test_pixel_ranges_meet_and_each_dem_model_has_a_plain_twin() -> None:
    plain = sorted((m for m in _manifest()["models"] if not m["dem"]), key=lambda m: m["pixel_m"])
    for a, b in zip(plain, plain[1:], strict=False):
        assert a["pixel_m"][1] == b["pixel_m"][0]
    for m in _manifest()["models"]:
        if m["dem"]:
            assert any(p["pixel_m"] == m["pixel_m"] for p in plain), m["id"]
