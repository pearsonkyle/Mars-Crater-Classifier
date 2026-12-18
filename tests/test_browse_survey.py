"""Masks of the HiRISE browse survey (scripts/browse_survey.py): the image footprint without the
browse's annotation text, and brain coral tiles placed by the RDR label's map projection."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_footprint_drops_annotation_text_and_keeps_the_image() -> None:
    from browse_survey import footprint

    b = np.zeros((400, 200))
    b[50:350, 30:170] = 120.0  # the image
    b[5:15, 5:60] = 255.0  # a caption in the black border
    f = footprint(b, edge_px=8)
    assert not f[5:15, 5:60].any()
    assert f[100:300, 50:150].all()
    assert not f[50:58, 30:170].any()  # the image's own edge is trimmed too


def test_tiles_land_where_the_label_puts_them() -> None:
    from browse_survey import tile_mask
    from ctx_coral import RdrMap

    label = "\n".join(
        [
            "MAP_PROJECTION_TYPE = EQUIRECTANGULAR",
            "A_AXIS_RADIUS = 3396.19 <KM>",
            "CENTER_LATITUDE = 40.0",
            "CENTER_LONGITUDE = 20.0",
            "MAP_SCALE = 0.25 <METERS/PIXEL>",
            "LINE_PROJECTION_OFFSET = 9500000.0",
            "SAMPLE_PROJECTION_OFFSET = 100.0",
        ]
    )
    rmap = RdrMap(label, 16.0)  # a browse 16 times smaller: 4 m pixels
    lat, lon = rmap.latlon(np.array(200.0), np.array(60.0))
    m = tile_mask((300, 150), rmap, [float(lat)], [float(lon)], [128.0])
    rows, cols = np.nonzero(m)
    assert abs(rows.mean() - 200) < 1 and abs(cols.mean() - 60) < 1
    assert abs(m.sum() - (128 / 4) ** 2) <= 2 * 128 / 4 + 1  # a 128 m tile: 32 x 32 pixels


def test_a_crater_labelled_on_ctx_is_not_asked_again() -> None:
    from browse_survey import already_seen

    k = 180 / np.pi / 3396190.0
    seen = np.array([[41.0, 48.0, 100.0]])
    assert already_seen(seen, 41.0 + 20 * k, 48.0, 90.0)
    assert not already_seen(seen, 41.0 + 200 * k, 48.0, 90.0)
    assert not already_seen(np.zeros((0, 3)), 41.0, 48.0, 90.0)
