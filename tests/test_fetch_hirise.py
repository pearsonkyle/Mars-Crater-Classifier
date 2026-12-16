"""URLs built by scripts/fetch_hirise.py, checked against the two scenes already downloaded."""

import importlib.util
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "fetch_hirise", Path(__file__).parents[1] / "scripts" / "fetch_hirise.py"
)
fh = importlib.util.module_from_spec(spec)
sys.modules["fetch_hirise"] = fh
spec.loader.exec_module(fh)


def test_psp_pair_urls() -> None:
    p = fh.parse_product("DTEEC_002175_2210_001410_2210_A01")
    assert p.observation == "PSP_002175_2210"
    u = p.urls()
    assert (
        u["DTEEC_002175_2210_001410_2210_A01.IMG"]
        == "https://hirise-pds.lpl.arizona.edu/PDS/DTM/PSP/ORB_002100_002199/"
        "PSP_002175_2210_PSP_001410_2210/DTEEC_002175_2210_001410_2210_A01.IMG"
    )
    assert "PSP_002175_2210_RED_C_01_ORTHO.JP2" in u
    assert u["PSP_002175_2210_RED.LBL"].endswith(
        "RDR/PSP/ORB_002100_002199/PSP_002175_2210/PSP_002175_2210_RED.LBL"
    )


def test_esp_2m_uses_ortho_d() -> None:
    p = fh.parse_product("DTEED_055378_2190_055444_2190_A01.IMG")
    assert p.folder == "ESP_055378_2190_ESP_055444_2190"
    assert "ESP_055378_2190_RED_D_01_ORTHO.JP2" in p.urls()


def test_mixed_phase_pair() -> None:
    p = fh.parse_product("DTEED_077488_2205_016287_2205_A01")
    assert p.folder == "ESP_077488_2205_ESP_016287_2205"


@pytest.mark.parametrize("bad", ["", "ESP_033653_2225", "DTEEX_1_2_3_4_A01", "DTEEC_033653_2225"])
def test_rejects_bad_ids(bad: str) -> None:
    with pytest.raises(ValueError):
        fh.parse_product(bad)
