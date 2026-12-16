"""Assemble the web site in _site/ (served by GitHub Pages; also for local checks):
web/ as it is, plus the data the pages read: Morgan et al. (2025) Table 1, the validation results
(docs/validation) and the figures (docs/figures).

    python scripts/build_site.py && python -m http.server -d _site 8000
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "_site"


def main() -> int:
    if SITE.exists():
        shutil.rmtree(SITE)
    shutil.copytree(ROOT / "web", SITE, ignore=shutil.ignore_patterns("test", "*.md"))
    (SITE / "data").mkdir()
    shutil.copy(ROOT / "data/reference/morgan2025_table1.csv", SITE / "data")
    shutil.copytree(ROOT / "docs/validation", SITE / "data/validation")
    if (ROOT / "docs/figures").exists():
        shutil.copytree(ROOT / "docs/figures", SITE / "figures")
    shutil.copy(ROOT / "web/vendor/openjpeg/README.md", SITE / "vendor/openjpeg/README.md")
    (SITE / ".nojekyll").write_text("")
    print(f"wrote {SITE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
