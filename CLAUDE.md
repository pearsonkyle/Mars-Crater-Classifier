# Mars Crater Classifier

Python package `marscrater` (src layout): automated crater detection, degradation grading and
crater retention ages for Mars, built for brain coral terrain (Morgan et al. 2025, PSJ 6:200).
Scripts in `scripts/` run the benchmarks and write everything in `docs/validation/` and `docs/VALIDATION.md`.

## Commands
- `pip install -e ".[dev]"` · `pytest tests/ -v` · `ruff check .` · `ruff format .`
- Benchmarks (data sources and run times in `docs/VALIDATION.md`):
  `python scripts/ctx_benchmark.py candidates data/cache/mcc --workers 4` then `... train data/cache/mcc`;
  `python scripts/hirise_dtm_check.py data/hirise/<obs>`; HiRISE scenes `python scripts/fetch_hirise.py <DTM id>`,
  labels `python scripts/hirise_labels.py candidates|summary|chips|train` (labels from people: `train --labels`); `python scripts/make_validation.py` writes `docs/VALIDATION.md`.

- Web site (`web/`, plain ES modules, no build step): `node --test web/test/*.test.mjs`;
  `python scripts/build_site.py && python -m http.server -d _site 8000`. `web/js/core/` is the port of
  the package (no DOM) and must equal Python: after changing either, run `scripts/make_web_reference.py`.
  Browser model: `scripts/ctx_benchmark.py export`. Figures: `scripts/make_figures.py`.

## Rules for this repo
- `src/marscrater/` is science code: numpy only, no plotting, no network, no scikit-learn. Plotting,
  downloads and model training live in `scripts/`.
- Every new model or option gets a test against an independent reference (an analytic limit, a published
  value, another code such as craterstats) before results are built on it. Write the test first.
- Report numbers with their check and the data they were measured on. What could not be run or compared
  goes in `docs/VALIDATION.md` under "Not validated". README stays short.
- `docs/VALIDATION.md` and `docs/validation/*` are written by scripts; change the script, not the file.
- Benchmarks score on data the model never saw (leave one tile or scene out); say so next to each number.
- Version lives in both `pyproject.toml` and `src/marscrater/__init__.py`; bump them together (semver).
- Validate user input in scripts (diameters, thresholds, incidence, haze) and fail with a clear message.
- Conventions: image rows run south, columns east; sun azimuth is the direction toward the sun, clockwise
  from north; HiRISE label azimuths are converted with `(SUB_SOLAR_AZIMUTH - NORTH_AZIMUTH) mod 360`.
  Diameters in metres in the detector, km in `chronology` and `csfd` (as CraterStats).
