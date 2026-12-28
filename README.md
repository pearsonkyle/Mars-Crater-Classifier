# Mars Crater Classifier

Automated impact crater counting for Mars, built to extend the hand counts of Morgan et al. (2025)
on brain coral terrain. It detects craters from about 20 m to several km in HiRISE and CTX images,
gives each one a confidence and a degradation grade (fresh, moderate, heavy), and turns counts
into crater size-frequency distributions and model ages.

Every part is checked against an independent reference. The checks, and what is not validated yet,
are in [docs/VALIDATION.md](docs/VALIDATION.md), which a script writes.

**Web site** (`web/`, published by GitHub Pages): *Explore* the published ages, *Analyze* your own CTX
or HiRISE image in the browser (detection, review and labelling, a count area, the size-frequency
diagram with isochrons and the Poisson age), and *Methods* with validation, training and references.
The browser runs a port of this package, tested against it to 1e-6. Locally:
`python scripts/build_site.py && python -m http.server -d _site 8000`.

## Where it stands

| | |
|---|---|
| ![](docs/figures/table1_ages.png) | ![](docs/figures/ctx_vs_annotators.png) |
| All 22 ages of Morgan et al. (2025) Table 1, recomputed from their counts within 4 %. | CTX, tiles the model never saw: as good as the median of six human annotators on two of four tiles, as the weakest on the others. |
| ![](docs/figures/ctx_counts.png) | ![](docs/figures/hirise_example.png) |
| Counts corrected for completeness are right on average but scatter by a factor 1.7 per 25 km tile. | On HiRISE brain coral it is not ready: the template stage marks cells as craters and the CTX classifier does not carry over. Stereo DTMs of eight scenes label craters on smooth ground but are fooled by brain coral cells, so HiRISE needs labels by people: the Analyze page's Label HiRISE tab collects them. |

| ![](docs/figures/model_comparison.png) | ![](docs/figures/small_craters_latitude.png) |
| Every classifier on people's labels, each image held out: on CTX a standardized image patch (as in the rock classifier) and the HiRISE browse as a second look lift precision (MESA's 18 m DEM does not); on HiRISE the stereo DTM does. | Marked craters per km² by site and latitude, by size. Fewer 50–70 m craters north of about 40°N, none at 70 m and up: provisional, at the size limit and with the two sides labelled in different rounds. |

Brain coral, from every crater people marked on 101.7 km² of CTX, 70–130 m: about 30 Ma (22–41 Ma),
an upper limit until the craters are graded (Morgan et al.: 23 Ma for fresh + partly degraded).
What is measured and what is provisional, with every command: the site's Methods page, Reproduce tab.

## How it works

1. **Detection** (`marscrater.detect`). The detector renders a simple crater (a 1:5 bowl with a
   raised rim) under the image's own sun, at five stages of diffusive degradation. It
   correlates these templates with an image pyramid, so a 0.25 m HiRISE image covers 20 m to
   1 km craters. The correlation (−1 to 1) is the first-stage confidence, and the template
   amplitude over the pixel noise is the signal-to-noise ratio.
2. **Classification** (`marscrater.features` + `scripts/ctx_benchmark.py`). The second stage
   describes each candidate by its template correlations and a sun-aligned brightness pattern.
   A gradient-boosted classifier, trained on public hand counts, turns that description into a
   crater probability. The sum of the probabilities is the expected number of craters. There is
   one model per resolution (CTX, HiRISE) and, for HiRISE, one that also reads a stereo DTM;
   the browser picks it from the pixel scale and whether a DEM was given
   (`scripts/export_models.py`).
3. **Degradation** (`marscrater.degradation`). Depth-to-diameter comes from 1-D
   photoclinometry along the sun line, using I/F, a sky-light fraction and a Lambertian law.
   The integrated relief is fitted with diffused crater profiles. Grades follow Morgan et al.
   (2025): heavily degraded craters have lost more than half of the fresh depth.
4. **Ages** (`marscrater.chronology`, `marscrater.csfd`). Ages use the Hartmann & Daubar (2016)
   production function, the Michael (2013) chronology and the Poisson ages of Michael et al.
   (2016), with presentations as in CraterStats.

```
pip install -e ".[dev]"
pytest tests/ -v
node --test web/test/*.test.mjs
```

Figures and tables: every step, its command, what it writes and how long it takes are on the
Methods page's Reproduce tab (`web/methods/index.html`).

```python
from marscrater.detect import detect_craters
from marscrater.render import Sun
from marscrater.chronology import poisson_age

sun = Sun(incidence_deg=49.3, azimuth_deg=257.3)  # from the RDR label, see CLAUDE.md
dets = detect_craters(image, pixel_m=1.0, sun=sun, d_min_m=20, d_max_m=1000)
print(poisson_age(n=104, d_min_m=50, d_max_m=150, area_km2=3665))  # 2.9 Ma, Table 1
```

## Data

- CTX crater catalogue: Francis, A. et al. (2020), *A Multi-Annotator Survey of Sub-km Craters on
  Mars*, Data 5(3), 70; https://github.com/aliFrancis/mars-crater-catalogue (CC BY 4.0).
- HiRISE RDRs and DTMs: McEwen, A. S. et al. (2007), JGR 112, E05S02; https://www.uahirise.org/dtm/
  (PDS, public domain).
- Extra training tiles (`scripts/open_sets.py`): HiRISE landmarks v3.2 (Doran et al. 2020) and
  DoMars16k (Wilhelm et al. 2020), both CC BY 4.0, downloaded to `data/external/` (not committed).
- Topography for CTX: MESA, the 18 m global DEM (Mitchell et al. 2026, CC BY 4.0), read by HTTP range.

## References

- Arvidson, R. E. et al. (1979), Standard techniques for presentation and analysis of crater
  size-frequency data, Icarus 37, 467–474.
- Fassett, C. I. & Thomson, B. J. (2014), Crater degradation on the lunar maria: topographic
  diffusion and the rate of erosion on the Moon, JGR Planets 119, 2255–2271.
- Doran, G., Dunkel, E., Lu, S. & Wagstaff, K. (2020), Mars orbital image (HiRISE) labeled data
  set version 3.2, Zenodo, doi:10.5281/zenodo.4002935 (CC BY 4.0).
- Francis, A., Brown, J., Cameron, T., Crawford Clarke, R., Dodd, R., Hurdle, J., Neave, M.,
  Nowakowska, J., Patel, V., Puttock, A., Redmond, O., Ruban, A., Ruban, D., Savage, M., Vermeer, W.,
  Whelan, A., Sidiropoulos, P. & Muller, J.-P. (2020), A Multi-Annotator Survey of Sub-km Craters on
  Mars, Data 5, 70; data doi:10.5281/zenodo.3946647 (CC BY 4.0).
- Hartmann, W. K. (2005), Martian cratering 8: Isochron refinement and the chronology of Mars,
  Icarus 174, 294–320.
- Hartmann, W. K. & Daubar, I. J. (2016), Martian cratering 11: Utilizing decameter scale crater
  populations to study Martian history, Meteoritics & Planetary Science 52, 493–510.
- Lagain, A., Benedix, G. K., Servis, K., Baratoux, D., Doucet, L. S., Rajšić, A., Devillepoix,
  H. A. R., Bland, P. A., Towner, M. C., Sansom, E. K. & Miljković, K. (2021), The Tharsis mantle
  source of depleted shergottites revealed by 90 million impact craters, Nature Communications 12,
  6352 (the CTX crater database down to 25 m; not public, so not compared).
- Mitchell, W. H., Stucky de Quay, G., Goudge, T. A., Li, E., Quayum, R., Freeman, W. T. & Perron,
  J. T. (2026), MESA: Mars Elevation from Shading and Altimetry, in preparation; data
  s3://planetarydems/mars/mesa/v1/ (CC BY 4.0).
- Levy, J. S. et al. (2009), Concentric crater fill in Utopia Planitia: history and interaction
  between glacial "brain terrain" and periglacial mantle processes, Icarus 202, 462–476.
- Mangold, N. (2003), Geomorphic analysis of lobate debris aprons on Mars at MOC scale, JGR 108, 8021.
- Melosh, H. J. (1989), *Impact Cratering: A Geologic Process*, Oxford University Press.
- Michael, G. G. (2013), Planetary surface dating from crater size–frequency distribution
  measurements: Multiple resurfacing episodes and differential isochron fitting, Icarus 226, 885–890.
- Michael, G. G. & Neukum, G. (2010), Planetary surface dating from crater size–frequency
  distribution measurements, EPSL 294, 223–229.
- Michael, G. G. et al. (2016), Planetary surface dating from crater size-frequency distribution
  measurements: Poisson timing analysis, Icarus 277, 279–285. Code: https://github.com/ggmichael/craterstats (BSD-3).
- Morgan, A. M., Noe Dobrea, E. Z., Pearson, K. A. & Altinok, A. (2025), Crater Retention
  Timescales of Brain Coral Terrain Record Past Climatic Change on Mars, PSJ 6, 200.
- Noe Dobrea, E. Z. et al. (2007), brain terrain as sorted stone circles, LPSC 38 (abstract; as cited by Morgan et al. 2025).
- Pearson, K. A. et al. (2024), brain coral terrain detector (as cited by Morgan et al. 2025):
  https://github.com/pearsonkyle/Mars-Brain-Coral-Network
- Pike, R. J. (1977), Size-dependence in the shape of fresh impact craters on the Moon, in
  *Impact and Explosion Cratering*, 489–509.
- Watters, W. A. et al. (2015), Geometry of small, fresh impact craters on Mars: depth-diameter
  relations, JGR Planets 120, 226–254.
- Wilhelm, T., Geis, M., Püttschneider, J., Sievernich, T., Weber, T., Wohlfarth, K. & Wöhler, C.
  (2020), DoMars16k: A Diverse Dataset for Weakly Supervised Geomorphologic Analysis on Mars, Remote
  Sensing 12, 3981; data doi:10.5281/zenodo.4291940 (CC BY 4.0).

## Licence

MIT for the code. Data keep their own licences (above).
