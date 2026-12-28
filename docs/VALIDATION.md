# Validation

marscrater 0.7.0, written by `scripts/make_validation.py` on 2026-12-28. Do not edit by hand.

## 1. Crater retention ages (chronology, production function, Poisson ages)

Reference: the 22 ages of Morgan et al. (2025) Table 1, recomputed from their counts, diameter ranges and areas (Hartmann & Daubar 2016 production function, Michael 2013 chronology, Michael et al. 2016 Poisson ages). Largest relative difference: 3.7 % (published ages are rounded to two figures).

| Region | Landform | Population | D range (m) | n | Published (Ma) | This code (Ma) | Ratio |
|---|---|---|---|---|---|---|---|
| Ismenius Lacus | CCF | fresh | 50-105 | 14 | 3.3 ± 0.9 | 3.32 +0.94 −0.79 | 1.006 |
| Ismenius Lacus | CCF | fresh | 140-280 | 6 | 33 ± 12 | 33.3 +15 −11 | 1.009 |
| Ismenius Lacus | CCF | fresh+partial | 100-130 | 10 | 30 ± 9 | 30.5 +10 −8.4 | 1.018 |
| Ismenius Lacus | CCF | fresh+partial | 130-240 | 21 | 88 ± 19 | 88.6 +20 −18 | 1.007 |
| Ismenius Lacus | CCF | all | 120-230 | 62 | 194 ± 24 | 197 +26 −24 | 1.013 |
| Ismenius Lacus | LDA | fresh | 50-150 | 104 | 2.9 ± 0.28 | 2.93 +0.3 −0.28 | 1.011 |
| Ismenius Lacus | LDA | fresh | 200-480 | 10 | 21.5 ± 6.55 | 21.6 +7.3 −6 | 1.006 |
| Ismenius Lacus | LDA | fresh+partial | 70-130 | 267 | 23.1 ± 1.4 | 23.3 +1.5 −1.4 | 1.007 |
| Ismenius Lacus | LDA | fresh+partial | 150-480 | 63 | 48 ± 6 | 48.8 +6.4 −5.9 | 1.017 |
| Ismenius Lacus | LDA | all | 150-750 | 293 | 220 ± 13 | 222 +13 −13 | 1.009 |
| Ismenius Lacus | LVF | fresh | 50-90 | 33 | 2.58 ± 0.45 | 2.65 +0.48 −0.43 | 1.025 |
| Ismenius Lacus | LVF | fresh | 105-300 | 39 | 23.7 ± 3.8 | 24.2 +4 −3.6 | 1.021 |
| Ismenius Lacus | LVF | fresh+partial | 100-500 | 147 | 75 ± 6 | 75.5 +6.4 −6 | 1.007 |
| Ismenius Lacus | LVF | all | 100-500 | 461 | 235 ± 11 | 236 +11 −11 | 1.005 |
| Utopia Planitia | CCF | all | 124-350 | 16 | 205 ± 50 | 206 +55 −46 | 1.005 |
| Arcadia Planitia | LDA | fresh | 85-160 | 6 | 4.6 ± 2 | 4.65 +2 −1.6 | 1.011 |
| Arcadia Planitia | LDA | fresh+partial | 60-150 | 58 | 13 ± 2 | 13.5 +1.8 −1.7 | 1.036 |
| Arcadia Planitia | LDA | fresh+partial | 200-590 | 15 | 142 ± 36 | 143 +39 −33 | 1.008 |
| Arcadia Planitia | LDA | all | 70-120 | 123 | 52 ± 5 | 52.3 +4.8 −4.6 | 1.007 |
| Arcadia Planitia | LDA | all | 150-570 | 76 | 266 ± 30 | 269 +32 −30 | 1.011 |
| Arcadia Planitia | Plains | all | 80-120 | 36 | 29 ± 5 | 30.1 +5.2 −4.7 | 1.037 |
| Arcadia Planitia | Plains | all | 400-700 | 7 | 1020 ± 365 | 1.03e+03 +4.1e+02 −3.3e+02 | 1.006 |

Second reference, another code: craterstats 3.7.1: largest relative difference over D = 12 m to 50 km: cumulative 2.2e-15, differential 0.0e+00; N(1) over 0-4 Ga 0.0e+00.

## 2. Crater size-frequency distributions

Cumulative, differential (binning-bias corrected) and R-plot presentations in pseudo-log bins match craterstats' `Cratercount.getplotdata` to 1e-6 (`tests/test_csfd.py`); craters drawn from the production function give back its differential density (pulls of mean < 0.5, width < 1.6).

## 3. Synthetic craters and shading

Topographic diffusion reproduces the exact solution for a Gaussian to 1e-9; shading of a tilted plane equals cos(i − α)/cos(i); a cast shadow in a pit of depth h is h·tan(i) long to two pixels (`tests/test_morphology.py`, `tests/test_render.py`).

## 4. Detector on synthetic brain coral terrain

Three 1 km scenes, ten craters each (30–250 m, fresh to heavily degraded), on labyrinthine ridges 2 m high with albedo and pixel noise:

| Craters | n | Precision at score 0.6 | Recall at 0.6 | Median diameter error |
|---|---|---|---|---|
| D ≥ 50 m | 24 | 1.00 | 0.92 | 1 % |
| D ≥ 80 m | 18 | 1.00 | 1.00 | 1 % |

## 5. Detector on real images: CTX crater catalogue (Francis et al. 2020)

Twelve 25 × 25 km tiles of the CTX mosaic at 12.5 m/pixel, every crater marked by six annotators (clustered), four tiles also by an expert. Stage 1: template detector. Stage 2: gradient-boosted classifier on `marscrater.features`.

Scored craters: D ≥ 100 m. Every number below comes from a tile the classifier did not see (leave one tile out over 12 tiles).

| Reference | Craters | Stage 1 only, best F1 | Stage 2, best F1 | Precision / recall at p ≥ 0.5 |
|---|---|---|---|---|
| clustered | 3398 | 0.40 | 0.55 | 0.79 / 0.41 |
| expert | 786 | 0.60 | 0.73 | 0.80 / 0.67 |

Calibration (clustered marks): fraction of candidates that are marked craters, by predicted probability.

| p | n | Marked craters |
|---|---|---|
| 0.0-0.2 | 11527 | 0.03 |
| 0.2-0.4 | 472 | 0.26 |
| 0.4-0.6 | 313 | 0.42 |
| 0.6-0.8 | 360 | 0.59 |
| 0.8-1.0 | 1234 | 0.90 |

Counts and model ages, 200 m to 1 km, per tile (human: clustered marks; automatic: the sum of probabilities, i.e. the expected number of craters):

| Tile | Human n | Automatic Σp | Human age (Ma) | Automatic age (Ma) |
|---|---|---|---|---|
| MC11E-A | 187 | 42.0 | 2136 (1984–2295) | 486 (415–564) |
| MC11E-B | 111 | 95.8 | 1271 (1154–1395) | 1100 (992–1216) |
| MC11E-C | 81 | 31.7 | 929 (830–1036) | 372 (311–441) |
| MC11E-D | 32 | 17.0 | 372 (311–441) | 201 (157–253) |
| MC11E-E | 71 | 33.2 | 816 (723–916) | 383 (321–453) |
| MC11E-F | 126 | 49.9 | 1442 (1317–1573) | 577 (499–661) |
| MC11E-G | 36 | 28.5 | 417 (352–490) | 326 (269–391) |
| MC11E-H | 49 | 9.2 | 565 (489–649) | 110 (78–149) |
| MC11E-I | 91 | 38.6 | 1043 (938–1156) | 451 (384–527) |
| MC11E-J | 37 | 43.3 | 429 (363–502) | 497 (426–576) |
| MC11E-K | 34 | 16.9 | 395 (331–465) | 201 (157–253) |
| MC11E-L | 93 | 47.8 | 1066 (960–1180) | 554 (478–637) |

### 5a. Counts corrected for completeness

The sum of probabilities misses craters the first stage never proposed. Each tile's count is therefore multiplied, bin by bin in diameter (√2 bins), by the ratio of human count to the sum of probabilities on the other eleven tiles: the tile is left out of both the classifier and the correction.

| Range | Tiles | Σp / human (median) | Corrected / human (median) | Range over tiles | Scatter (dex) |
|---|---|---|---|---|---|
| 100-400 m | 12 | 0.59 | 1.17 | 0.28–4.15 | 0.28 |
| 200-800 m | 12 | 0.48 | 0.99 | 0.39–2.68 | 0.24 |

So corrected counts are unbiased on average, but on one 25 km tile they scatter by a factor of about 1.7 (0.24 dex) about the human count, and model ages, which scale nearly with the count, by as much. Figure: `docs/figures/ctx_counts.png`.

### 5b. Matching an expert: the classifier beside six annotators

Craters ≥ 100 m on the four tiles that have an expert's marks and each annotator's own marks. F1 against the expert; count over the expert's count.

| Tile | Annotators' F1 (min–median–max) | Annotators' count ratio (min–max) | Classifier F1 (p ≥ 0.5) | Classifier Σp / expert |
|---|---|---|---|---|
| MC11E-D | 0.65–0.76–0.82 | 0.69–1.89 | 0.66 | 0.85 |
| MC11E-F | 0.75–0.80–0.85 | 0.81–1.15 | 0.66 | 0.61 |
| MC11E-K | 0.64–0.74–0.90 | 0.54–1.42 | 0.77 | 0.75 |
| MC11E-L | 0.44–0.66–0.86 | 0.52–1.22 | 0.76 | 0.93 |

On K and L the classifier agrees with the expert as well as the median annotator; on D it equals the weakest annotator and on F it falls below all six. It undercounts on every tile, where single annotators scatter both ways: their counts differ by almost a factor of three on tile D. Figure: `docs/figures/ctx_vs_annotators.png`.

## 6. Detections and depth on brain coral terrain: HiRISE DTMs

Each detection on the orthoimage is measured in the stereo DTM of the same scene. A bowl is rim-to-floor d/D ≥ 0.03; random circles of the same sizes give the chance level, which is high on brain coral terrain because its cells are closed depressions of crater size. Photoclinometric d/D uses I/F and a sky-light fraction of 0.2 fitted on PSP_001410_2210 (so that scene is not an independent test of the depth scale; ESP_016287_2205 is).

| Observation | Sun (inc., az.) | Detections ≥ 0.7: bowl in DTM | Random circles: bowl | 50–100 m ≥ 0.6: bowl | d/D image vs DTM (n, r, median ratio) | Grade agreement |
|---|---|---|---|---|---|---|
| ESP_016287_2205_RED | 43°, 247° | 0.852 (n=61) | 0.122 | 0.687 (chance 0.073) | 80, 0.604, 0.639 | 0.938 |
| PSP_001410_2210_RED | 49°, 257° | 0.96 (n=846) | 0.127 | 0.855 (chance 0.058) | 317, 0.58, 0.921 | 0.959 |

The bowl test is a weak test of precision on brain coral terrain: its cells are closed depressions of crater size, and the detector's circles sit on them rather than at random. A direct look disagrees with it: on a 2 × 2 km crop of ESP_016287_2205 the template stage gives 204 circles of score ≥ 0.5 (17 of them ≥ 100 m), where the crater densities of Morgan et al. (2025) Table 1 predict 0 to 2 craters ≥ 100 m; most circles are cells and mounds. The CTX-trained classifier keeps 5 of 622 candidates there: it does not carry over from 12.5 m/pixel CTX to 2 m/pixel HiRISE. Figure: `docs/figures/hirise_example.png`. Counting on HiRISE needs HiRISE labels (the Analyze page's review tool writes them).

### 6a. Labels from stereo topography, eight scenes

`marscrater.topography` reads each candidate's circle in the DTM along 16 radial lines: a crater has a rim raised above both its floor and the ground outside on ≥ 75 % of them, or (a crater whose rim has diffused away) a closed circular bowl of its size. Tested first on synthetic rimmed and diffused craters, slopes, troughs and brain coral relief (`tests/test_topography.py`). Chance: the same test at random places with the same sizes. Scenes: `scripts/fetch_hirise.py` (HiRISE PDS); candidates and labels: `scripts/hirise_labels.py candidates`, then `summary`.

| Scene | Terrain | Area (km²) | 40–100 m: crater by DTM (chance) | 100–200 m: crater by DTM (chance) | DTM craters ≥ 100 m per km² |
|---|---|---|---|---|---|
| ESP_016287_2205 | Lineated valley floor north of Arabia | 78.2 | 0.291 (0.067) | 0.091 (0.003) | 0.69 |
| ESP_033653_2225 | Ice-rich lobate debris apron | 70.1 | 0.14 (0.026) | 0.041 (0.001) | 0.40 |
| ESP_036118_2120 | Concentric crater fill, NE Arabia Terra | 40.1 | 0.09 (0.009) | 0.058 (0.004) | 1.10 |
| ESP_042725_2210 | Lineated valley floor north of Arabia | 96.4 | 0.145 (0.027) | 0.175 (0.008) | 1.18 |
| ESP_062519_2210 | Lineated valley floor north of Arabia | 44.9 | 0.234 (0.043) | 0.08 (0.004) | 0.78 |
| ESP_079099_2240 | Concentric crater fill | 40.8 | 0.104 (0.015) | 0.027 (0.0) | 0.37 |
| PSP_001410_2210 | Layered deposits in a crater, Utopia Planitia | 60.1 | 0.111 (0.019) | 0.026 (0.001) | 0.43 |
| PSP_007795_2175 | Lineated valley fill, Deuteronilus Mensae | 142.6 | 0.048 (0.016) | 0.014 (0.001) | 0.21 |

Check by eye of DTM-labelled craters (`data/reference/visual_check.csv`; Claude, looking at the image and the DTM shading side by side; a second look by a geologist is pending):

| Sample | DTM craters checked | Craters by eye | Cannot tell | Not craters |
|---|---|---|---|---|
| ESP_016287_2205 100-1000 m | 16 | 2 | 4 | 10 |
| PSP_001410_2210 40-100 m | 9 | 1 | 0 | 8 |
| PSP_001410_2210 100-1000 m | 19 | 13 | 4 | 2 |

Image classifier trained on the DTM labels (image features), leave one scene out: pooled precision 0.483, recall 0.313 at p ≥ 0.5 against the held-out scene's DTM labels. Since those labels are themselves wrong on brain coral, this measures how well the image recovers the DTM test, not crater precision.

The DTM test beats chance by a factor of 5 to 50, but a look at its craters shows that on dense brain coral the cells round a candidate make a rim of their own: below 100 m it is not a crater test there, and above 100 m it is good on smooth ground and poor on brain coral. The densities above are therefore upper limits. Labels by people are the way on: the Analyze page's Label HiRISE tab shows 1,140 candidates of these eight scenes ≥ 80 m (DTM verdict hidden), and `hirise_labels.py train --labels` retrains on them.

### 6b. Against labels by people

Labels made in the Label HiRISE tab (`data/reference/hirise_labels/`; candidates ≥ 80 m, DTM verdict hidden; round 1 random with half of them DTM craters, later rounds most likely first plus a random fifth). Two models, trained on people's labels only: image features alone (for images without a DTM) and image + DTM (`marscrater.topography`: morphometry, the azimuthal-mean profile and its spread, measured depth, all divided by D). Each scene is scored by models trained on the other scenes: `scripts/hirise_labels.py rank --labels`. Measured d/D: rim crest to floor over the fitted rim diameter (`measure_crater`, within 5 % on analytic craters, `tests/test_topography.py`).

| Scene | Labelled | Craters | DTM test: precision, recall | Image only: ROC area, top 10 | Image + DTM: ROC area, top 10 | Measured d/D of the craters (median, 10–90 %) |
|---|---|---|---|---|---|---|
| ESP_016287_2205 | 271 | 21 | 0.068, 0.238 | 0.852, 0.3 | 0.894, 0.8 | 0.03 (0.019–0.044) |
| ESP_033653_2225 | 139 | 8 | 0.167, 1.0 | 0.775, 0.2 | 0.838, 0.6 | 0.033 (0.016–0.063) |
| ESP_062519_2210 | 139 | 2 | 0.031, 0.5 | 0.639, 0.1 | 0.989, 0.2 | 0.052 (0.031–0.073) |
| PSP_001410_2210 | 132 | 12 | 0.267, 0.333 | 0.817, 0.4 | 0.784, 0.2 | 0.029 (0.014–0.063) |

Pooled over the held-out scenes:

| Model | ROC area | Craters in top 50 | Precision, recall at p ≥ 0.3 | at p ≥ 0.5 |
|---|---|---|---|---|
| image | 0.79 | 0.26 | 0.2, 0.047 | 0.222, 0.047 |
| image+dtm | 0.839 | 0.44 | 0.667, 0.233 | 0.615, 0.186 |

The DTM test called none of the craters people found "not" (round 2 showed its "not" candidates only in the random fifth, so that is a weak test), but it calls more than half of them "unsure" (25 of 43; recall of its "crater" 0.24 to 1.0 by scene), and most of what it calls a crater is not one: it is at best a pre-filter, not a count. The DTM inputs raise the model's precision well above the image alone; both still miss most craters at a usable threshold, so neither gives counts yet. The labelled candidates were partly chosen by earlier models, so they are not a random sample of the scenes.

### 6c. CTX on brain coral: Deuteronilus and Protonilus Mensae

The USGS block-adjusted CTX mosaics of the exploration zones (about 5 m/pixel) read by HTTP range (`scripts/ctx_mosaic.py`). Brain coral: the Brain Coral Network's vetted tiles in 84 HiRISE images, moved onto CTX by registering each image's map-projected browse to the mosaic (`scripts/ctx_coral.py register`: masked normalized cross-correlation at 10 m; shifts of 350–650 m, mostly north; 58 images registered with a distinct peak). Candidates ≥ 50 m inside the brain coral (one tile in from its edge) and from one tile to 1 km outside it; 15 images hold 120 km² of brain coral and 278 km² around it. Labels: the Label tab's CTX sets (`data/reference/ctx_labels/`), the CTX mosaic beside the registered HiRISE browse; the first set was 80 % most likely and 20 % random, the count set every candidate the ranking could not rule out plus 15 random ones per image.

Pooled over 15 images, each scored by models that never saw its labels (1315 labelled candidates, 107 craters):

| Model | ROC area | Craters in top 50 | Top 100 | Precision at 50 % / 80 % / 90 % of craters |
|---|---|---|---|---|
| CTX catalogue only (Francis et al. 2020) | 0.888 | 70% | 53% | 0.53 / 0.29 / 0.20 |
| First look: CTX, catalogue + people's labels of the other images | 0.959 | 96% | 75% | 0.95 / 0.61 / 0.33 |
| Second look alone: HiRISE browse, people's labels | 0.861 | 76% | 53% | 0.53 / 0.24 / 0.12 |
| Both looks (log odds added) | 0.956 | 94% | 73% | 0.92 / 0.59 / 0.39 |

The second look measures the same features in the image's HiRISE browse (about 3.7 m/pixel, the RDR label's sun), at the place near the registered position (within 20 m or D/5) where the crater templates correlate best (`recentre`, tested on a synthetic crater moved 16–20 m off). It is computed for candidates with a first-look p ≥ 0.02 and every labelled one. Below the threshold: p<0.02: 12 craters among 1082 labelled; p<0.05: 15 craters among 1141 labelled; p<0.1: 25 craters among 1177 labelled. Share of craters by combined p: 0-0.05: 1% of 1141 (mean p 0.003), 0.05-0.2: 28% of 67 (mean p 0.103), 0.2-0.5: 32% of 31 (mean p 0.308), 0.5-0.8: 57% of 21 (mean p 0.646), 0.8-1: 93% of 55 (mean p 0.968). The labelled candidates were chosen by earlier rankings, so these numbers describe the ranking on the kind of candidate people are shown, not on all candidates.

### 6d. Crater counts on brain coral from CTX, against Morgan et al. (2025)

Craters people marked on CTX (one per crater, ≥ 50 m) on 101.7 km² of brain coral and 253.2 km² around it (images of the same ground merged into one site: 12 sites from 15 images; summed per image the areas were 119.7 and 278.4 km², a merged site taking its largest image's area and every crater marked in any of its images, so its density leans high), in the diameter ranges of Morgan et al. (2025) Table 1 (Ismenius Lacus, which these images lie in). 0 craters graded so far, so only the rows for all craters compare like with like; for the fresh rows the count below is every marked crater, an upper limit on the fresh ones.

| Landform | Population | D (m) | Morgan: n / km², age (Ma) | Brain coral (CTX): n, age (Ma, 16–84 %) | Around: n, age (Ma) |
|---|---|---|---|---|---|
| CCF | fresh (all marked) | 50–105 | 14 / 491 = 0.029, 3.3 ± 0.9 | 28 (0.275/km²), 31.3 (25.8–37.5) | 39, 17.4 |
| CCF | fresh (all marked) | 140–280 | 6 / 491 = 0.012, 33.0 ± 12.0 | 2 (0.020/km²), 64.4 (33–112) | 9, 93.6 |
| CCF | fresh+partial (all marked) | 100–130 | 10 / 491 = 0.020, 30.0 ± 9.0 | 2 (0.020/km²), 36.9 (18.9–64.1) | 9, 53.7 |
| CCF | fresh+partial (all marked) | 130–240 | 21 / 491 = 0.043, 88.0 ± 19.0 | 2 (0.020/km²), 52.8 (27–91.6) | 11, 92.6 |
| CCF | all | 120–230 | 62 / 491 = 0.126, 194.0 ± 24.0 | 4 (0.039/km²), 70.7 (43–108) | 17, 107 |
| LDA | fresh (all marked) | 50–150 | 104 / 3665 = 0.028, 2.9 ± 0.28 | 31 (0.305/km²), 31.9 (26.6–38) | 51, 20.9 |
| LDA | fresh (all marked) | 200–480 | 10 / 3665 = 0.003, 21.5 ± 6.55 | 1 (0.010/km²), 123 (51.8–241) | 9, 284 |
| LDA | fresh+partial (all marked) | 70–130 | 267 / 3665 = 0.073, 23.1 ± 1.4 | 9 (0.088/km²), 30.3 (21.6–41.1) | 23, 29.8 |
| LDA | fresh+partial (all marked) | 150–480 | 63 / 3665 = 0.017, 48.0 ± 6.0 | 2 (0.020/km²), 73.9 (37.8–128) | 16, 185 |
| LDA | all | 150–750 | 293 / 3665 = 0.080, 220.0 ± 13.0 | 2 (0.020/km²), 72.8 (37.2–126) | 19, 215 |
| LVF | fresh (all marked) | 50–90 | 33 / 1527 = 0.022, 2.58 ± 0.45 | 26 (0.256/km²), 31.5 (25.8–37.9) | 36, 17.4 |
| LVF | fresh (all marked) | 105–300 | 39 / 1527 = 0.025, 23.7 ± 3.8 | 5 (0.049/km²), 51.9 (33.2–76.8) | 21, 79.7 |
| LVF | fresh+partial (all marked) | 100–500 | 147 / 1527 = 0.096, 75.0 ± 6.0 | 5 (0.049/km²), 43.5 (27.8–64.4) | 30, 94.6 |
| LVF | all | 100–500 | 461 / 1527 = 0.302, 235.0 ± 11.0 | 5 (0.049/km²), 43.5 (27.8–64.4) | 30, 94.6 |

Completeness: 0 craters among 222 unlabelled candidates drawn at random and labelled since (share under 1.34% at 95 %), so at most 76 craters are missed among the 5678 unlabelled candidates on brain coral and 177 around it. Not measured: craters the detector never proposed (no complete independent count).

By latitude, every marked crater (graded or not), sites split at 41° N. The two bands are also two places (Deuteronilus near 22–25° E, Protonilus near 46–50° E), so latitude and place are not separated. p: exact binomial chance of a north/south split at least this uneven if both bands had the same density.

| Ground | D (m) | South: n / km², age (Ma) | North: n / km², age (Ma) | p |
|---|---|---|---|---|
| Brain coral | 50-105 | 25 / 69.0, 41.3 (33.7–50) | 3 / 32.7, 12.5 (7.09–20.1) | 0.0141 |
| Brain coral | 70-130 | 6 / 69.0, 30.8 (20.4–44.2) | 3 / 32.7, 35.8 (20.3–57.6) | 1 |
| Brain coral | 130-240 | 1 / 69.0, 48.9 (20.6–96) | 1 / 32.7, 103 (43.5–203) | 0.54 |
| Around | 50-105 | 27 / 80.2, 38.4 (31.5–46.1) | 12 / 173.1, 8.14 (6.06–10.6) | < 0.0001 |
| Around | 70-130 | 8 / 80.2, 34.5 (24.1–47.5) | 15 / 173.1, 28.8 (22.2–36.7) | 0.823 |
| Around | 130-240 | 4 / 80.2, 117 (71.2–179) | 7 / 173.1, 89 (60.7–125) | 0.751 |

![](figures/small_craters_latitude.png)

Per site (figure; `docs/figures/small_craters_latitude.csv`), the 50–105 m craters drop between 39.8° N and 40.6° N, inside Deuteronilus and in the same labelling round, and stay low through Protonilus. The climate model's freeze-thaw history (copied from Mars-Liquid-Water-Climatology, `data/reference/freeze_thaw_history.csv`; Laskar et al. 2004 obliquity, 1° grid) steps from about 0.1 % to 3 % of the last 5 Myr near 40° N. A candidate link, not a result: the northern sites were labelled in a later round, which a blind re-check (label set `CTX_recheck`, plan in `data/reference/ctx_labels/recheck_r1_plan.json`) tests; images nobody has labelled (ESP_045937_2190, ESP_048851_2190, ESP_051264_2195) are left out of every count.

### 6e. Open datasets, topography and resolution

Open sets turned into candidates (`scripts/open_sets.py`): DoMars16k 43693 (873 craters; all craters, 2619 non-craters drawn at random), HiRISE landmarks v3.2 4414 (593 craters). Scored on the 1315 people's CTX labels (107 craters, 15 images), each image held out; the second look here uses the image features only (the ranking also gives it D, region and offset).

| Training | CTX look ROC | Browse look ROC | Both: ROC, top 50, precision at 50 % |
|---|---|---|---|
| Catalogue + people (no open set) | 0.914 | 0.828 | 0.917, 90%, 0.88 |
| + DoMars16k in the CTX look | 0.928 | 0.828 | 0.921, 90%, 0.84 |
| + HiRISE landmarks in the browse look | 0.914 | 0.842 | 0.92, 90%, 0.81 |
| + both, weight 0.2 | 0.917 | 0.84 | 0.916, 94%, 0.84 |
| No open set, without the pixel-size feature | 0.919 | 0.827 | 0.918, 88%, 0.85 |

With 107 craters a ROC area is uncertain by about 0.015, so the open sets help each look alone a little and leave the combined ranking unchanged; they are not used in the ranking. The pixel-size feature can be dropped at no cost.

Resolution: people's HiRISE labels (681, 43 craters; pixels 1.0 m, 2.0 m), each scene held out.

| Trained on | ROC (all features) | ROC (without pixel size) |
|---|---|---|
| CTX only (5–6 m/px) | 0.732 | 0.73 |
| CTX and the other HiRISE scenes | 0.75 | 0.726 |
| The other HiRISE scenes only | 0.79 | 0.785 |

A CTX-trained model ranks HiRISE candidates better than chance but worse than one trained on HiRISE, and adding CTX to HiRISE training does not help: the image features are scale-free, but brain coral looks different at 1 m than at 5 m. Each resolution keeps its own model.

Topography (figure `docs/figures/model_comparison.png`): on HiRISE the stereo DTM lifts the ROC area from 0.78 to 0.82 and the top 50 from 26 % to 44 % craters (`hirise_labels.py rank`). On CTX, MESA's 18 m DEM adds nothing: alone it ranks at chance and with the two looks the area falls slightly (section 6c's JSON, `mesa_alone`, `both_looks_and_mesa`). Labelled craters ≥ 150 m find their deepest point in MESA 20–90 m (one 200 m) from their CTX position with bowls only 1–2 % of D deep there, so the DEM is registered but too smooth for these craters.

### 6f. What the images can show: size limits and observational bias

| Image | Pixel | Smallest crater counted | Why |
|---|---|---|---|
| CTX mosaics (USGS 2016) | 5 m | 50 m | the detector needs about 10 pixels across a crater |
| HiRISE browse | 3.5–4.5 m | 50 m | the same 10–14 pixels; label sets `BR_<lat>N` |
| HiRISE RED | 0.25–0.5 m | 20 m in the DTM scenes | the HiRISE model is the weakest (section 6b) |

On the CTX benchmark (Francis et al. 2020, six annotators, held out by tile) the human count over the classifier's expected count does not fall near the limit (8–11 px: 1.6, 11–16 px: 2.7, 16–23 px: 2.1, 23–32 px: 2.0; pixels across), so the classifier loses no more small craters than large ones there. That benchmark is one mosaic under one sun. Whether a 10–14 pixel crater is seen, by the detector or by a person, also depends on the sun's incidence, the image's contrast and haze, which differ between images and so between places. A difference seen only at 50–70 m, like the north–south one in 6d, is in the size range most exposed to this; 70 m and larger craters show none. Craters under 50 m, the ones that would date the last few Myr, are not counted from CTX at all. Rocks are a separate limit: HiRISE resolves boulders of about 1 m (4 pixels at 0.25 m), so rock counts say nothing about smaller clasts.

### 6g. The rock classifier's patch preprocessing in the crater classifier

`scripts/preprocess_check.py`: 1315 CTX candidates people labelled (107 craters, 15 images), each image left out, people's labels only. A patch is a square of w crater diameters resampled to 16 × 16: plain (min–max), standardized as the rock classifier does ((x − mean) / (1 + std), Mars-Rock-Detector trainer.py), or standardized and turned so the sun comes from one side.

| Inputs | ROC area | Craters in top 50 | Precision at recall 0.5 | at 0.8 |
|---|---|---|---|---|
| features+patch_std_w3 | 0.927 | 80% | 0.69 | 0.43 |
| features+patch_plain_w4 | 0.926 | 88% | 0.82 | 0.33 |
| features+patch_std_w4 | 0.923 | 82% | 0.63 | 0.46 |
| features+patch_plain_w1.5 | 0.920 | 86% | 0.64 | 0.40 |
| patch_std_w4 | 0.919 | 76% | 0.67 | 0.40 |
| features+patch_plain_w2 | 0.914 | 80% | 0.69 | 0.32 |
| features+patch_plain_w3 | 0.899 | 84% | 0.69 | 0.26 |
| patch_std_w3 | 0.897 | 72% | 0.60 | 0.30 |
| features+patch_std_w2 | 0.895 | 74% | 0.53 | 0.32 |
| features+patch_std_w1.5 | 0.891 | 74% | 0.55 | 0.27 |
| template_features | 0.883 | 76% | 0.55 | 0.26 |
| features+patch_std_sun_w1.5 | 0.865 | 70% | 0.46 | 0.23 |
| patch_plain_w3 | 0.863 | 60% | 0.39 | 0.21 |
| patch_std_w2 | 0.860 | 72% | 0.40 | 0.18 |
| patch_plain_w4 | 0.852 | 50% | 0.40 | 0.23 |
| features+patch_std_sun_w2 | 0.851 | 66% | 0.40 | 0.24 |
| features+patch_std_sun_w3 | 0.851 | 62% | 0.34 | 0.21 |
| features+patch_std_sun_w4 | 0.830 | 52% | 0.34 | 0.20 |
| patch_std_w1.5 | 0.829 | 58% | 0.34 | 0.18 |
| patch_plain_w2 | 0.829 | 44% | 0.30 | 0.18 |
| patch_plain_w1.5 | 0.820 | 54% | 0.22 | 0.17 |
| patch_std_sun_w4 | 0.724 | 44% | 0.24 | 0.11 |
| patch_std_sun_w3 | 0.680 | 40% | 0.20 | 0.09 |
| patch_std_sun_w2 | 0.652 | 32% | 0.16 | 0.09 |
| patch_std_sun_w1.5 | 0.580 | 26% | 0.10 | 0.08 |

Standardized patches of 3–4 diameters, added to the template features, lift the ROC area and the precision at high recall; the patch at 4 diameters alone beats the template features. Turning patches to the sun made every model worse: the CTX mosaic's sun azimuth is estimated per image (`estimate_sun_azimuth`), and a wrong one scrambles the patches, so this variant is not evidence against aligning to a known sun.

The CTX ranking's first look and the browser's CTX model now take the patch at 4 diameters (16×16 cells, `marscrater.features.patch_features`; the browser's port equals it to 1e-9, `web/test/patch.test.mjs`). Held out by image, the first look now has ROC 0.959 and precision 0.61 at 80% recall (`docs/validation/ctx_coral_check.json`; 0.928 and 0.37 without the patch, `rank --no-patch`, `ctx_coral_check_nopatch.json`).

## 7. Degradation (image-based d/D) on synthetic craters

| Case | n | Median |image d/D ÷ true − 1| | Pearson r |
|---|---|---|---|
| isolated, known haze | 16 | 1 % | 1.00 |
| brain-coral texture, albedo and pixel noise | 16 | 2 % | 1.00 |

## 8. Browser port

The Analyze page runs a JavaScript port of the detector, the candidate features and the classifier. `web/test/detect.test.mjs` compares it with the Python package on two synthetic scenes written by `scripts/make_web_reference.py` (one at the native scale, one needing upsampling): templates to 1e-9, every detection's centre and diameter to 1e-6, score to 1e-8, every feature to 1e-7 relative and every probability to 1e-9. Splitting the image into tiles or among workers gives the same detections. The label and TIFF readers are checked against the Python script's sun angles and PIL-written files (`web/test/readers.test.mjs`); the ages against Table 1 (`web/test/chronology.test.mjs`).

## Not validated

- The grade boundaries (fresh ≥ 75 % and heavy < 50 % of the fresh 1:5 depth) follow the wording of Morgan et al. (2025) but have not been compared with their hand grades (not public).
- No automatic count has been compared with a hand count on HiRISE images of brain coral terrain: the CTX catalogue covers 50 m to km craters at 12.5 m/pixel on other terrain. On HiRISE brain coral neither stage is usable for counts yet (section 6); the DTM test is not a crater test on brain coral below 100 m (section 6a).
- The completeness correction is measured on CTX at 12.5 m/pixel; the Analyze page applies it by diameter in pixels to other images, which assumes completeness depends on resolution only.
- CTX tiles have no illumination metadata: each tile's sun azimuth is fitted to the marked craters and the incidence assumed to be 55°.
- DTM d/D below about 30 m rests on few DTM posts (1–2 m spacing) and is biased shallow.
- Model ages from automatic counts have not been checked against a published age of the same area. The CTX counts of section 6d are people's counts on candidates the classifier proposed, over 120 km² (Morgan et al. counted 6602 km² on HiRISE), and are not graded yet.
- No HiRISE age yet. On a 4 Ma surface the production function expects 0.04 craters ≥ 50 m and 0.0014 ≥ 150 m per km², so one scene's 15–40 km² of brain coral holds about one crater ≥ 50 m; an age needs counts pooled over many scenes (Morgan et al. 2025: 158 images, 6602 km²). `scripts/hirise_labels.py count` (people's labels, brain coral masks) is ready for that and marks a scene whose candidates are not all labelled.
- Image-based d/D is checked on two DTM scenes only, nearly all of whose craters are heavily degraded; fresh craters are too few there to test the fresh grade.
