# Model card — `ecustfd-fpb-dinov2s-portion-v4` + `ecustfd-fpb-dinov2s-detector-v1`

Trained 2026-11-11/12 on ECUSTFD-resized `59603e70` and Food Portion Benchmark (FPB) `53fcacf4`, energy densities
`usda-fdc-2026-11-12-v4`.
Artifacts: `artifacts/models/portion-model.json` + `.npz` and `artifacts/models/food-detector.json` + `.npz`
(metadata as JSON, weights as plain arrays, no pickle).

## Intended use

Research on probabilistic calorie and portion-mass estimation from one photo: the foods on it are detected, and each
gets a class, a mass and a calorie distribution; the photo gets totals. Covered foods: whole foods next to a one-yuan
coin (ECUSTFD classes) and plated dishes, drinks and snacks without a scale reference (FPB classes).
Not for medical, dietary or commercial use; FPB is licensed CC BY-NC 4.0.

## Model

| Component | Detail |
|---|---|
| Backbone | `facebook/dinov2-small` at revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`, frozen, shared by the detector and the portion model |
| Detector input | Frame resized to 518 px on the longer side and padded to a square; 37 x 37 patch tokens |
| Detector head | 1x1 convolution + pixel shuffle to a 74 x 74 grid, two 3x3 convolutions (128 channels, group norm), then per cell: two class heat-maps (food, coin) and log distances to the four box sides. About 0.5 M trained parameters |
| Detector training | Cells within 1.5 cells of a box centre are positives (smaller box wins overlaps); focal loss + 2 x GIoU loss; AdamW, one-cycle schedule, 8 epochs, batch 16, no augmentation (tokens are cached) |
| Detector decoding | Sigmoid score ≥ threshold, per-class NMS at IoU 0.3, at most one coin. Thresholds maximise validation F1: food 0.24, coin 0.48 |
| Crop embedding | 224 px square crop around the food box with a 15 % margin; embedding = [CLS, mean patch token] (768-d) |
| Classifier | Class-balanced L2 multinomial logistic regression (`C = 0.1`) on standardized embeddings, 153 classes (19 ECUSTFD + 134 FPB), temperature-scaled per mode |
| Mass regressor | Ridge on log mass; inputs: geometry, out-of-fold class probabilities, class x log-size (scaled mode), embedding; per-block penalties 1e-4 / 1e-3 / 0.1. One regressor per data source, blended by the probability that the food belongs to a class of that source |
| Geometry (`scaled`) | Food box width, height, area, equivalent volume in mm via the coin's longer side (25 mm); coin flatness; aspect ratio |
| Geometry (`box`) | Box width and height as fractions of the frame, aspect ratio |
| Predictive distribution | 10 000 draws per food: class ~ calibrated probabilities; log mass = prediction + held-out residual (class-specific with probability n/(n+5), otherwise pooled within the data source); energy density ~ mean-preserving lognormal, CV 5 % for reviewed entries and 25 % for proxy entries |
| Photo total | Sum of the per-food draws (foods treated as independent) for calories and for mass |
| Multi-view | Probabilities and log mass are averaged over frames of one food item; the residual pool is built from random pairs of out-of-fold frames |
| Modes | `scaled` (food box + coin; ECUSTFD classes only), `box` (food box), `image` (whole frame). The detector selects `scaled` when it finds a coin, `box` otherwise, and falls back to `image` when it finds no food |

The portion heads are unchanged from v3; v4 differs in the energy-density table (all 153 classes), the per-class
density spread and the metadata.

## Data and protocol

| Item | ECUSTFD | Food Portion Benchmark |
|---|---|---|
| Images used | 2 978 | 13 626 of 14 076 (450 byte-identical repeats dropped; 1 label file has no image) |
| Food items with box and measured mass | 3 085 | 21 350 (1 937 items have no recorded weight, 2 have a degenerate box) |
| Leakage unit | source portion (file-name id) | weighed dish: class + grams |
| Portions: train / validation / test | 91 / 34 / 35 | 438 / 135 / 144 |
| Classes: reviewed energy density / proxy | 16 / 3 | 34 / 100 |
| Scale reference | annotated coin (4 items without) | none annotated |
| Detector frames: train / validation / held out | 2 141 / 472 / 365 | 8 752 / 2 472 / 2 400 |
| Detector frames actually used: train / validation | 932 / 172 | 3 568 / 628 |

| Protocol item | Value |
|---|---|
| Portion split | Greedy class-balanced assignment of whole portions per source, seed 42, 70/15/15 target; identical to v1–v3. FPB's published split is not used: 70 % of its weighed dishes appear on more than one side |
| Detector split | By frame: a frame showing any test portion is held out; otherwise any validation portion makes it a validation frame; only the rest train the detector. So no held-out frame and no test portion was seen by the detector |
| Detector subset | 4 500 training and 800 validation frames (seed 42): 20 % single-food ECUSTFD frames, then every multi-food frame, then single-food FPB frames. The limit is compute (5.6 GB of cached tokens) |
| Class names | FPB `bread`, `bun`, `egg` → `rye_bread`, `sweet_bun`, `fried_egg` (different foods than the ECUSTFD classes); two typos corrected |
| Portion fitting | Heads on train + validation of both sources; temperature and residual pools from 5-fold group-wise cross-fitting inside those splits; hyper-parameters unchanged since v2 |
| Detector choices made on validation | Score thresholds, and the NMS threshold: 0.6 was configured for training; re-scoring the trained head on the validation frames gave F1 0.72 / 0.77 / 0.80 / 0.82 / 0.84 / 0.84 at IoU 0.7 / 0.6 / 0.5 / 0.4 / 0.3 / 0.2, so 0.3 was adopted. The head was not retrained; `fit-detector` with the committed config reproduces the same procedure |
| Energy densities | USDA FoodData Central, nutrient 1008, read from the website search on 2026-11-11/12. 50 classes map to the food itself; 103 are flagged `approximate: true` (nearest generic food) |
| Test use | The portion test splits were scored once per version (v4 only changes the calorie labels). The photo evaluation ran once, after thresholds and NMS were fixed |
| Cross-validation | Grouped 5-fold over all portions of both sources, full refit of the portion model per fold. The detector is not cross-validated |

## Verified results

Produced by `evaluate-portion` and `evaluate-photo` on 2026-11-12; see `artifacts/runs/portion-test-metrics.json`,
`photo-test-metrics.json` and `detector-validation.json`.
Brackets: 95 % percentile cluster bootstrap over portions (2 000 resamples).

### Detector, validation frames

| Class | Objects | AP@0.5 | Precision / recall at the chosen threshold |
|---|---|---|---|
| Food, both sources | 2 340 | 0.80 | 86.8 % / 81.7 % |
| Food, ECUSTFD | 184 | 0.98 | 94.7 % / 97.8 % |
| Food, FPB (all 628 frames are multi-food) | 2 156 | 0.78 | 86.1 % / 80.5 % |
| Coin | 171 | 0.95 | 97.1 % / 97.1 % |

### Whole photo on held-out frames

| Metric | ECUSTFD (365 frames, 424 foods) | FPB (2 400 frames, 4 828 foods) |
|---|---|---|
| Food recall / precision (IoU ≥ 0.5) | 97.4 % / 97.4 % | 90.8 % / 91.9 % |
| – single-food frames | 97.7 % / 97.7 % (306) | 96.4 % / 96.2 % (1 405) |
| – multi-food frames | 96.6 % / 96.6 % (59) | 88.6 % / 90.1 % (995) |
| Exact food count per frame | 95.1 % | 85.3 % (multi-food: 69.7 %) |
| Frames with no food detected | 1.6 % | 1.2 % |
| Mean IoU of matched boxes | 0.84 | 0.78 |
| Coin recall / precision | 96.7 % / 98.1 % | no coin annotated; no coin detected |
| Detected test foods: accuracy | 99.0 % (413) | 86.2 % (2 530) |
| Detected test foods: mass MAE (median APE) | 14.0 g (9.0 %) | 65.3 g (25.9 %) |
| Detected test foods: calorie MAE (median APE) | 14.5 kcal (10.1 %) | 130.8 kcal (28.8 %) |

Photo totals, on frames whose every annotated food is a weighed test portion:

| Photo totals | ECUSTFD (365 frames, 35 portions) | FPB (1 467 frames, 126 portions) | FPB multi-food (62 frames, 23 portions) |
|---|---|---|---|
| Mean truth | 151 g, 129 kcal | 226 g, 417 kcal | 359 g, 768 kcal |
| Total mass MAE (median APE) | 19.8 g [15.0, 25.6] (9.3 %) | 68.9 g [60.1, 77.9] (24.2 %) | 109.3 g [76.5, 157.2] (26.8 %) |
| – with annotated boxes | 12.8 g (8.3 %) | 60.0 g (22.8 %) | 98.9 g (30.6 %) |
| Total calorie MAE (median APE) | 21.5 kcal [16.8, 26.5] (10.7 %) | 135.9 kcal [115.3, 158.5] (26.0 %) | 237.2 kcal [159.0, 329.7] (24.5 %) |
| – with annotated boxes | 15.2 kcal (8.0 %) | 119.1 kcal (24.5 %) | 224.8 kcal (28.9 %) |
| Total calorie bias | +5.0 kcal | +1.8 kcal | +31.2 kcal |
| 90 % interval coverage, total calories | 88.8 % | 93.3 % | 87.1 % |

### Portion model with annotated boxes

| Metric (one frame) | ECUSTFD test, `scaled` (424 items, 35 portions) | FPB test, `box` (2 760 items, 144 portions) |
|---|---|---|
| Accuracy / ECE | 99.1 % / 0.007 (`box`: 0.041) | 85.5 % / 0.082 |
| Mass MAE, g | 12.4 [10.0, 15.1]; median APE 8.7 % | 65.2 [56.7, 74.5]; median APE 26.5 % |
| Mass 90 % interval coverage | 93.2 % | 87.6 % |
| Mass MAE, per-class mean with the true class given | 16.1 | 97.7 |
| Calorie MAE, kcal | 13.5 [9.3, 18.2] | 131.2 [113.6, 150.7] |
| Calorie 90 % interval coverage / CRPS | 95.3 % / 9.61 | 94.6 % / 90.96 |
| `class_prior` calorie MAE | 18.0 [12.6, 23.9] | 182.6 [150.8, 216.3] |
| Paired MAE difference vs `class_prior` | −4.5 [−7.8, −1.1] | −51.4 [−73.4, −30.4] |
| Two frames / every frame of the portion | 12.1 [8.4, 16.3] / 9.0 [6.6, 11.9] | 119.5 [102.8, 139.0] / 112.4 [95.4, 131.3] |
| Oracle class instead of predicted class | 13.2 | 122.4 |
| Other modes | `box` 17.1 [13.1, 21.4]; `image` 15.9 [12.8, 18.9] (306 items) | `image` 157.2 [135.3, 179.9] (1 405 items) |

| Grouped 5-fold cross-validation | ECUSTFD (3 081 items, 160 portions) | FPB (21 350 items, 717 portions) |
|---|---|---|
| Accuracy | 98.5 % | 75.3 % |
| Mass MAE (median APE) | 16.1 g (8.5 %) | 61.7 g (27.3 %) |
| `class_prior` calorie MAE | 19.6 [15.1, 25.1] | 170.9 [159.3, 183.2] |
| One frame | 16.1 [12.9, 20.1]; coverage 93 % | 121.8 [114.8, 129.7]; coverage 93 %; bias +21.7 |
| Two frames / every frame | 14.6 [11.3, 18.5] / 13.5 [10.5, 17.3] | 110.1 [102.6, 117.4] / 102.7 [94.5, 110.7] |
| Paired MAE difference vs `class_prior` | −3.5 [−6.0, −1.2] | −49.1 [−58.2, −40.2] |

v3 reported 13.0 kcal (test) and 15.6 kcal (cross-validation) for ECUSTFD on the 16 classes that had an energy density
then; v4 scores all 19 classes with the same heads, so 13.5 and 16.1 are not a regression. FPB calorie numbers are
not comparable with v3 at all: v3 covered 25 classes, v4 covers 134.

Validation-split classification detail (train-only fit, 3 418 FPB items, from the v3 analysis): 72.6 % top-1, 86.7 %
top-3; 53 % for boxes with a short side under 100 px, 90 % above 400 px. Most frequent confusions: pomegranate
juice → sprite, black tea → compote, almond → raisins, kefir → shubat.

## Limits and known issues

* **Calorie labels are derived**: `mass x one energy density per class`. Every calorie metric above assumes that
  table is right. ECUSTFD mass includes peel, core and shell.
* **103 of 153 energy densities are proxies** from the nearest generic USDA food (for example plov → "Beef and
  rice, no sauce", kazy → roasted horse meat, kurt → dry white cheese, okroshka → kefir). Recipes, fat content and
  brands are unknown; the true value can differ by tens of percent, and no measurement in this project checks it.
  The 25 % spread used for them is an assumption, as is the 5 % spread for reviewed entries.
* **Detector misses and duplicates.** About 9 % of FPB foods are missed and 8 % of detections are not a food box
  (mostly a second box on a food already found, or a box with IoU below 0.5). The weak cases are several foods
  touching on one plate (assorted nuts, pastries) and small distant dishes; multi-food frames get the exact count
  70 % of the time. A missed food is absent from the total, a duplicate is counted twice.
* **Crowded scenes are under-represented in detector training**: a frame with many dishes almost always shows a
  validation or test portion and is therefore excluded. Recall on training-like multi-food frames is 94 %, on
  validation frames 80 %.
* **Multi-food photo totals on FPB rest on 62 frames from 23 portions**, with up to 3 foods each. Totals for larger
  spreads were not measured.
* **Total intervals treat foods as independent.** Errors shared by all foods of a photo (camera distance, lighting)
  are not modelled; coverage on FPB multi-food frames was 87 % at a 90 % nominal level.
* **FPB recognition is far below ECUSTFD** (75 % cross-validated). Drinks of similar colour and small dishes are
  the main failures.
* **No metric scale for FPB classes.** The checkerboard marker visible in many FPB frames is not annotated; mass
  comes from appearance and box shape only and is tied to FPB's cameras, tray and tableware.
* **A coin detection switches to the `scaled` mode, which only knows the 19 ECUSTFD classes.** No coin was detected
  on the 2 400 held-out FPB frames, but a coin-like object next to an FPB dish would force a wrong class.
* **`box` mode calibration on ECUSTFD** (ECE 0.041 vs 0.007 for `scaled`): one temperature per mode is shared by
  both sources.
* **Small samples.** ECUSTFD has 2–23 portions per class; FPB typically 6 (three sizes in two sessions). 20 FPB
  classes have no test portion and 10 no validation portion.
* **Closed set.** Any other food is forced into one of 153 classes; there is no out-of-distribution rejection, and
  the detector may box non-food objects that look like food.

## Not verified

* Behaviour on any image outside the two datasets (other cameras, lighting, plates, home-cooked dishes).
* The detector on frames with more foods than the held-out frames contain, and its reproducibility bit-for-bit:
  `fit-detector` was run once; the NMS threshold in the artifact was updated by re-scoring, not by a second run.
* The demo UI after the detector was wired in: it was not launched in this session.
* Whether two FPB dishes of one class that weigh exactly the same are one physical portion (they share a group),
  and whether the same physical ECUSTFD item appears in several portions.
* Whether FPB weights exclude the tableware; the dataset card only says each food item was weighed.
* The `hf download` command in the README: the data was fetched with `huggingface_hub.snapshot_download` for the
  images and a Git checkout of the same revision for the label files.
* The pinned `sha256` of ECUSTFD in `data/raw/manifest.csv` was not recomputed; FPB has no archive checksum, only
  the dataset revision.
* `poetry install` on Python 3.12: development ran on Python 3.15 with pandas 3.1, pillow 13 and pyarrow 26.
* The USDA values were read from the FoodData Central website, not from a versioned download.
