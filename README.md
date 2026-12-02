# Food-Calorie-Estimation

Probabilistic food calorie estimation from images: a detector finds every food on the photo, a frozen vision
backbone recognises each one and estimates its mass, and a Monte Carlo simulation turns class, mass and
energy-density uncertainty into a calorie interval per food and for the whole photo.

> **Research use only.** Calories are *derived* labels (`measured mass x USDA kcal/100 g`). Both datasets are lab
> collections; ECUSTFD's licence is unresolved and the Food Portion Benchmark is CC BY-NC 4.0 (non-commercial).
> Do not use the output for medical or dietary decisions.

## Results

Portion model `ecustfd-fpb-dinov2s-portion-v4` and detector `ecustfd-fpb-dinov2s-detector-v1`, trained on two sources:

| Source | Foods | Classes | Weighed portions (train / validation / test) | Food items | Scale reference | Energy density: reviewed / proxy |
|---|---|---|---|---|---|---|
| ECUSTFD | whole fruit, eggs, bakery | 19 | 91 / 34 / 35 | 3 085 | one-yuan coin, annotated | 16 / 3 |
| Food Portion Benchmark (FPB) | plated dishes, drinks, snacks | 134 | 438 / 135 / 144 | 21 350 | none usable | 34 / 100 |

All numbers: 90 % nominal interval, 10 000 simulations; brackets are 95 % cluster-bootstrap intervals over portions.
Calorie "truth" is `measured mass x kcal/100 g of the class`, so the energy-density table is assumed correct in every
calorie metric below; for the 103 proxy classes that assumption is weak (see Known limits).

### Whole photo: detector → class → mass → calories

Held-out frames only (frames showing a test portion; the detector never trained on them). "Photo totals" use the
frames whose every annotated food is a weighed test portion.

| Metric | ECUSTFD (365 frames) | FPB (2 400 frames) |
|---|---|---|
| Foods found (recall) / detections that are a food (precision), IoU ≥ 0.5 | 97.4 % / 97.4 % | 90.8 % / 91.9 % |
| – frames with one food | 97.7 % / 97.7 % | 96.4 % / 96.2 % |
| – frames with several foods | 96.6 % / 96.6 % (59 frames) | 88.6 % / 90.1 % (995 frames) |
| Frames with exactly the right number of foods | 95.1 % | 85.3 % (69.7 % with several foods) |
| Reference coin found / detections that are the coin | 96.7 % / 98.1 % | no coin; none detected |
| Detected test foods: class accuracy | 99.0 % (413 foods) | 86.2 % (2 530 foods) |
| Detected test foods: mass MAE (median APE) | 14.0 g (9.0 %) | 65.3 g (25.9 %) |
| Detected test foods: calorie MAE (median APE) | 14.5 kcal (10.1 %) | 130.8 kcal (28.8 %) |
| **Photo total mass, MAE (median APE)** | **19.8 g [15.0, 25.6] (9.3 %)** | **68.9 g [60.1, 77.9] (24.2 %)** |
| – same frames with the annotated boxes | 12.8 g (8.3 %) | 60.0 g (22.8 %) |
| **Photo total calories, MAE (median APE)** | **21.5 kcal [16.8, 26.5] (10.7 %)** | **135.9 kcal [115.3, 158.5] (26.0 %)** |
| – same frames with the annotated boxes | 15.2 kcal (8.0 %) | 119.1 kcal (24.5 %) |
| Coverage of the 90 % interval for total calories | 89 % | 93 % |
| Photo totals, frames with several foods only | 59 frames: 26.0 g (3.9 %), 18.5 kcal (4.7 %) | 62 frames / 23 portions: 109.3 g [76.5, 157.2] (26.8 %), 237.2 kcal [159.0, 329.7] (24.5 %) |

The mean photo holds 151 g / 129 kcal on ECUSTFD and 226 g / 417 kcal on FPB (359 g / 768 kcal on FPB frames with
several foods).

### ECUSTFD with annotated boxes (food box + coin)

Locked test split, 424 food items from 35 portions (all 19 classes; v3 scored the 16 classes that had an energy
density then: 13.0 kcal).

| Model | Input | MAE, kcal | Median APE | 90 % interval coverage | Mean width, kcal | CRPS, kcal |
|---|---|---|---|---|---|---|
| `class_prior` (DINOv2 class + class portion table) | one frame | 18.0 [12.6, 23.9] | 13.6 % | 78 % | 71.5 | 11.18 |
| `portion_image` (whole frame, 306 single-item rows) | one frame | 15.9 [12.8, 18.9] | 10.8 % | 96 % | 107.4 | 11.42 |
| `portion_box` (food box) | one frame | 17.1 [13.1, 21.4] | 12.9 % | 96 % | 96.4 | 11.56 |
| **`portion_scaled`** (food box + coin) | one frame | **13.5 [9.3, 18.2]** | 8.8 % | 95 % | 78.0 | 9.61 |
| **`portion_scaled_pair`** | two frames of the portion | **12.1 [8.4, 16.3]** | 8.3 % | 97 % | 73.3 | 8.63 |
| `portion_scaled_all_frames` (42 portion items) | every frame of the portion | 9.0 [6.6, 11.9] | 7.5 % | 100 % | 66.2 | 6.33 |

| Other ECUSTFD metrics | Value |
|---|---|
| Classification accuracy / macro-F1 among all 153 classes (424 items) | 99.1 % / 0.990 |
| Expected calibration error, `scaled` / `box` | 0.007 / 0.041 |
| Mass MAE / median APE, one frame (`scaled`) | 12.4 g [10.0, 15.1] / 8.7 % |
| Mass MAE / median APE, every frame of the portion | 9.8 g [7.2, 12.3] / 6.9 % |
| Paired difference `portion_scaled` − `class_prior`, test | −4.5 kcal [−7.8, −1.1] |
| Grouped 5-fold cross-validation, `class_prior` → `portion_scaled` | 19.6 [15.1, 25.1] → 16.1 [12.9, 20.1] kcal; paired difference −3.5 [−6.0, −1.2] |
| Cross-validation, two frames / every frame | 14.6 [11.3, 18.5] / 13.5 [10.5, 17.3] kcal |
| Original RGB-histogram baseline `M3` (16-class subset, v3 run) | 46.2 kcal [34.9, 57.6] |

### Food Portion Benchmark with annotated boxes (no scale reference)

Locked test split: 2 760 food items from 144 portions the model never saw.

| Metric | Test split | Grouped 5-fold cross-validation (717 portions, 21 350 items) |
|---|---|---|
| Classification accuracy, food box (134 FPB classes among 153) | 85.5 % (macro-F1 0.827) | 75.3 % |
| Classification accuracy, whole frame (single-dish frames) | 71.2 % | – |
| Mass MAE, per-class mean with the true class given | 97.7 g (median APE 44.8 %) | – |
| **Mass MAE, food box, one frame** | **65.2 g [56.7, 74.5]** (median APE 26.5 %) | 61.7 g (median APE 27.3 %; mean portion 201 g) |
| Mass MAE, food box, every frame of the dish | 57.9 g [48.6, 68.5] (25.1 %) | – |
| Mass 90 % interval coverage, food box | 88 % [84, 91] | – |
| Calories, `class_prior` | 182.6 kcal [150.8, 216.3] | 170.9 kcal [159.3, 183.2] |
| **Calories, `portion_box`, one frame** | **131.2 kcal [113.6, 150.7]** (median APE 28.6 %, coverage 95 %) | 121.8 kcal [114.8, 129.7] (31.5 %, coverage 93 %) |
| Calories, two frames / every frame of the dish | 119.5 [102.8, 139.0] / 112.4 [95.4, 131.3] | 110.1 [102.6, 117.4] / 102.7 [94.5, 110.7] |
| Paired difference `portion_box` − `class_prior` | −51.4 kcal [−73.4, −30.4] | −49.1 kcal [−58.2, −40.2] |

How to read this honestly:

* **The whole pipeline now runs from a bare photo.** On ECUSTFD-like photos (whole foods next to the coin) the
  detector costs about 6 kcal of total error compared with hand-drawn boxes (21.5 vs 15.2 kcal). On FPB trays it
  costs about 17 kcal (136 vs 119 kcal); there the mass and energy-density errors dominate, not detection.
* **Detection is reliable for dishes on their own plate and weak for foods that touch.** Nine in ten FPB foods are
  found; the misses and duplicate boxes concentrate on assorted plates (several kinds of nuts or pastries on one
  plate) and on small, distant dishes. A missed food drops out of the total, a duplicate is counted twice.
* **FPB totals for multi-dish photos rest on 62 frames from 23 portions** – the leak-safe split leaves few photos
  whose every dish is a test portion. Treat 237 kcal (≈25 % of a 768 kcal tray) as a rough figure.
* **Mass is still the main error on FPB**: ±26 % for a typical dish with no scale reference in the frame.
* **Calories for 103 classes use a proxy energy density** (the nearest generic USDA food, e.g. "Beef and rice, no
  sauce" for plov). The evaluation cannot see that error, because the labels use the same table. The simulation
  widens those intervals (25 % spread instead of 5 %), and every such item carries `approximate_energy_density`.
* **ECUSTFD accuracy did not change**: the heads are those of v3; 13.0 → 13.5 kcal only reflects the three classes
  (bun, sachima, fried dough twist) that are scored now.
* Full numbers: `artifacts/runs/photo-test-metrics.json`, `portion-test-metrics.json`, `detector-validation.json`.
  Model details and limits: [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## How it works

```
photo ─► frozen DINOv2 ViT-S/14 patch tokens (518 px) ─► detection head ─► food boxes + coin box
                                                                               │ (or boxes from the caller)
image ─► food box crop ─► frozen DINOv2 ViT-S/14 ─► embedding ─┬─► softmax head + temperature ─► P(class)
                                                               │
food box + one-yuan coin box ─► metric geometry (mm) ──────────┴─► ridge head ─► E[log mass]
                                                                                    │
Monte Carlo: class ~ P(class), mass = exp(E[log mass] + held-out residual), density ~ lognormal(USDA value)
             calories = mass x density / 100  ─►  mean, median, 90 % interval, variance breakdown
             photo total = sum of the per-food draws  ─►  total calories and total mass with intervals
```

| Piece | Choice | Why |
|---|---|---|
| Backbone | `facebook/dinov2-small`, frozen, revision pinned | ~160 portions cannot support fine-tuning; frozen features need no GPU |
| Detector | two-class (food, coin) convolutional head on the same frozen backbone's patch tokens: per-cell heat-maps and box distances, focal + GIoU loss, NMS | No new dependency or licence; the backbone is already loaded; trains on CPU from cached tokens |
| Heads | multinomial logistic regression, ridge regression | Few parameters, deterministic, stored as plain arrays (no pickle) |
| Two sources | one classifier over all classes; one mass regressor and one fallback residual pool per source, blended by class probability | A shared regressor made ECUSTFD worse (validation log-mass error 0.21 → 0.27); the sources differ in camera distance and tableware |
| Scale | reference coin (25 mm) → millimetres per pixel | A single photo has no metric scale of its own |
| Calibration | group-wise cross-fitting on train + validation: temperature and class-aware residual pools | Intervals come from errors on portions the model never saw, and no data is set aside |
| Multi-view | mean of per-frame predictions with a two-frame residual pool | Frames of one portion have partly independent errors |
| Modes | `scaled`, `box`, `image` | Degrades gracefully when the coin or the box is unknown, with wider intervals; FPB has no annotated scale reference, so its foods are only known to `box` and `image` |

## Setup

Python ≥ 3.12. Developed on Windows 11, CPU only (Intel i7-7700).

```bash
python -m venv .venv
```

```bash
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```bash
.venv/Scripts/python -m pip install -e . pytest ruff black mypy pandas-stubs types-pyyaml
```

With Poetry: `poetry install`.

## Data

```bash
git clone https://github.com/Liang-yc/ECUSTFD-resized- data/raw/ecustfd
```

The pipeline was run on commit `59603e70c99807af46df9af3c2c507995fdd0029` (see `data/raw/manifest.csv`).

Food Portion Benchmark (11.4 GB of images and labels; the repository's model weights are not needed):

```bash
hf download issai/Food_Portion_Benchmark --repo-type dataset --revision 53fcacf4b9dbe24c1c6ffa5a2cdb9d8c502e482f --include "FPB_Dataset/RGB/*" --local-dir data/raw/fpb
```

Remove the `fpb:` section of `configs/data.yaml` to work with ECUSTFD alone. FPB's published split puts frames of
one weighed dish on both sides, so `prepare-data` ignores it: a weighed dish (class + grams) is the leakage unit,
byte-identical repeated frames are dropped, and whole dishes are assigned to train / validation / test.
FPB `bread`, `bun` and `egg` are rye bread, sweet buns and fried eggs, so they become `rye_bread`, `sweet_bun` and
`fried_egg` instead of merging with the ECUSTFD classes of the same name.

Energy densities live in `configs/energy_density.yaml`, one USDA FoodData Central entry per class, for all 153
classes. 50 entries are the food itself (fruit, nuts, drinks, rice, …). The other 103 are marked `approximate: true`:
regional or mixed dishes with no USDA entry of their own get the nearest generic food, and their simulated
energy-density spread is 25 % instead of 5 %. Replace them with your own recipes' values where you have them.

## Pipeline

Run from the repository root (`food-calorie` is installed as a console script; `python -m food_calorie_estimation.cli`
also works).

| Step | Command | Output |
|---|---|---|
| 1. Audit and split | `food-calorie prepare-data --config configs/data.yaml` | `data/processed/observations.parquet`, `artifacts/runs/data-audit.json` |
| 2. Embed (≈20 min for ECUSTFD, ≈1 h more for FPB on CPU; resumable) | `food-calorie extract-features` | `data/interim/dinov2-features.npz` |
| 3. Train | `food-calorie fit-portion` | `artifacts/models/portion-model.json` + `.npz`, `artifacts/runs/portion-validation.json` |
| 4. Evaluate (`--skip-cross-validation` for the test splits only) | `food-calorie evaluate-portion` | `artifacts/runs/portion-test-metrics.json`, `portion-test-predictions.parquet` |
| 5. Train the detector (≈1.5 h of token extraction, resumable, + ≈1 h of training on CPU; 5.6 GB token cache) | `food-calorie fit-detector` | `artifacts/models/food-detector.json` + `.npz`, `artifacts/runs/detector-validation.json` |
| 6. Evaluate the whole photo pipeline (≈1 h on CPU) | `food-calorie evaluate-photo` | `artifacts/runs/photo-test-metrics.json`, `photo-test-predictions.parquet` |
| Baseline | `food-calorie fit-vision`, `estimate-calories`, `compare-models`, `generate-figures` | histogram classifier and `M1`–`M3` |

## Prediction

A bare photo: the detector finds the foods (and the coin, if there is one):

```bash
food-calorie predict-portion photo.jpg
```

The JSON lists every food with its box, detection score, top classes, mass estimate and interval, calorie mean,
median and interval, kcal per 100 g, variance breakdown and warning codes, then `total_calories_kcal` and
`total_mass_g` for the photo. Total intervals add the per-food draws and treat the foods as independent.

Boxes you already have take precedence over the detector - a VOC annotation, or explicit pixel boxes
(`xmin,ymin,xmax,ymax`; repeat `--food-box` per item):

```bash
food-calorie predict-portion "data/raw/ecustfd/JPEGImages/mix006T(1).JPG" --annotation "data/raw/ecustfd/Annotations/mix006T(1).xml"
```

```bash
food-calorie predict-portion photo.jpg --food-box 340,119,573,291 --coin-box 86,302,147,361
```

`--no-detector` treats the whole frame as one food. Several views of one food item (each view must show exactly
one food):

```bash
food-calorie predict-portion top.jpg side.jpg --annotation top.xml side.xml
```

Warning codes: `no_scale_reference` (no coin: mass from appearance only), `approximate_energy_density` (proxy
kcal/100 g), `low_classifier_confidence`, `no_food_detected` (the whole frame was used instead),
`no_food_localization`, `top_class_has_no_energy_density`.

The demo UI (`python -m food_calorie_estimation.demo.app`) uses the detector for a single uploaded photo and draws
the numbered boxes.

## Development

```bash
.venv/Scripts/python -m pytest -q
```

```bash
.venv/Scripts/python -m ruff check src tests
```

```bash
.venv/Scripts/python -m mypy src
```

## Known limits

* The detector misses about one FPB food in ten and sometimes boxes one food twice; foods touching on one plate and
  small distant dishes are the weak spot. Anything it misses is absent from the photo total.
* Any food-like object is forced into one of the 153 classes; there is no "unknown food" answer.
* Metric scale exists only for the 19 ECUSTFD classes next to a one-yuan coin. FPB frames often show a checkerboard
  marker, but it is not annotated, so the 134 FPB classes are weighed without scale (±26 %).
* 103 energy densities are proxies from a similar USDA food; real recipes can differ by tens of percent, and the
  reported calorie errors do not include that.
* Both sources are lab collections with fixed tableware and cameras; expect a large drop on real-world photos.
* ECUSTFD's licence is recorded as `research-use-only-pending-license-clarification`; FPB is CC BY-NC 4.0.
