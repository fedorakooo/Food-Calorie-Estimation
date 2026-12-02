# Food-Calorie-Estimation — Project Guide

Theory, current state, design options, roadmap, pitfalls and comparison with alternative solutions.

> **How to read this document.** Sections 1–3 describe what the repository does *today* and are based on a read-through of
> the source code and configs (commit `f42fafd`, 2026-09-12). Sections 4–10 are theory and design options: they are
> engineering knowledge, not facts about this repo. Section 12 lists known defects/risks found in the code.
> Section 15 states explicitly what was **not** verified.

## Table of contents

1. [Executive summary](#1-executive-summary)
2. [Current state of the repository (verified by reading code)](#2-current-state-of-the-repository)
3. [The dataset: ECUSTFD and the label-derivation scheme](#3-the-dataset-ecustfd-and-the-label-derivation-scheme)
4. [Problem theory: what "estimating calories from a photo" really means](#4-problem-theory)
5. [Probabilistic formulation and Monte Carlo simulation](#5-probabilistic-formulation-and-monte-carlo-simulation)
6. [Vision theory: classification, features, calibration, open set](#6-vision-theory)
7. [Mass and volume estimation theory](#7-mass-and-volume-estimation)
8. [Calorie-distribution models (the next planned stage)](#8-calorie-distribution-models)
9. [Evaluation methodology](#9-evaluation-methodology)
10. [Comparison with other solutions](#10-comparison-with-other-solutions)
11. [Roadmap: next steps with explanations and acceptance criteria](#11-roadmap)
12. [Known defects, risks and possible errors](#12-known-defects-risks-and-possible-errors)
13. [Turning the research code into a service](#13-turning-the-research-code-into-a-service)
14. [Glossary and references](#14-glossary-and-references)
15. [What was and was not verified](#15-what-was-and-was-not-verified)

---

## 1. Executive summary

**Goal (README):** probabilistic food calorie estimation from images using computer vision, statistical modeling and
Monte Carlo simulation.

**What that means in practice.** Instead of returning one number ("this apple has 95 kcal"), the system should return a
*predictive distribution* of calories: a point estimate plus an interval (`interval_level: 0.90` → 90 % interval) that
honestly reflects uncertainty about (a) *what* the food is, (b) *how much* of it there is, and (c) *how energy-dense* it is.

**Where the project is.** The repository is an early-stage, carefully engineered *research scaffold*, not yet a service:

| Stage | Status | Evidence |
|---|---|---|
| Config system (strict, validated) | Done | `config.py`, `configs/*.yaml`, `tests/unit/test_config.py` |
| Data ingestion + audit (ECUSTFD) | Done (code), **never run in CI / not verified on real data here** | `data/ingest.py` |
| Group-safe train/val/test split | Done | `data/split.py` |
| Baseline classifier (RGB histogram + nearest centroid) | Done | `vision/classifier.py` |
| Temperature-scaling calibration | Done | `vision/calibration.py` |
| Class-probability export (parquet) | Done | `pipelines/train_vision.py` |
| Calorie-distribution model | **Reserved, not implemented** (`CalorieModelSettings`) | `config.py`, `configs/model.yaml` |
| Monte Carlo simulation | **Not implemented** (`n_simulations: 10000` configured only) | `configs/experiment.yaml` |
| Interval evaluation (coverage, CRPS…) | Not implemented | — |
| Mass/volume estimation from image | Not implemented | — |
| Inference API / service | Not implemented | — |

**Key design philosophy visible in the code** (worth preserving):

* Fail loudly: `extra="forbid"` configs, errors for duplicate mass records, non-positive mass, missing sources.
* Provenance: every energy-density value requires a `source` (USDA FDC id); a `manifest.csv` records dataset URL, license,
  hash and notes.
* Leakage control: splits are by *source portion* (`group_id`), never by row.
* Honest uncertainty: unmapped classes keep their probability mass in `other_or_unknown` instead of being renormalised away.
* Calibration is fitted on the **validation** split only.

**Biggest conceptual gap.** The pipeline's weakest link is not code quality, it is *signal*: an 16-bin-per-channel RGB
histogram of the *whole image* cannot identify multiple foods in one image and carries almost no information about
portion mass, which is the dominant source of calorie error. Sections 7, 8 and 11 explain how to close that gap.

---

## 2. Current state of the repository

### 2.1 Layout

```
configs/
  data.yaml            dataset name, paths, seed, minimum_class_size
  energy_density.yaml  versioned kcal/100 g per class + USDA source per entry
  experiment.yaml      run name, seed, interval_level, n_simulations, split fractions
  model.yaml           classifier settings + (reserved) calorie_model settings
data/
  raw/manifest.csv     only tracked file in data/raw — provenance of ECUSTFD and USDA FDC
  interim/, processed/ git-ignored (.gitkeep only)
artifacts/
  models/, runs/       git-ignored outputs
src/food_calorie_estimation/
  cli.py               argparse CLI: validate-config | prepare-data | fit-vision
  config.py            pydantic v2 StrictConfig models + load_yaml_config
  data/ingest.py       filename parser, mass workbook loader, image audit, observation table
  data/split.py        deterministic greedy group-safe split
  pipelines/prepare_data.py   ingest → split → parquet + audit json + split csv
  pipelines/train_vision.py   fit centroids → temperature on validation → probabilities parquet
  vision/classifier.py        histogram features, CentroidClassifier, softmax, label alignment
  vision/calibration.py       NLL, temperature grid search, accuracy/NLL/Brier
tests/unit/            config, ingest/split, vision unit tests (≈136 lines total)
```

Tech stack: Python ≥ 3.12, numpy 2.x, pandas 2.x, Pillow, pyarrow, pydantic 2, PyYAML, xlrd (for the legacy `.xls`
mass workbook). Dev: black 25.1.0, ruff, mypy, pytest, pre-commit. **No ML framework** (no torch/sklearn) — by design,
so the baseline is cheap and reproducible.

### 2.2 Data flow

```
ECUSTFD raw (images + VOC XML + density.xls)          configs/energy_density.yaml (USDA kcal/100 g)
              │                                                   │
              └──────────────► prepare-data (build_observations) ◄┘
                                   │  one row per (image, food object)
                                   │  calories_kcal = mass_g × kcal_per_100g / 100
                                   ▼
                  data/processed/observations.parquet   +   artifacts/runs/data-audit.json
                                   │
                  assign_group_safe_splits (eligible rows only, by group_id)
                                   ▼
                  artifacts/runs/split-assignments.csv
                                   │
                          fit-vision (train_vision)
              train: centroids + scale │ validation: temperature (NLL grid)
                                   ▼
        artifacts/models/vision-baseline.json   artifacts/runs/class-probabilities.parquet
                                   artifacts/runs/vision-validation.json
                                   │
                                   ▼   (NOT YET BUILT)
              calorie model → Monte Carlo → interval → evaluation → API
```

### 2.3 CLI

| Command | Purpose | Key defaults |
|---|---|---|
| `validate-config PATH --kind {data,experiment,model}` | Validate a YAML file against its pydantic model | — |
| `prepare-data --config configs/data.yaml` | Audit raw data, build observations, split | audit → `artifacts/runs/data-audit.json`, splits → `artifacts/runs/split-assignments.csv` |
| `fit-vision` | Train baseline classifier + calibrate | artifact → `artifacts/models/vision-baseline.json`, probabilities → `artifacts/runs/class-probabilities.parquet`, metrics → `artifacts/runs/vision-validation.json` |

Because `package-mode = false` in `pyproject.toml` there is **no `[tool.poetry.scripts]` entry**, so there is no installed
`food-calorie` command; the CLI would be run as `python -m food_calorie_estimation.cli`… but note `cli.py` has no
`if __name__ == "__main__": main()` guard, so even that does nothing (see §12, defect D1).

### 2.4 Observation table schema (`data/ingest.py::build_observations`)

| Column | Meaning |
|---|---|
| `sample_id` | `<image stem>:food-<object index>` |
| `image_path` | absolute/relative path to the JPEG |
| `source_dataset` | constant `ecustfd` |
| `raw_label`, `food_class` | label as annotated / normalised (`lower`, spaces→`_`) |
| `calories_kcal` | `mass_g × density / 100` or `None` |
| `portion_mass_g`, `calories_per_100g` | the two factors of the label |
| `split` | `train` / `validation` / `test` / `None` (ineligible) |
| `group_id` | source portion id parsed from the filename — the leakage unit |
| `label_quality` | `derived` (eligible) or `unknown` |
| `is_eligible`, `exclusion_reason` | `missing_mass_record`, `missing_energy_density` |
| `view`, `frame` | `T`/`S` and frame number from the filename |
| `image_width`, `image_height`, `image_sha256` | audit data |

Filename grammar: `<portion_id><T|S>(<frame>).jpe?g`, e.g. `fired_dough_twist001T(12).JPG` → portion
`fired_dough_twist001`, view `T`, frame `12`. (In the ECUSTFD paper `T`/`S` are the *top* and *side* views.)

### 2.5 Configuration highlights

* `experiment.yaml`: seed 42, 90 % interval, 10 000 simulations, 70/15/15 split.
* `model.yaml`: classifier `rgb-histogram-centroid`, version `ecustfd-rgb-v1`, `input_size: 224`,
  `unknown_class_policy: retain_unknown_mass`; calorie model `distribution: empirical`, `small_class_policy: exclude`,
  `minimum_class_size: 20`.
* `energy_density.yaml`: version `usda-foundation-2026-04-30-v1`; **8 classes mapped**: apple 62, banana 97, bread 270,
  egg 148, orange 47, pear 57, peach 42, `qiwi` (kiwi, sic — the dataset's own spelling) 58 kcal/100 g, each with a USDA FDC id.
  Other ECUSTFD classes (e.g. `bun` — a unit test asserts it is absent) are deliberately excluded until reviewed.

### 2.6 Tests

Three unit-test files: config validation (repo configs valid, split fractions sum to 1, unknown keys rejected);
ingest (filename parsing, invalid names, source required, repo mapping, group-safe split keeps groups together); vision
(label alignment keeps unmapped mass, temperature fit improves NLL, softmax rows sum to 1). They are pure/unit tests with
no real images. There are **no tests for** `build_observations`, `load_mass_records`, the pipelines, or the CLI, and no CI.

---

## 3. The dataset: ECUSTFD and the label-derivation scheme

### 3.1 What ECUSTFD is

ECUSTFD (East China University of Science and Technology Food Dataset) was published with Liang & Li, *"Computer vision-based
food calorie estimation: dataset, method, and experiment"* (2017). As publicly described, it contains photos of foods
taken from two views (top and side) with a **one-yuan coin placed next to the food as a size reference**, VOC-style XML
bounding-box annotations, and a spreadsheet of measured mass (and volume/density) per portion. The manifest in this repo
records the exact source checkout: `ECUSTFD-resized-@59603e70…`, 255 MB, **2 703 image files vs 2 978 annotation files**,
licence **`research-use-only-pending-license-clarification`** and a note that calories will be *derived*.

### 3.2 Why "derived" calories are a modelling decision, not ground truth

`calories_kcal = measured_mass × kcal_per_100g_from_USDA / 100`. This is a *reasonable* but *approximate* label:

| Source of label error | Direction / magnitude | Mitigation |
|---|---|---|
| USDA value is one cultivar/preparation (e.g. "red delicious apple") while photos show any apple | ±10–20 % on fruit | model density as a distribution (§8), not a constant |
| Measured mass may include inedible parts (peel, core, shell, pit) | Over-estimates calories | apply edible-portion factors per class; document |
| Cooked/processed foods (bread, mooncake, fried dough twist, sachima) vary widely in density | ±20–50 % | mix of several USDA entries; sensitivity analysis |
| Bread entry "white, commercially prepared" 270 kcal/100 g applied to all bread types | Systematic bias | per-subclass mapping |
| Mass measured per *class within a portion* in mixed plates; mapping key is `(portion_id, class)` | Wrong if a class appears twice with different masses | ingest already raises on duplicates |

Consequence: **evaluation on this dataset measures how well the model reproduces `mass × USDA density`, not true
metabolisable energy.** The documentation (README / model card) must say so.

### 3.3 Dataset-specific hazards

1. **Few physical portions, many photos.** Each portion appears in many frames and two views. Row-level metrics are hugely
   optimistic; effective sample size ≈ number of portions (group-safe split already addresses leakage, but confidence
   intervals on metrics must be computed *by group*, e.g. cluster bootstrap).
2. **Controlled capture conditions** (fixed background, lighting, a coin). Models trained here will not transfer to
   restaurant photos without further data.
3. **Annotation/image mismatch (2 978 vs 2 703)** — the audit report captures `missing_images`, but nobody has yet reviewed
   what it says.
4. **Licence is unresolved** — "research-use-only-pending-license-clarification" forbids a commercial service until clarified.
5. **Class typos/aliases** (`qiwi`) — the canonical label space should be defined once (an explicit mapping file), not
   implicitly through `lower().replace(" ", "_")`.
6. **`minimum_class_size: 20`** counts *rows* (frames), not *portions*; 20 frames can be one portion. Use a minimum number
   of distinct `group_id`s per class.

---

## 4. Problem theory

### 4.1 The physical chain

```
image ──► what food? ──► how much (volume) ──► mass = volume × physical density ──► energy = mass × energy density
          (class k)       (V, cm³)               (m, g)                              (E, kcal)
```

Calories are the product of two quantities of very different difficulty:

* **Energy density ρ_k** (kcal/g) — a *table lookup* per food, with natural variability (cultivar, water content, recipe).
* **Mass m** (g) — must be *inferred from pixels*. A single RGB photo has no metric scale and no depth → fundamentally
  ill-posed (scale/depth ambiguity: a small close apple and a large far apple look alike).

Relative errors multiply (approximately, for independent factors, relative variances add):

```
(σ_E / E)² ≈ (σ_m / m)² + (σ_ρ / ρ)² + (misclassification contribution)
```

Typical orders of magnitude (literature-level intuition, not measured here): density uncertainty 5–20 %, class
confusion between very different densities (e.g. apple 62 vs bread 270 kcal/100 g) can be a factor of 4, and mass from a
single image without reference commonly 20–40 % error. **Mass dominates** — which is why this dataset (coin reference +
two views + measured mass) was chosen, and why the current histogram baseline, which does nothing about mass, is only a
stepping stone.

### 4.2 Why a distribution rather than a number

* Users (and downstream decisions: diet logging, diabetic insulin dosing) need to know *how wrong it could be*.
* A point estimate hides the asymmetric risk: calories are strictly positive and right-skewed (lognormal-like).
* Mixtures arise naturally: if the classifier is unsure between "bread" (270) and "bun" (?), the calorie distribution is
  *multi-modal*; reporting only the mean produces a value that corresponds to neither food.
* Proper scoring rules (§9) let you compare *models of uncertainty*, not just point accuracy.

### 4.3 Sources of uncertainty (aleatoric vs epistemic)

| Source | Type | How represented in this project |
|---|---|---|
| Class ambiguity | epistemic + aleatoric | calibrated class probabilities (done) |
| Out-of-distribution food | epistemic | `other_or_unknown` mass (placeholder; always 0 for the centroid model — see D6) |
| Mass given class | aleatoric (portion size varies) | `calorie_model.distribution: empirical` (planned) |
| Mass given image | epistemic (shrinks with better geometry) | not modelled yet |
| Density | aleatoric (cultivar) + label-mapping error | planned |
| Dataset shift | epistemic | not modelled |

---

## 5. Probabilistic formulation and Monte Carlo simulation

### 5.1 Model

Let `x` be the image. The calorie random variable is

```
E | x  =  Σ_k  P(class = k | x) · [ M | k, x ] · [ ρ | k ]
```

(for a single-food image; for mixed plates sum over detected items). Components:

* `P(k | x)` — calibrated classifier output (current stage; includes `other_or_unknown`).
* `M | k, x` — mass distribution: today only a *class-conditional empirical* prior is planned (ignores `x`); later
  conditioned on image geometry.
* `ρ | k` — energy density distribution (point value in YAML today).

### 5.2 Monte Carlo algorithm (what `n_simulations` is for)

```
for s in 1..N:                       # N = 10_000
    k_s  ~ Categorical(p_calibrated(x))            # includes unknown
    if k_s == unknown:  E_s = draw from fallback (wide prior, or abstain)
    else:
        m_s ~ F_mass(k_s [, geometry features])    # empirical bootstrap / lognormal / quantile-model draw
        ρ_s ~ F_density(k_s)                       # point mass or small lognormal
        E_s = m_s * ρ_s / 100
report: median / mean, quantiles α/2 and 1−α/2 (α = 1 − interval_level), P(E > threshold), full sample for plotting
```

Properties and caveats:

* **Monte-Carlo error** of a quantile with N samples is about `sqrt(q(1-q)/N) / f(q)`; N = 10 000 is plenty for 5/95 %
  quantiles of a smooth density, but the *model* error will dwarf it. Use a **fixed seed** (config has one) and common
  random numbers when comparing models.
* The mixture can be handled **analytically** for discrete class × empirical-mass (finite mixture of scaled empirical
  distributions) — MC is then a convenience, and you can test the MC against the exact CDF.
* Use **law of total variance** to attribute uncertainty: `Var(E) = E[Var(E|k)] + Var(E[E|k])` → "how much of the width is
  class confusion vs portion-size variability". That is directly useful for deciding whether to invest in the classifier
  or in geometry.
* Independence assumption between `M` and `ρ` is usually fine; between `M` and `k` it is explicitly modelled by conditioning on `k`.
* If the classifier is **over-confident**, the mixture collapses to one component and intervals are too narrow — which is
  precisely why calibration (§6.4) sits upstream of the simulation.

### 5.3 Output contract (suggested)

```json
{
  "calories_kcal": {"median": 182.4, "mean": 190.1, "interval": {"level": 0.90, "low": 96.0, "high": 331.0}},
  "classes": [{"name": "apple", "p": 0.81}, {"name": "pear", "p": 0.12}, {"name": "other_or_unknown", "p": 0.07}],
  "uncertainty_breakdown": {"class": 0.35, "mass": 0.55, "density": 0.10},
  "model_version": "ecustfd-rgb-v1",
  "energy_density_version": "usda-foundation-2026-04-30-v1"
}
```

---

## 6. Vision theory

### 6.1 What the current baseline does

1. Decode, apply EXIF orientation, convert RGB, resize to `input_size × input_size`.
2. For each channel take a 16-bin histogram of pixel intensities → 48-D vector, L1-normalised.
3. **Training:** class centroid = mean feature of that class's training rows. `scale` = *median* of squared distances
   from training samples to their own centroid.
4. **Logits:** `logit_k = −‖f − c_k‖² / scale`.
5. **Probabilities:** softmax(logits / T), where T is the temperature fitted on validation.

This is a **nearest-class-mean (NCM) / Gaussian-with-shared-isotropic-variance** classifier in colour-histogram space:
`softmax(−‖f−c_k‖²/(2σ²))` is exactly the posterior of equal-prior, equal-isotropic-covariance Gaussian class models, with
`scale ≈ 2σ²`. That is a nice theoretical anchor: *the logits are at least interpretable as log-likelihoods*.

Strengths: zero dependencies, deterministic, fast, trivially serialisable to JSON, every number is auditable.
Limits: colour only (no shape/texture/size), **global** (one vector per image — multi-item images get the same feature
for every food in them), insensitive to `input_size` (a normalised histogram of a resized image is nearly resolution
independent, so that config key is close to cosmetic), fragile to lighting/white balance, apples vs. tomatoes vs. oranges
are separable mainly by hue.

### 6.2 Feature extractors — options

| Option | Idea | Pros | Cons |
|---|---|---|---|
| Colour histograms (current) | 3×16 bins | Trivial, explainable | Weak, global |
| HSV/Lab histograms, joint 3-D histograms | Better colour space, correlations | Cheap upgrade | Still no shape |
| HOG / LBP / SIFT + bag-of-visual-words + SVM | Classical CV | No GPU | Superseded by CNNs |
| **Pretrained CNN/ViT embedding + linear probe / logistic regression** | ImageNet/DINOv2/CLIP features | Strong with few labels, cheap to train | Needs torch / onnxruntime |
| Fine-tuned CNN/ViT (ResNet, EfficientNet, ConvNeXt, ViT) | End-to-end | Highest in-domain accuracy | Needs GPU, risk of overfit on few portions |
| CLIP / SigLIP zero-shot | Text prompts "a photo of an apple" | No training, open vocabulary → natural `unknown` handling | Needs prompt engineering, calibration still required |
| Multimodal LLM (GPT-4V/Claude-style) | Ask for food + portion | Open-world, handles mixed plates | Non-deterministic, costly, poorly calibrated, privacy/vendor lock-in |

Recommendation: keep the histogram model as the **baseline floor** every other model must beat, and add a **frozen
pretrained embedding + logistic regression** next (best accuracy/effort ratio, keeps the "train on train, calibrate on
validation" structure and the `align_probabilities` adapter pattern already in the code).

### 6.3 Detection/segmentation instead of whole-image classification

ECUSTFD annotations are VOC XML with an `<object><name>` per item — and VOC objects carry `<bndbox>`. The current
ingest reads only the `name` tags and **discards the boxes**. For multi-item images the correct unit is the *crop*:

* train on box crops (class label = object name),
* later feed crops to a segmenter (box → mask, e.g. SAM-style promptable segmentation) to get pixel area for volume (§7),
* the coin is annotated as an object too (`_NON_FOOD_LABELS = {"coin"}` filters it out for calories) — its box/mask gives the
  pixel-per-cm scale.

### 6.4 Calibration theory

A classifier is **calibrated** when, among predictions made with confidence ≈ p, a fraction p are correct
(`P(Y = ŷ | p̂ = p) = p`). Modern deep nets are typically over-confident; histogram-centroid models can be either.

**Temperature scaling** (Guo et al. 2017) divides logits by a single T > 0, chosen to minimise validation NLL. It does not
change the argmax (accuracy unchanged), has one parameter (hard to overfit), and is what this repo implements — via a
**grid search** over 401 log-spaced values in `[0.05, 20]` (`fit_temperature`). Observations:

* Grid is fine for one scalar; `scipy.optimize.minimize_scalar` on `log T` would be exact and the NLL is convex in `1/T`.
* If the optimum sits on a grid edge (0.05 or 20) the model is badly mis-specified — log a warning.
* The test `fit_temperature(...) > 1` on perfectly separated-but-half-wrong data checks the over-confident direction.

Metrics implemented: accuracy, NLL, Brier. **Missing: ECE / reliability diagram**, per-class calibration, and
calibration on the *test* split after freezing T (the pipeline currently reports validation metrics only — the very split
T was fitted on, so those numbers are optimistic by construction).

Other calibrators: Platt/sigmoid (binary), isotonic regression (non-parametric, needs lots of data), vector/matrix scaling
and Dirichlet calibration (more parameters, overfit risk), deep ensembles / MC-dropout (epistemic uncertainty), **conformal
prediction** (distribution-free *set* with guaranteed coverage; attractive for "top-k classes that cover the truth with 90 %").

### 6.5 Open-set / unknown class

`align_probabilities` appends `other_or_unknown` and moves mass of classes not in the canonical list there. That is the
right *interface*, but with the current model it is vacuous: the training label set *is* the canonical set, so the unknown
column is always zero and its logit is `−inf`. A real unknown mechanism needs one of: (1) an explicit "other" training
class from non-target foods, (2) a distance/energy threshold on the centroid logits (reject if `min‖f−c_k‖²/scale` is
large), (3) Mahalanobis/kNN OOD scores on embeddings, (4) CLIP-style zero-shot with a background prompt set, (5) conformal
abstention.

---

## 7. Mass and volume estimation

Mass is the dominant error source (§4.1). Approaches, from cheapest to richest:

| Approach | Principle | Needs | Typical weakness |
|---|---|---|---|
| **Class prior only** | Draw mass from the empirical distribution of that class | Nothing | Ignores the actual portion → wide intervals (the planned `empirical` model) |
| **Reference object + geometric model** (ECUSTFD design) | Coin of known diameter → mm/pixel; segment food in top view (area) and side view (height); approximate shape (ellipsoid, cylinder, prism) → volume; `m = V · physical density` | Coin in frame, two views, segmentation | Shape-model error (e.g. bread, fried dough twist), occlusion, perspective if camera not perpendicular |
| **Single-view geometry + priors** | Top-view area + class-typical height/aspect | One image + coin | Height unknown → big error |
| **Depth sensor / LiDAR / stereo / multi-view SfM** | Real 3-D → integrate volume | Special hardware or video | Not on all phones; scale from IMU/ARKit |
| **Monocular metric depth networks** | Predict depth from one image | A model | Scale errors; unreliable on plates/tables with no scale cue |
| **Direct regression image → mass/calories** (Nutrition5k style) | CNN regresses grams/kcal from RGB (or RGB-D) | Lots of labelled data | Data-hungry; still ambiguous scale |
| **Plate/utensil/hand as reference** | Known plate diameter, thumb, credit card | User cooperation | Variability |
| **Multimodal LLM estimates** | Language-model prior over typical portions | API | Biased to "typical" portions; unquantified uncertainty |

Geometry details for the coin method:

```
s = D_coin_mm / d_coin_px                        # mm per pixel (top view; valid at the coin's depth plane)
A_top = N_food_px · s²                           # footprint area, mm²
V ≈ k_shape · A_top · h                          # k_shape: 1 cylinder/prism, 2/3 hemisphere-cap, 2/3 ellipsoid-half...
m = V · ρ_phys                                   # ρ_phys g/cm³ (ECUSTFD workbook provides density-related data)
```

Errors: coin must be coplanar with the food base; lens distortion; the *resized* dataset variant changes pixel scales
consistently but check that annotation boxes were rescaled too; refraction/shadows corrupt segmentation; hollow or porous
foods (bread, mooncake) break `V·ρ`.

Because ECUSTFD already provides **measured mass**, you can *skip* volume modelling for a first end-to-end system: use
mass as an oracle to measure the *ceiling* of the pipeline (calories error from classification + density alone), then
replace the oracle with an estimated mass and measure the *degradation*. This ablation is the single most informative
experiment in the project.

---

## 8. Calorie-distribution models

The config reserves `calorie_model.distribution: empirical`, `small_class_policy: exclude`, `minimum_class_size: 20`.
Options for modelling `E | class` (or `M | class`):

| Model | Description | Pros | Cons |
|---|---|---|---|
| **Empirical / bootstrap** (planned) | Resample observed training calories (or masses) of the class | No assumptions; trivial | Needs ≥ ~20–30 *independent portions*; discrete; cannot extrapolate; tails underestimated |
| Lognormal | `log E ~ N(μ_k, σ_k²)` | Positive, skewed, 2 params | Misfit for multi-modal classes |
| Gamma / Weibull | Alternative positive families | Flexible shape | Same |
| Kernel density (on log scale) | Smoothed empirical | Fills gaps | Bandwidth choice |
| **Hierarchical Bayesian** (partial pooling) | `μ_k ~ N(μ, τ²)` shared across classes | Principled handling of small classes (replaces "exclude") | Needs PyMC/Stan; more complexity |
| Quantile regression / gradient boosting with pinball loss | Predict quantiles directly from features | Conditions on image features (area, height) | Quantile crossing, calibration needed |
| Mixture-density network / NGBoost | Neural / boosted distributional regression | Fully conditional | Needs data and care |
| Conformal prediction on top of a point regressor | Split-conformal intervals with finite-sample coverage | Distribution-free guarantees | Intervals not class-adaptive unless Mondrian/normalised |

Notes on `small_class_policy: exclude`: dropping rare classes is simple but changes the *deployment* contract (what does
the service do when the classifier says "mooncake"? → unknown). Alternatives: **partial pooling**, a *fallback wide prior*
(e.g. pooled across food groups), or abstention. Whichever you choose it must be consistent between training and the
unknown-mass accounting in §5.

Do **not** compute the empirical distribution from the *test* split; fit on train (and optionally validation after model
selection), report on test.

---

## 9. Evaluation methodology

### 9.1 Splits and leakage

Group-safe splitting by `group_id` is already implemented. Remaining leakage routes to check:

* `duplicate_image_hashes` in the audit — identical images in different groups would leak; the report only *lists* them.
* Same food bought/photographed in a session (near-duplicate groups). If metadata exists, group by session.
* Tuning anything (T, thresholds, hyper-parameters, class mapping) on the test split.

The greedy split is deterministic and balances class counts, but with 8 classes and a handful of groups per class the
realised fractions can drift from 70/15/15; **always print the achieved per-split, per-class counts and number of
distinct groups** (the audit has `split_counts` per rows, not per group).

### 9.2 Metrics

| Layer | Metrics |
|---|---|
| Classification | accuracy, macro-F1, confusion matrix, top-k accuracy |
| Calibration | NLL, Brier, **ECE**, reliability diagram, per-class ECE |
| Point calories | MAE (kcal), MAPE/sMAPE (careful near 0), RMSE, median absolute % error, bias (mean signed error) |
| Intervals | **empirical coverage** vs nominal 0.90, mean/median **interval width**, **Winkler/interval score** |
| Full distribution | **CRPS** (from samples: `E|X−y| − ½E|X−X'|`), log score (needs density estimate), PIT histogram |
| Decision-oriented | % of items with |error| < 10/20/30 %, calibration of exceedance probabilities |
| Uncertainty usefulness | does width correlate with absolute error (Spearman)? selective-prediction curves |

A good interval is **calibrated first** (coverage ≈ nominal on held-out groups) and **sharp second** (narrow). Report both;
a model with 100 % coverage and huge width is useless, and 60 % coverage at 90 % nominal is dangerous.

### 9.3 Statistical rigour

* Confidence intervals by **cluster bootstrap over `group_id`**, not over rows.
* Compare models with paired bootstrap on the same groups.
* Fix and log: seeds, data hash (`image_sha256`, manifest), config version, energy-density version, git SHA.
* Include **baselines**: (a) class-prior-only (mass from empirical class distribution, oracle class), (b) global mean
  calories, (c) oracle class + oracle mass (floor error = density error only).

---

## 10. Comparison with other solutions

> The entries below summarise well-known public work at a high level. Concrete accuracy numbers differ per paper/dataset
> and are intentionally **not** quoted here; verify against the primary sources before citing.

### 10.1 Approach families

| Approach | Typical pipeline | Uncertainty | Data need | Strengths | Weaknesses | Fit for this repo |
|---|---|---|---|---|---|---|
| **This project (target)**: classify → calibrate → mass model → MC | Modular, interpretable | First-class | Small (research dataset) | Auditable, honest intervals, cheap | Needs good mass signal; closed-set | — |
| Classification + fixed portion table (most consumer apps) | Recognise food → look up "1 serving" | None / implicit | Large food-class set | Simple UX, fast | Portion error ignored | Weaker; ignores the project's main goal |
| Classification + volume (Liang & Li, ECUSTFD; Pouladzadeh et al.) | Segment → coin/finger scale → volume → mass → kcal | Rarely | Small | Physically grounded, interpretable | Needs reference object, 2 views | **Closest relative; the dataset was built for it** |
| Im2Calories-style multi-task CNN (Google, 2015) | Segmentation + depth + classification → kcal | Limited | Large | End-to-end | Heavy | Reference architecture for later |
| Direct RGB / RGB-D regression (Nutrition5k, 2021) | CNN predicts kcal/macros directly | Possible via quantile/ensemble heads | Large, depth data | Strong with depth; no hand-built geometry | Needs special dataset; black-box | Possible head on frozen embeddings |
| Multimodal LLM estimation | Prompt a VLM with the image | Verbalised, unreliable | None | Open-world, mixed dishes, explains | Variance between runs, biases to "typical" portions, cost/latency/privacy | Use as a *baseline to beat* and as an unknown-food fallback |
| Wearables / barcode / manual logging | Not vision | — | — | Often more accurate | Friction | Out of scope, but "ask the user" is a valid abstention |

### 10.2 Classifier alternatives (for the vision stage)

| Model | Accuracy potential (in-domain) | Calibration out-of-box | Cost | Notes |
|---|---|---|---|---|
| RGB histogram NCM (current) | Low | Moderate (T fix) | ~0 | Baseline; interpretable |
| HSV histogram + SVM/LogReg | Low–moderate | Poor → needs T | ~0 | Cheap upgrade |
| Frozen DINOv2/CLIP embedding + LogReg | High | Fair → T | CPU/GPU inference | **Recommended next step** |
| Fine-tuned ResNet/EfficientNet/ConvNeXt | Very high | Over-confident → T / ensembles | GPU | Risk: memorising portions |
| ViT / SigLIP fine-tuned | Very high | Over-confident | GPU | Heavy |
| Zero-shot CLIP | Moderate–high | Poor | Light | Free `unknown` via prompts |
| VLM API | High, open-world | Poor | Per-call | Non-deterministic |

### 10.3 Uncertainty-method alternatives

| Method | Captures | Cost | Comment |
|---|---|---|---|
| Temperature scaling + MC over classes/mass (this project) | Class + aleatoric mass/density | Very low | Strong baseline, transparent |
| Deep ensembles | Epistemic | N× training | Best-in-class practical UQ |
| MC dropout | Rough epistemic | Cheap | Weaker than ensembles |
| Bayesian hierarchical model | Partial pooling, small classes | Moderate (PyMC/Stan) | Elegant for the small-class problem |
| Split conformal | Guaranteed marginal coverage | Needs calibration set | Wraps any point model; combine with MC for adaptivity |
| Evidential / Dirichlet-prior networks | Epistemic in 1 pass | Training tricks | Active research, fragile |

### 10.4 Serving-stack alternatives (for §13)

| Option | Pros | Cons |
|---|---|---|
| FastAPI + onnxruntime (CPU) | Light, fast cold start, matches the owner's default stack | Convert models to ONNX |
| FastAPI + PyTorch | Simplest for torch models | Heavy images (GBs) |
| BentoML / Ray Serve / TorchServe / Triton | Batching, model mgmt | Operational overhead for a single model |
| Serverless (Lambda/Cloud Run) | Scale-to-zero | Cold starts with big models |
| On-device (CoreML/TFLite/ONNX Mobile) | Privacy, offline | Model size, per-platform builds |

---

## 11. Roadmap

Each step lists **what**, **why**, and **done when**. Ordered by dependency and by information gained per effort.

### Phase 0 — Make the existing code runnable and trustworthy (hours)

| # | Step | Why | Done when |
|---|---|---|---|
| 0.1 | Fix packaging so `pytest` and the CLI work: add `pythonpath = ["src"]` under `[tool.pytest.ini_options]` **or** set `package-mode = true` with `packages = [{include="food_calorie_estimation", from="src"}]`; add `[tool.poetry.scripts] food-calorie = "food_calorie_estimation.cli:main"` | `package-mode=false` means the package is not importable in a fresh env (D1) | `poetry install && poetry run pytest` passes; `poetry run food-calorie validate-config …` runs |
| 0.2 | Run the existing test-suite, ruff, black --check, mypy and record results | None were run in this analysis (deps not installed) | All green or issues filed |
| 0.3 | Add CI (GitLab CI or GitHub Actions): install → ruff → black → mypy → pytest | Prevent regressions | Pipeline green on PR |
| 0.4 | Fix `load_mass_records` column access (`_3`, D2) and add a test with a synthetic `.xls/.xlsx` | Silent wrong mass if the sheet layout differs | Test builds a workbook with the real header layout and passes |
| 0.5 | Expand README (setup, data download, commands, data licence, status) | Currently 2 lines | README reproduces the pipeline from scratch |

### Phase 1 — Data audit (days)

1. Obtain ECUSTFD at the commit pinned in `manifest.csv`, place under `data/raw/ecustfd`, verify the SHA-256.
2. Run `prepare-data`; read `data-audit.json`. Resolve the 2 978 vs 2 703 mismatch, `missing_images`, `unreadable_images`,
   `duplicate_image_hashes`, `exclusion_counts`.
3. Decide the class list: define an explicit `class_aliases.yaml` (raw label → canonical) and extend
   `energy_density.yaml` for the remaining classes with reviewed USDA entries (note the file's own rule: only reviewed
   values), including edible-portion corrections.
4. Resolve the dataset licence question before any non-research use.
5. Change `minimum_class_size` semantics to *distinct groups*; report per-class group counts.
6. Add a data card (docs/DATA_CARD.md): provenance, label derivation, known biases.

**Why:** all later numbers are meaningless if labels or splits are wrong.

### Phase 2 — Baselines and oracle ablations (days)

1. Implement the **calorie model** (`empirical`, then lognormal / hierarchical) and the **Monte Carlo** module
   (`n_simulations`, seeded `numpy.random.Generator`).
2. Implement the evaluation module: coverage, width, interval score, CRPS, MAE/MAPE, ECE (+ cluster bootstrap by group).
3. Run the ablation ladder and put results in a table:

| Experiment | Class | Mass | Density |
|---|---|---|---|
| A0 | global mean | — | — |
| A1 | oracle | class prior | point |
| A2 | histogram classifier | class prior | point |
| A3 | histogram classifier | **oracle (measured)** | point |
| A4 | oracle | oracle | point (floor = label definition) |
| A5 | histogram classifier | oracle | distribution |

**Why:** shows where the error actually comes from before spending effort on the wrong component.

### Phase 3 — Stronger vision (1–2 weeks)

1. Use the annotation **bounding boxes**: store `bbox_xmin..ymax` in the observation table; classify crops.
2. Add a pretrained-embedding classifier behind an interface (`IClassifier` → `logits_for_paths`), keep the histogram as baseline.
3. Add a real `unknown` mechanism (OOD score / explicit "other" class).
4. Compare on group-level metrics with cluster bootstrap; keep only changes that win.

### Phase 4 — Mass from the image (2–4 weeks)

1. Coin detection → mm/pixel (use the annotated coin box/mask first; auto-detect later with Hough circles or a detector).
2. Food segmentation (box-prompted segmenter, or classical GrabCut baseline).
3. Top-view area + side-view height → volume with per-class shape factor → mass with physical density.
4. Learn a **residual model** `log m_true − log m_geom` per class (or a regression on geometry features) → this becomes
   `M | k, x`; its residual spread feeds the Monte Carlo.
5. Evaluate: mass MAPE and downstream calorie coverage vs oracle ablation A3.

### Phase 5 — Uncertainty hardening (1–2 weeks)

1. Test-split calibration check of T; ECE/reliability plots; consider per-class or vector scaling only if validation is large.
2. Conformal wrapper to *guarantee* coverage on held-out groups; compare interval width with pure MC.
3. Sensitivity analysis on energy density (±USDA range) — propagate as distribution.
4. Selective prediction: abstain when interval relative width or entropy exceeds a threshold; plot error vs coverage.

### Phase 6 — Service (1–2 weeks)

See §13. Include a model card, versioned artifacts, input validation, rate limits, privacy policy for uploaded images.

### Phase 7 — Beyond ECUSTFD (open-ended)

Combine with Food-101 / UEC-Food256 / Nutrition5k for classification & domain robustness; collect an in-the-wild
validation set with scale reference; user-feedback loop (corrected portions) as a new calibration set.

---

## 12. Known defects, risks and possible errors

Severity: **H** = produces wrong results/unusable, **M** = likely to bite, **L** = polish. Items are from reading the code;
none were reproduced by running it (dependencies are not installed in this environment).

### 12.1 Code-level findings

| ID | Sev | Location | Issue | Fix |
|---|---|---|---|---|
| D1 | H | `pyproject.toml` (`package-mode = false`), `cli.py` | Package is not installable and there is no console script; `cli.py` has no `__main__` guard → `python -m food_calorie_estimation.cli` does nothing; `pytest` imports `food_calorie_estimation` only if `src` is on `PYTHONPATH` | Phase 0.1 |
| D2 | H | [ingest.py:100](src/food_calorie_estimation/data/ingest.py:100) | `float(getattr(row, "_3"))`: `itertuples(index=False)` renames the invalid identifier `weight(g)` to `_<position>`. `_3` means *fourth* column; if `weight(g)` is the third column (position 2) the name is `_2` and the call raises `AttributeError`, and if the sheet has another column at that position it silently reads the **wrong column**. Layout of the real `density.xls` was not inspected | Read by name: `row_series["weight(g)"]` via `sheet.iterrows()` / `sheet.to_dict("records")`; test with a real-layout workbook |
| D3 | M | `ingest.py::build_observations` | Multi-object images produce several rows sharing one `image_path`; the classifier then gets the *same global feature* with different labels (label noise) | Use bounding-box crops (Phase 3.1) or restrict to single-object images for the baseline |
| D4 | M | `ingest.py` | Bounding boxes ignored; `view`/`frame` kept but never used (T vs S images are mixed in training, though they look very different) | Store boxes; consider training on `T` only or view-aware features |
| D5 | M | `ingest.py:21,170` | Only `coin` is a non-food label; any other non-food annotation, or a typo'd label, becomes a food class `missing_energy_density` (visible in `class_counts`, which counts *all* rows including ineligible) | Explicit alias map and allow-list |
| D6 | M | [train_vision.py:84](src/food_calorie_estimation/pipelines/train_vision.py:84), `classifier.py` | `other_or_unknown` column is always 0 with logit `−inf`; `unknown_class_policy` is validated by regex to the single value `retain_unknown_mass`, so the "policy" is not a real option | Implement OOD (§6.5) or document as placeholder |
| D7 | M | `train_vision.py` | Reported metrics are computed on the **validation split used to fit T** → optimistic; no test-split evaluation at all | Evaluate frozen model on test (Phase 5.1) |
| D8 | M | `train_vision.py` | Images decoded twice (validation, then all rows) and once more per call; features are recomputed instead of cached | Compute features once, cache to parquet/npz |
| D9 | L | `train_vision.py::_records` | Long format `N × (K+1)` rows with Python loops; fine at ~thousands, slow beyond | Vectorise / wide format |
| D10 | M | `classifier.py:16` | `input_size` has little effect on a normalised histogram (cosmetic hyper-parameter); `resize` without aspect-ratio preservation | Remove or make meaningful |
| D11 | L | [classifier.py:43](src/food_calorie_estimation/vision/classifier.py:43) | `scale` = median squared distance is a heuristic; temperature then re-fits confidence, so the two are redundant but harmless. Classes with one training row have a zero distance contribution | Document; enforce ≥ 2 groups per class |
| D12 | L | [calibration.py:21](src/food_calorie_estimation/vision/calibration.py:21) | Grid search; edge optimum not flagged | `minimize_scalar` + warning |
| D13 | M | `split.py` | Greedy assignment processes biggest groups first; with few groups per class a class may be absent from validation/test, making `fit_temperature` use a label that never appears there; no guarantee each class appears in every split | Add per-class min-groups constraint and fail loudly; report achieved counts |
| D14 | M | `prepare_data.py` | `observations.loc[eligible, "split"] = …` assigns to a column of dtype object/None; `split_counts` counts rows not groups; ineligible rows keep `split=None` so `train_vision` correctly ignores them | Add audit of groups per split |
| D15 | L | `config.py` | `ClassifierSettings.name/version`, `CalorieModelSettings.distribution` are free-form strings with no validated vocabulary (`"empirical"` is not enforced); `ExperimentConfig.seed` and `DataConfig.seed` are duplicated | Use `Literal[...]`; single seed source |
| D16 | L | `ingest.py::_image_metadata` | Reads each image three times (verify, decode, hash read) | Single pass |
| D17 | M | `ingest.py::load_mass_records` | Opens the workbook once for sheet names and again for every sheet; requires `xlrd` (legacy `.xls` only, no `.xlsx` support); hard-coded filename `density.xls` | Open once; make filename configurable |
| D18 | L | tests | No coverage of `build_observations`, `load_mass_records`, `prepare_data`, `train_vision`, CLI; the repo-config tests couple to config *values* (`apple == 62`, `n_simulations == 10_000`) so legitimate data updates break tests | Add fixture-based integration test with synthetic dataset; loosen value assertions |
| D19 | L | `.gitignore` / manifest | `data/raw/ecustfd` is ignored — good — but nothing verifies the downloaded copy matches the manifest hash (`sha256` for the dataset row is `2a8e…`, for USDA row empty) | `verify-data` command |

### 12.2 Statistical / modelling pitfalls to avoid

* **Reporting row-level metrics** where rows are correlated frames of the same portion (inflated confidence, tiny effective N).
* **Tuning on test** (including choice of class list after peeking at test errors).
* **Evaluating intervals only by width or only by coverage.**
* **Treating USDA density as exact** → over-narrow intervals and false precision; propagate density uncertainty.
* **Ignoring skew:** symmetric `mean ± 1.645σ` intervals are wrong for positive skewed calories; use quantiles of samples.
* **Mixing T and S views** with different statistical properties without noting it.
* **Calibration on too few validation rows** (e.g. < 100): temperature is stable, richer calibrators are not.
* **Class imbalance:** accuracy flattered by majority class; use macro metrics.
* **Distribution shift:** studio photos with a coin ≠ real meals; report this limitation prominently.
* **Mass dependence on class and on photo** being collapsed into a class prior → intervals that are calibrated *on average* but useless *per image*.
* **Floating point:** `softmax` is stable (max-subtraction), but `-inf` logits in the padded unknown column produce `exp(-inf)=0` fine; `np.log(np.clip(...))` guards are present — keep them in any new code.

### 12.3 Product / legal / ethical risks

* **Dataset licence** unresolved (research-only).
* **Health claims:** calorie estimates are unsuitable for medical dosing; state accuracy and intervals, add disclaimers.
* **Privacy:** user food photos may contain faces, locations (EXIF GPS), documents; strip EXIF, limit retention, encrypt at rest.
* **Cultural bias:** dataset is Chinese foods in a lab setting; classes are few.
* **Adversarial/garbage input:** non-food images must be rejected (the unknown mechanism is not yet real).

---

## 13. Turning the research code into a service

The owner's default stack (Python 3.12, FastAPI, clean architecture, UoW + repositories, pydantic-settings, async I/O,
Poetry, pytest-asyncio) maps naturally:

```
api/                FastAPI routers, request/response schemas, exception→HTTP mapping
application/        use cases: EstimateCalories, GetModelInfo (orchestrate domain + interfaces)
domain/             entities (Estimate, ClassProbability, CalorieInterval), exceptions,
                    interfaces: IClassifier, IMassEstimator, IEnergyDensityRepository, ISimulator
infrastructure/     CentroidClassifier / EmbeddingClassifier adapters, artifact loader, USDA yaml repo, logging/OTel
```

Notes:

* The existing `align_probabilities` is already an *adapter boundary* — keep it in `infrastructure`, not `domain`.
* Inference is CPU-bound → run in a thread/process pool (`run_in_executor`) behind async endpoints; keep the event loop free.
* **Endpoints:** `POST /v1/estimates` (multipart image, optional hints: `known_class`, `reference_object`), `GET /v1/models`,
  `GET /healthz`, `GET /readyz`.
* **Versioning:** return `model_version` + `energy_density_version` (both already versioned in config) in every response.
* **Artifact loading:** `vision-baseline.json` stores centroids, scale and temperature — reconstruct `CentroidClassifier`
  at startup; validate schema; fail readiness if absent.
* **Observability:** structured JSON logs and OTel spans per stage (decode, classify, simulate); never log images or EXIF.
* **Limits:** max upload size, content-type sniffing (Pillow `verify`), decompression-bomb guard
  (`Image.MAX_IMAGE_PIXELS`), request timeouts.
* **Determinism:** seed the simulation per request from a hash of the image + model version for reproducible responses.
* **Testing:** contract tests for response schema, golden-image tests, property tests (probabilities sum to 1, interval low ≤ median ≤ high).

---

## 14. Glossary and references

**Glossary.** *Aleatoric uncertainty* — irreducible randomness; *Epistemic* — lack of knowledge, reducible with data;
*Calibration* — match between predicted confidence and empirical accuracy; *ECE* — expected calibration error;
*NLL* — negative log likelihood (log loss); *Brier score* — mean squared error of probability vector; *CRPS* — continuous
ranked probability score; *Interval/Winkler score* — width plus penalty for misses; *Coverage* — fraction of truths inside
the interval; *PIT* — probability integral transform (uniform when calibrated); *OOD* — out-of-distribution;
*NCM* — nearest class mean; *Group-safe split* — all samples of a source unit in one split; *kcal/100 g* — energy density;
*USDA FDC* — FoodData Central.

**References (verify before citing).**

1. Y. Liang, J. Li, *Computer vision-based food calorie estimation: dataset, method, and experiment*, arXiv 2017 (ECUSTFD).
2. A. Myers et al., *Im2Calories: towards an automated mobile vision food diary*, ICCV 2015.
3. Q. Thames et al., *Nutrition5k: towards automatic nutritional understanding of generic food*, CVPR 2021.
4. C. Guo et al., *On calibration of modern neural networks*, ICML 2017 (temperature scaling).
5. T. Gneiting, A. Raftery, *Strictly proper scoring rules, prediction, and estimation*, JASA 2007 (CRPS, interval score).
6. A. Angelopoulos, S. Bates, *A gentle introduction to conformal prediction and distribution-free UQ*, 2021.
7. L. Bossard et al., *Food-101 — mining discriminative components with random forests*, ECCV 2014.
8. USDA FoodData Central, https://fdc.nal.usda.gov (energy = nutrient 1008).
9. B. Lakshminarayanan et al., *Simple and scalable predictive uncertainty estimation using deep ensembles*, NeurIPS 2017.

---

## 15. What was and was not verified

**Verified (by reading the repository at `f42fafd`):** layout, configs, CLI surface, data schema, algorithms in
`ingest.py`, `split.py`, `classifier.py`, `calibration.py`, `train_vision.py`, the 8-class energy-density table, the contents
of `manifest.csv` and `.gitignore`, git history (7 commits, all 2026-09-12).

**Not verified:**

* **Nothing was executed.** `numpy`, `pandas`, `pytest` etc. are not installed in the available Python (3.15); neither
  Poetry nor the test-suite were run. Whether the three test files pass is unknown.
* The real ECUSTFD data is not present (`data/raw/ecustfd` is git-ignored and absent), so `prepare-data` was never run;
  the layout of `density.xls`, the class list actually present, the 2 978 vs 2 703 reconciliation and every audit count are unknown.
* Defect D2 (`_3`) is derived from pandas/`namedtuple` renaming rules, not from running the loader.
* Statements about ECUSTFD's contents (two views, coin reference, VOC XML, measured mass) come from the dataset's public
  description and the repo's own manifest/code; bounding boxes (`<bndbox>`) are assumed from the VOC format and were not
  inspected.
* §10 comparisons describe published approaches qualitatively from general knowledge; no numbers were checked against sources.
* Typical error magnitudes in §4.1 are order-of-magnitude intuition, not measurements from this project.
