# Forest Cover Type Classification: Predicting Lodgepole Pine from Terrain

[![CI](https://github.com/Sumit95233/forest-cover-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/Sumit95233/forest-cover-classification/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.14-1B4332?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-2D6A4F)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4-0F766E)
![Tests](https://img.shields.io/badge/unit%20tests-10%20passed-52B788)

A forestry survey team has **limited field visits** and needs to identify which 30 m × 30 m plots
across the Roosevelt National Forest (northern Colorado) are dominated by **lodgepole pine**
(`Cover_Type == 2`), using only cartographic terrain and soil data (**581,012 plots, 54 features**).

This repository goes from **first-principles math derivations (Part 1)** to a **strictly leak-free,
single-shot test evaluation (Part 2)** and finishes with **spatial robustness, field economics,
calibration repair, and v2 feature engineering (Part 3)** — backed by a tested `src/` module and CI.

---

## Executive Summary (TL;DR)

- **Core Recommendation (frozen on validation before opening test):** **XGBoost (`max_depth=6`,
  150 trees)** at threshold **`0.5`**.
- **Held-Out Test Result (`n = 87,152`):** Log loss **`0.35105`** | Precision **`0.8211`** |
  Recall **`0.8721`** | **F1 = `0.8458`**.
- **Operational Impact vs Logistic Baseline:** Cuts wasted field visits by **52.0%** (`8,076` vs
  `16,833` false positives) while finding **672 more** true lodgepole pine plots.
- **Survey Budget Efficiency (Validation):** Dispatching crews to the **top 10%** highest-scored
  plots yields a **99.1% hit rate** (`2.03×` lift over random); the **top 20%** finds **39.8%** of
  all pine at **97.1% precision**.
- **Most Important Real-World Finding (Spatial Transfer):** Under **Leave-One-Wilderness-Area-Out
  (LOWO) CV**, performance drops sharply on unseen regions because **16 of 40 soil types exist in
  only 1 wilderness area** (only 1 appears in all 4). Dropping soil IDs + landmark distances to
  **8 pure-topography features (`topo8`)** boosts unseen-area F1 on **3 of 4 areas** (e.g., Rawah:
  `0.669 -> 0.744`, Comanche Peak: `0.626 -> 0.701`).
- **Same-Region v2 Ceiling (Validation-Only, `X_test` Untouched):** Adding 16 engineered terrain
  features and deeper regularized trees (`d=10, 400t`) pushes validation F1 from **`0.8473` to
  `0.9679`** (`ROC-AUC = 0.9961`) — with an explicit caveat not to confuse in-region accuracy with
  cross-region generalization.

---

## Visual Overview

### Exploratory Data Analysis
![Exploratory overview of Forest Cover Type dataset](assets/eda_overview.png)

### Core Model Selection, Discrimination & Calibration (Validation)
![Q15 validation curves](assets/q15_validation_curves.png)

### Single-Shot Held-Out Test Evaluation (`n = 87,152`)
![Q16 test evaluation](assets/q16_test_evaluation.png)

---

## Core Results (Part 2 — Frozen Q15/Q16 Protocol)

All core models share one stratified **70/15/15 split** (`random_state=42`; train `406,708`,
validation `87,152`, test `87,152`; positive rate `0.4876` in every split). Thresholds and model
settings were locked on **validation**; `X_test` was opened **once** in Q16.

| Model | Threshold | Val Log Loss | Val F1 | Test Log Loss | Precision | Recall | Test F1 |
|---|---|---|---|---|---|---|---|
| Logistic regression (L2, `C = 1`) | `0.4` | `0.51412` | `0.7610` | `0.51518` | `0.6837` | `0.8563` | `0.7603` |
| **XGBoost (`depth=6`, 150 trees)** | **`0.5`** | **`0.34936`** | **`0.8473`** | **`0.35105`** | **`0.8211`** | **`0.8721`** | **`0.8458`** |

**Test confusion matrices** (`42,495` lodgepole pine, `44,657` other):

| | Logistic: pred not pine | Logistic: pred pine | XGBoost: pred not pine | XGBoost: pred pine |
|---|---|---|---|---|
| **Actual not pine** | 27,824 | 16,833 | 36,581 | 8,076 |
| **Actual pine** | 6,106 | 36,389 | 5,434 | 37,061 |

**Where XGBoost goes wrong:**
- **Spruce/Fir (type 1)** drives **6,284** of **8,076** false positives (**77.8%** of all FPs;
  `19.8%` of all spruce/fir plots) because its elevation and terrain overlap heavily with lodgepole pine.
- **Aspen (type 5)** has the highest *within-species* false-positive rate (**910 / 1,433 = 63.5%**)
  because its entire elevation band sits inside lodgepole pine's range, though it contributes only
  `11.3%` of all FPs.

---

## Beyond the Baseline (Part 3 — Strict Non-Test Diagnostics)

> Because Q16 opened `X_test` once for the frozen recommendation, **every Part 3 experiment runs
> strictly on `X_train` / `X_val` or Leave-One-Wilderness-Area-Out CV** — `X_test` is never reused.

### 1. Spatial Generalization Audit (Leave-One-Wilderness-Area-Out CV)
![LOWO spatial CV](assets/part3_lowo_spatial_cv.png)

| Held-Out Wilderness Area | Plots | Pine Rate | Elevation Band F1 | Logit-50 F1 / AUC | XGB-50 F1 / AUC | XGB-`topo8` F1 / AUC |
|---|---|---|---|---|---|---|
| **WA 1: Rawah** | 260,796 | 56.1% | `0.785` | `0.030` / `0.642` | `0.669` / `0.718` | **`0.744`** / **`0.766`** |
| **WA 2: Neota** | 29,884 | 30.1% | `0.223` | `0.083` / `0.619` | `0.156` / `0.579` | **`0.276`** / **`0.618`** |
| **WA 3: Comanche Peak** | 253,364 | 49.4% | `0.715` | `0.510` / `0.590` | `0.626` / `0.687` | **`0.701`** / **`0.718`** |
| **WA 4: Cache la Poudre** | 36,968 | 8.2% | `0.544` | `0.154` / `0.287` | `0.398` / **`0.822`** | `0.294` / `0.767` |

*(For reference, a 1-feature `Elevation Band [2500 m, 3100 m]` fit on `X_train` hits `F1 = 0.7430` on the random validation split.)*

### 2. Field-Visit Budget & Cost-Sensitive Thresholding
![Field-visit budget and cost curves](assets/part3_budget_cost_curves.png)

- **Top-K ranked dispatch (validation):** Top **10%** → `99.1%` precision (`2.03×` lift);
  Top **20%** → `97.1%` precision, `39.8%` recall; Top **50%** → `83.4%` precision, `85.6%` recall.
- **Asymmetric cost optimization:** If a wasted visit (`FP`) costs **3×** a missed pine plot (`FN`),
  raising threshold `0.50 -> 0.72` cuts expected cost by **23.4%** (`91.3%` precision). At **5×**,
  threshold **`0.78`** cuts cost by **42.0%** (`94.2%` precision).

### 3. Feature Importance (`total_gain`) & Error Driver Signatures
![Feature importance and error signatures](assets/part3_feature_importance_errors.png)

Using `importance_type="total_gain"` (avoiding XGBoost's per-split `gain` bias toward rare one-hot
soil columns), **`Elevation` accounts for 50.2% of all split gain across the 150 trees**, followed
by `Horizontal_Distance_To_Roadways` (`10.8%`), `Fire_Points` (`8.3%`), and `Hydrology` (`5.1%`).
Median terrain profiles confirm why **FP Spruce/Fir** (`2,966 m`) fools the model while **TN**
(`3,147 m`) separates cleanly.

### 4. Calibration Repair & Validation-Only v2 Benchmark
![Calibration and v2 progression](assets/part3_v2_benchmark.png)

| Method / Model (Validation-Only) | Val Log Loss | ROC-AUC | PR-AUC | Best `t` | Val F1 |
|---|---|---|---|---|---|
| Elevation Band `[2500–3100 m]` (1 feat) | — | — | — | — | `0.7430` |
| Logistic Regression `C=1` (54 feats) | `0.51412` | `0.8268` | `0.8020` | `0.4` | `0.7610` |
| Q14 Ref XGBoost `d=3, 150t` (54 feats) | `0.44571` | — | — | `0.5` | `0.7952` |
| Q15 XGBoost `d=6, 150t` (54 feats) | `0.34936` | `0.9295` | `0.9232` | `0.5` | `0.8473` |
| XGBoost `d=6, 150t` + 16 eng. features (70) | `0.32560` | `0.9414` | `0.9360` | `0.5` | `0.8615` |
| XGBoost `d=6, 400t` + 16 eng. features (70) | `0.23333` | `0.9737` | `0.9716` | `0.5` | `0.9108` |
| **XGBoost `d=10, 400t` + 16 eng. features (70)** | **`0.10297`** | **`0.9961`** | **`0.9960`** | **`0.5`** | **`0.9679`** |

**Post-hoc calibration (internal 85/15 split of `X_train` → evaluated on `X_val`):**
Isotonic regression cuts Expected Calibration Error from **`0.04303` → `0.00536` (`-87.5%`)** and
log loss from `0.35222` → `0.33815` (Platt sigmoid: `ECE = 0.01411`).

---

## Model Card

| Field | Details |
|---|---|
| **Model & Task** | Binary classification: Lodgepole Pine (`Cover_Type == 2`) vs all other forest cover types from cartographic features. |
| **Dataset** | UCI / Kaggle [Forest Cover Type](https://www.kaggle.com/datasets/uciml/forest-cover-type-dataset) (`581,012` plots, 4 Roosevelt National Forest wilderness areas, 0 missing values, 0 duplicates). |
| **Intended Use** | Prioritizing field-survey visits and triage queues within northern Colorado ecosystems with similar elevation and soil coverage. |
| **Out-of-Scope** | Zero-shot deployment in ecologically distinct regions without retraining/recalibration (see LOWO audit above), or regulatory/conservation decisions without field verification. |
| **Key Limitations** | Random-split metrics overestimate spatial transfer; 16/40 soil types appear in only one wilderness area; road/fire distances encode local geography. |
| **Monitoring Plan** | Track predicted probability drift, elevation/soil out-of-distribution rates, periodic field-verified precision/recall, and recalibrate thresholds whenever the local pine base rate shifts. |

---

## What `project.ipynb` Covers

- **Part 1 (Q1–Q9) — Theory & Hand Derivations:** Linear vs logistic regression, L2 unit-scaling
  effects, odds/log-odds, log loss, boosted stumps, gradients/curvatures, `reg_lambda` vs `gamma`,
  and exact worked derivations on a 4-plot toy problem (cross-verified to machine precision).
- **Part 2 (Q10–Q16) — Core Implementation:** NumPy & finite-difference checks, cross-platform data
  audit + one-hot integrity assertions, OLS/Ridge diagnostics, Logistic `C` sweep & odds ratios,
  controlled XGBoost depth vs `reg_lambda` learning curves, validation threshold sweep & reliability
  diagram, single-shot test evaluation & survey team note.
- **Part 3 (3A–3D) — Production & Research Extensions:** Elevation-band baseline, LOWO spatial CV &
  `topo8` transfer experiment, top-K visit budget & cost-optimal thresholding, `total_gain` feature
  importance & terrain error signatures, Platt/Isotonic calibration, and validation-only v2 benchmark.

---

## Quickstart & Automated Tests

```bash
git clone https://github.com/Sumit95233/forest-cover-classification.git
cd forest-cover-classification
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

1. **Run unit tests** (no dataset download required — runs on synthetic data in `< 0.2s`):

   ```bash
   python -m unittest discover -s tests -v
   ```

2. **Reproduce the full notebook** (~2 minutes on laptop CPU):
   - Download `covtype.csv` from [Kaggle](https://www.kaggle.com/datasets/uciml/forest-cover-type-dataset)
     and place it at `Data/covtype.csv` (the path resolver handles both `Data/` and `data/` on
     Linux, macOS, and Windows).
   - Open `project.ipynb` in VS Code or Jupyter and select **Restart and Run All**.

---

## Repository Structure

```text
forest-cover-classification/
├── project.ipynb                  # Full Part 1 (theory), Part 2 (core), and Part 3 (bonus) notebook
├── src/
│   ├── __init__.py
│   └── forest_cover.py            # Reusable splitting, feature engineering, metrics, calibration & baseline utils
├── tests/
│   └── test_forest_cover.py       # 10 stdlib unit tests verifying Q6-Q9 math, features, splits & metrics
├── assets/                        # 10 publication-grade 200-DPI figures generated directly by the notebook
├── .github/workflows/ci.yml       # Automated unit tests + notebook JSON validation on every push/PR
├── requirements.txt               # Exact pinned environment versions
├── .gitignore
└── Data/                          # covtype.csv (gitignored)
```
