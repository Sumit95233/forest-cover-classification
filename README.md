# Forest Cover Type: Can Terrain Predict Lodgepole Pine?

A survey team has limited field visits and wants to know which 30 m × 30 m forest plots are
dominated by **lodgepole pine** (`Cover_Type == 2`). This project predicts that from terrain and
soil measurements, compares four models, and recommends one model and one decision threshold.
Precision and recall are valued equally, so **F1** is the main decision metric.

**Recommendation: XGBoost (depth 6) at threshold 0.5.** On 87,152 held-out test plots it reaches
F1 = 0.8458: about 82 of every 100 flagged plots are lodgepole pine, and about 13% of the
lodgepole plots are missed.

## Results

All models use one stratified 70/15/15 split (seed 42). Thresholds and model settings were chosen
on the **validation** set; the test set was opened once, after the choices were recorded.

| Model | Threshold | Test log loss | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic regression (L2, C = 1) | 0.4 | 0.5152 | 0.6837 | 0.8563 | 0.7603 |
| **XGBoost (depth 6, 150 trees)** | **0.5** | **0.3511** | **0.8211** | **0.8721** | **0.8458** |

Validation F1 was 0.7610 (logistic) and 0.8473 (XGBoost), so the test results match validation
closely and the thresholds do not appear to be over-tuned.

**Test confusion matrices** (87,152 plots: 42,495 lodgepole pine, 44,657 other):

| | Logistic: predicted not pine | Logistic: predicted pine | XGBoost: predicted not pine | XGBoost: predicted pine |
|---|---|---|---|---|
| Actual not pine | 27,824 | 16,833 | 36,581 | 8,076 |
| Actual pine | 6,106 | 36,389 | 5,434 | 37,061 |

**Where XGBoost goes wrong.** Spruce/fir (cover type 1) causes 6,284 of the 8,076 false positives
(77.8%), which is 19.8% of all spruce/fir test plots. Aspen (type 5) is wrongly flagged most
often relative to its size (63.5% of its 1,433 plots) but is rare.

## Key findings

- **L2 regularization barely helps logistic regression here.** Validation log loss was 0.51688,
  0.51412 and 0.51414 for C = 0.01, 1 and 100. With about 400,000 training rows and 54 features,
  the model is limited by being linear, not by overfitting. The model with C = 1 improves on
  always predicting the training positive rate (log loss 0.6928) by about 26%.
- **Depth matters far more than leaf regularization for XGBoost.** Increasing depth from 3 to 6
  lowered validation log loss from 0.4457 to 0.3494 (F1 at 0.5: 0.7952 to 0.8473) while the
  train/validation gap widened from 0.0007 to 0.0046. Raising `reg_lambda` from 1 to 10 changed
  validation log loss only from 0.4457 to 0.4467.
- **Odds interpretation.** In the logistic model, one standard deviation more elevation (about
  280 m) multiplies the odds of lodgepole pine by about 0.21, holding other features fixed.
- **The threshold is a trade-off.** Raising it increases precision and lowers recall; F1 peaks
  at 0.4 for logistic regression and at 0.5 for XGBoost.

## What the notebook covers

**Part 1: Theory and derivations** (written answers and worked examples on four toy plots)
1. Linear regression: what it estimates; why a line can leave the probability range
2. L2 regularization and the effect of changing units
3. Logistic regression: sigmoid, odds, log-odds and log loss
4. Boosted trees and decision stumps
5. Gradient, curvature, learning rate, depth, `reg_lambda` and `gamma` in XGBoost
6. Least-squares solution: b = 0.5, w = 0.1
7. Ridge solution: w = 1 / (10 + 4λ)
8. One logistic gradient step and precision/recall/F1 at two thresholds
9. XGBoost leaf weights, split gain and updated probabilities

**Part 2: Implementation**
10. NumPy checks reproducing the hand calculations (including a numerical derivative check)
11. Data summary, leakage check and the stratified split
12. Linear and ridge regression baselines
13. Logistic regression at C = 0.01, 1, 100
14. Controlled XGBoost comparisons (depth 6 only, `reg_lambda` = 10 only)
15. Threshold selection on validation data (0.1 to 0.9) and recommendation
16. Test evaluation, error analysis and a note to the survey team

## Dataset

Forest Cover Type data (581,012 plots, 54 features, 7 cover types, no missing values):
[Kaggle](https://www.kaggle.com/datasets/uciml/forest-cover-type-dataset) ·
[Feature dictionary (UCI)](https://archive.ics.uci.edu/dataset/31/covertype)

- Features: 10 quantitative terrain measures, 4 wilderness-area indicators, 40 soil-type indicators.
- Target: 1 if `Cover_Type == 2` (lodgepole pine), else 0. Lodgepole pine is 48.8% of plots
  (283,301 plots).
- `Cover_Type` is the label itself and is removed from the predictors to avoid leakage.
- Split: train 406,708 / validation 87,152 / test 87,152 rows, positive rate 0.4876 in each.

The data file is **not stored in this repository** because of its size.

## How to run

1. Clone the repository and create an environment:

   ```bash
   git clone https://github.com/Sumit95233/forest-cover-classification.git
   cd forest-cover-classification
   python -m venv .venv
   .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Download `covtype.csv` from Kaggle and place it at `Data/covtype.csv`
   (the notebook reads `data/covtype.csv`; Windows ignores letter case, but on Linux or macOS
   name the folder `data`).

3. Open `project.ipynb` in VS Code or Jupyter and choose **Restart and Run All**.
   All random seeds are fixed (`random_state=42`); the whole notebook runs on a laptop CPU
   in a few minutes.

## Package versions

| Package | Version |
|---|---|
| Python | 3.14 |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| scikit-learn | 1.9.1 |
| xgboost | 3.4.1 |
| matplotlib | 3.11.2 |

The full list is in `requirements.txt`.

## Limitations

- The data covers only four northern Colorado wilderness areas. The random split places
  neighbouring plots in both training and test sets, so results may be optimistic for a
  completely new region.
- Before using the model elsewhere: test on a held-out wilderness area, compare terrain and
  cover-type mix with the new region, re-choose the threshold there and re-check calibration.

## Repository structure

```
forest-cover-classification/
├── project.ipynb        # Part 1 answers, Part 2 code and results, team note
├── requirements.txt     # package versions
├── README.md
├── .gitignore
└── Data/                # covtype.csv (not tracked by git)
```