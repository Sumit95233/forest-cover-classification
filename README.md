# Forest Cover Type: Can Terrain Predict Lodgepole Pine?

A survey team needs to decide which 30 × 30 m forest plots to visit. This project
predicts whether lodgepole pine (Cover_Type == 2) is the dominant cover type using
terrain and location features. Precision and recall are valued equally, so F1 is the
main metric.

## What is in this project

**Part 1: Theory and derivations**
- Linear regression, L2 regularization, logistic regression, boosted trees
- Hand derivations on a four-plot toy example (squared-error and ridge solutions,
  logistic gradients, XGBoost leaf weights and split gain)

**Part 2: Implementation**
- NumPy checks that reproduce the hand calculations
- Stratified 70/15/15 split (seed 42), used for every model
- Ridge and L2 logistic regression baselines
- Controlled XGBoost comparisons (depth, reg_lambda)
- Validation-based threshold selection, then a single test evaluation
- Short note to the survey team

## Dataset

[Forest Cover Type (Kaggle)](https://www.kaggle.com/datasets/uciml/forest-cover-type-dataset)
· [Feature dictionary (UCI)](https://archive.ics.uci.edu/dataset/31/covertype)

The data file is not stored in this repo. Download `covtype.csv` and place it at:

    data/covtype.csv

## How to run

    python -m venv venv
    venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
    pip install -r requirements.txt
    jupyter notebook project.ipynb

Then use Run All. All random seeds are set to 42.

## Results

| Model | Threshold | Precision | Recall | F1 | Log loss |
|---|---|---|---|---|---|
| Logistic regression | [ ] | [ ] | [ ] | [ ] | [ ] |
| XGBoost | [ ] | [ ] | [ ] | [ ] | [ ] |

Recommendation: [ ]

## Tech stack

Python, NumPy, pandas, scikit-learn, XGBoost
