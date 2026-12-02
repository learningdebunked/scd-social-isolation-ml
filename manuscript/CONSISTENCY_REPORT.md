# Consistency Report: Manuscript vs Repository

Prepared by checking `manuscript/loneliness_scd_manuscript.tex` against `src/`,
`README.md`, `REPRODUCIBILITY.md`, `requirements.txt` and git history.
No results were changed. Items need a decision from the corresponding author.

## A. Paper vs code (cannot be traced to code in this repo)

| # | Paper says | Repo shows | Evidence |
|---|-----------|------------|----------|
| A1 | Class imbalance handled with SMOTE | Only XGBoost `scale_pos_weight` (1-8, Optuna-tuned); no SMOTE anywhere | `src/models.py` lines 26, 134; `.tex` line ~283 |
| A2 | Five models incl. LightGBM and a stacking ensemble | Baselines are LogReg, DecisionTree, RandomForest, GradientBoosting, NaiveBayes + XGBoost; no LightGBM or stacking in any commit | `src/models.py`; `git grep` on initial commit |
| A3 | MSII = weighted sum of 5 derived features (MSII_COMPOSITE, MSII_HIGH, MSII_D1-D3), range 0-20, high threshold 12.5 | MSII = mean abs SHAP over 8 existing features, z-standardised | `src/shap_utils.py` lines 148-166 |
| A4 | 33 candidate predictors (31 active) | 117 candidates; LASSO keeps 40 by default | `src/features.py` lines 7, 163, 489 |
| A5 | xgboost 3.2.0, scikit-learn 1.5.2, lightgbm 4.7.0, SHAP 0.49.1 | xgboost 2.0.3, scikit-learn 1.4.0, lightgbm 4.3.0, shap 0.44.1 | `requirements.txt` |
| A6 | Subgroup n for age groups | 27,877 + 30,603 + 10,091 = 68,571, not 70,597 | Table 4 |

## B. Paper vs repository documents

| # | Item | Paper | Other document |
|---|------|-------|----------------|
| B1 | Age >=80 AUROC | 0.6734 (0.6593-0.6863) | REPRODUCIBILITY.md: 0.7031 (0.6900-0.7161) |
| B2 | Age 50-64 AUROC | 0.8166 | REPRODUCIBILITY.md: 0.8172 |
| B3 | Bootstrap resamples | 500 | REPRODUCIBILITY.md: 1,000 |
| B4 | Optuna n_estimators range | not stated | REPRODUCIBILITY.md: 100-1000; models.py: 400-1200 |
| B5 | Outcome variable | CIMEMLO1 | REPRODUCIBILITY.md / code: CIMEMLOS |
| B6 | Index name | Multi-dimensional Social Isolation Index | shap_utils.py: Social Isolation Mean Importance Index; REPRODUCIBILITY.md: Modifiable Social Isolation Index |
| B7 | Per-year SCD prevalence | Table 1: 16.9% / 17.0% | REPRODUCIBILITY.md: 17.0% / 17.0% (README aligned to Table 1 in PR #4) |

## C. Missing from the repository

- Notebooks 02-07, `results/`, `figures/` (listed in README, never committed)
- `data/download_brfss.sh` (referenced in README and data/README.md)
- `RESULT_MANIFEST.json` (the paper's stated source of numbers; confirmed unavailable)
- Figure 1 and Figure 5 image files (README lists Figure2-4 only)
- JMIR AI required statements absent from the paper: Consent for Publication; STROBE reporting

## D. Limits of the automated check

`stage6_claim_guard.py` checks that numbers appear in the .tex and match
`external_values.yaml`, which was edited to match the paper. It therefore cannot
detect numbers that are wrong at the source.

## E. Decision needed

1. Update the paper to describe what the repo's code does, and re-run to obtain its numbers; or
2. Locate the original scripts that produced the paper's numbers; or
3. Remove claims that have no supporting code.

Re-running requires a machine that permits scipy and scikit-learn.