# Confirmatory test of the log-loss-tuned variant

Written 2026-12-19, and committed before any model was scored on the data named below. Nothing here may change after that run; any further analysis of the validation set is exploratory and must be labelled so.

## Why this exists

The pre-specified protocol tunes logistic regression by cross-validated AUC. The calibration analysis on the test set showed that, on encoder embeddings at small budgets, this gives nearly flat probabilities (median calibration slope about 18 at 50 defaults). A variant tuned by cross-validated log loss (logreg_ll in src/02_run_baselines.py) was then added and looked better on the test set in both AUC against tuned LightGBM and calibration. Because the variant was chosen after seeing test-set results, those results cannot confirm it. This document fixes a test of it on data that no script has scored.

## Data

The validation part of each split, which no script has used so far (src/02_run_baselines.py scores only the test part, and src/06_pretrain.py uses the split only to keep validation and test histories out of the pretraining pool). On the random split it is the stratified 20 percent made with seed 42; on the ID-order split it is the middle 20 percent of application IDs, which lies between the training and test parts.

## Comparisons

A is logreg_ll on frozen embeddings, B is tuned LightGBM on the hand-built features, with the same label draws (seed 42), the same tuning protocol as the grid, and no retraining of any encoder. On the random split A uses each of the three full-pool encoders (coles_random_pall with pretraining seeds 42, 43 and 44); on the ID-order split A uses coles_time_pall. Budgets are 50, 100 and 200 labelled defaults with 20 label draws each.

That gives 9 comparisons on the random split and 3 on the ID-order split. Measures are the AUC difference A minus B, the Brier difference A minus B, and the calibration slope of A.

## Inference

The paired bootstrap method of src/07_paired_bootstrap.py as of this commit (later changes to it may only add options for which rows are scored and where output goes): 1,000 replicates, seed 42, Poisson(1) weights on validation rows shared by A and B, label draws resampled, two-sided p from the observed difference over its bootstrap standard error, Holm adjustment within each split over the comparisons listed above. Calibration slopes come from src/08_calibration.py.

## Criteria, decided now

C1, the primary criterion: at 50 and at 100 defaults, the AUC difference is positive with Holm-adjusted p below 0.05, for each of the three random-split encoders and for the ID-order encoder (8 cells). The variant is called confirmed only if all 8 cells pass; otherwise it is reported as not confirmed, naming the cells that failed.

C2: in the same 8 cells, the Brier difference is negative with its 95 percent bootstrap interval entirely below zero.

C3: the median calibration slope of A over the 20 draws lies between 0.8 and 1.25 at 50, 100 and 200 defaults, for each encoder.

Results at 200 defaults are reported but are not part of C1 or C2. C2 and C3 are reported as passed or failed separately from C1. Every outcome is reported, including failure.

## Outcome (added after the run, 2026-12-19)

The protocol above is unchanged since commit 3e27aaa. The run used commit 50a6e9c; its files are in results/validation/ (grid CSVs with eval_set val, paired_bootstrap.csv, calibration_summary.csv). The first launch of the validation grids at 0afcedb scored the same models but stopped in a summary step of the Kaggle wrapper; it was rerun unchanged after that wrapper fix, and no validation number was looked at in between.

C1 passed in all 8 cells: the AUC gain of logreg_ll on embeddings over tuned LightGBM on features ranged from 0.037 to 0.043 at 50 defaults and 0.022 to 0.027 at 100 defaults, every Holm-adjusted p below 0.0001. C2 passed in all 8 cells: every Brier difference was negative with its 95 percent interval below zero. C3 passed in all 12 cells: median calibration slopes ran from 0.91 to 0.98. At 200 defaults, reported but outside the criteria, the gain was 0.0075 to 0.0124 with Holm p from 0.0001 to 0.021. The variant is confirmed.
