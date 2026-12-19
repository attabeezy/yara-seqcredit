# Fine-tuning protocol: Alfa

Written 2026-12-19 and committed before any fine-tuned model was trained or scored. Everything below is fixed now. Anything not fixed here is exploratory and must be labelled so. Code may still change in how it runs, not in what is compared or how it is judged.

## Question

Steps 3 and 4 used the encoder frozen: its embeddings went through the same LightGBM and logistic regression grid as the hand-built features. A reviewer will ask whether training the encoder end to end on the labelled defaults changes the answer. Two questions follow. Does fine-tuning the full-pool encoder beat tuned LightGBM on features, and at which budgets? Does it beat the frozen encoder with a logistic head? A third question keeps the controls of the frozen curves: does pretraining still matter once the encoder is fine-tuned, and does sequence order?

## Data, split and label draws

Alfa only, random split only (stratified by flag and product, 60/20/20, seed 42). The ID-order split, the replications and the other pretraining seeds are not fine-tuned. Each run uses the same labelled subset as the grid: src/splits.py draw_labelled with the generator seeded by (42, budget, draw). Test rows are the grid's test rows. The validation part has been used once (docs/confirmatory-logloss.md) and is not touched.

## Model and training, fixed in advance

The network is the src/coles.py encoder with a linear layer on its last hidden state, giving one logit. The encoder starts from the saved weights of a pretraining run (encoder.pt from src/06_pretrain.py). The bias of the linear layer starts at the logit of the labelled subset's default rate, and its weights start at zero. The input is every kept transaction of the history (the most recent 512), as in the embeddings.

The loss is unweighted binary cross-entropy, so defaults keep their natural ratio. The optimiser is AdamW with weight decay 0.01, learning rate 1e-4 for the encoder and 1e-3 for the linear layer, constant, with gradient norm clipped at 1. Batches hold 128 histories, grouped by similar length within blocks of 50 batches to save padding. Mixed precision is used on the GPU.

The number of epochs is chosen inside the labelled subset only. 20 percent of the labelled histories, stratified by flag, are held out. The model trains on the other 80 percent for at most 20 epochs, stopping after 3 epochs without improvement in held-out log loss, and the best epoch count E is kept. The model is then trained again from the same starting weights on the whole labelled subset for E epochs and scores the test rows. This mirrors the grid, which chooses the number of boosting rounds by inner cross-validation and then refits on everything. None of these settings were tuned on any test or validation result.

## Runs

Each run is named by its starting encoder, with the same budgets and draws as the grid unless stated.

ft_random_pall: from the full-pool encoder (coles_random_pall). Budgets 50, 100, 200, 400 (20 draws each), 800 (10), 1600 (5), 3200, 6400 (3 each), 13554 (1).

ft_random_p0: from the untrained encoder (coles_random_p0), that is, the same network trained on the labels alone. Same budgets and draws.

ft_random_pall_shuf: from the shuffled-sequence encoder (coles_random_pall_shuf), fine-tuned on the same shuffled histories. Budgets 50, 400 and 6400, draws 0 to 2.

ft_random_pall_perm: label-permutation control, from the full-pool encoder with the labels of each labelled subset permuted as in the grid. Budgets 400 and 6400, draws 0 to 2.

The two controls use fewer budgets and draws than the frozen controls to keep GPU time within the Kaggle quota.

## Comparisons and inference

src/07_paired_bootstrap.py, unchanged in method: Poisson(1) weights on test rows, label draws resampled, Wald p, Holm within each family. Where the two sides have different draws, only the draws both have are compared. Four families, each across every budget available to both sides:

ft_primary: ft_random_pall minus tuned LightGBM on features.
ft_frozen: ft_random_pall minus logistic regression (AUC-tuned) on frozen coles_random_pall embeddings, and minus logreg_ll on the same embeddings.
ft_pretrain: ft_random_pall minus ft_random_p0.
ft_order: ft_random_pall minus ft_random_pall_shuf.

src/08_calibration.py reports calibration slope, ECE, Brier score and mean predicted over observed rate for every run. The permutation control should give AUC near 0.5.

## How the results will be read

Fine-tuning beats tuned boosting at a budget if ft_primary is above 0 with Holm-adjusted p below 0.05, and loses to it if below 0 with the same threshold. Otherwise the difference at that budget is not significant. The same reading applies to the other families. A loss or a null result is reported as plainly as a gain. Results are conditional on one pretraining seed and one fine-tuning seed (42), and the paper says so.

## Outcome

Run on Kaggle: finetune-pall and finetune-p0 at commit 0d10276, finetune-controls at 2af7508, the bootstrap-finetune kernel at 0a008aa; code under src/, kaggle/ and tests/ is identical across these commits. Bootstrap and calibration came from that kernel, with the five Alfa grid kernels, the log-loss grid and the three fine-tuning kernels as sources. The ft_* rows were appended to results/paired_bootstrap.csv and to the calibration files; the other rows of those files are unchanged, since Holm is applied within each family and the ft families hold only fine-tuning rows. Per-run results are results/ft_random_pall_random.csv, ft_random_p0_random.csv, ft_random_pall_shuf_random.csv and ft_random_pall_perm_random.csv.

ft_primary, fine-tuned full-pool encoder minus tuned LightGBM on features. Fine-tuning wins at 50 defaults (+0.0369 AUC, Holm p below 1e-8) and 100 (+0.0207, Holm p below 1e-4). It is not significantly different at 200 (+0.0074, Holm p 0.06), 400 (-0.0029, Holm p 0.72) and 13554 (+0.0005, Holm p 0.83). It loses at 800 (-0.0102, Holm p 0.001), 1600 (-0.0155), 3200 (-0.0154) and 6400 (-0.0083, Holm p 0.009).

ft_frozen. Against logistic regression on frozen full-pool embeddings, fine-tuning is not significantly different from 50 to 3200 defaults, and better at 6400 (+0.0111, Holm p below 1e-5) and 13554 (+0.0213). Against logreg_ll on the same embeddings the result is the same: no significant difference up to 3200, better at 6400 and 13554. (From 800 defaults up, logreg and logreg_ll chose the same regularisation in every draw, so their rows coincide.)

ft_pretrain, fine-tuning from the full-pool encoder minus from the untrained encoder: positive at every budget, from +0.137 at 50 defaults to +0.012 at 13554, every Holm p below 1e-7.

ft_order, fine-tuning on ordered minus shuffled histories: +0.084 at 50, +0.055 at 400 and +0.022 at 6400 defaults, every Holm p below 1e-14.

The label-permutation control gives AUC between 0.469 and 0.579 over its six runs (three draws each at 400 and 6400): near chance, with the spread expected from three draws.

Calibration (results/calibration_summary.csv). The fine-tuned full-pool model's median calibration slope is between 0.70 and 0.94 across budgets, its ECE between 0.0031 and 0.0074 and its mean predicted over observed rate between 0.88 and 1.00. At every budget its ECE is above that of logreg_ll on frozen embeddings (0.0007 to 0.0017).

Reading, as fixed above. End-to-end fine-tuning gives the same picture as the frozen encoder: it beats tuned boosting only at the smallest budgets (50 and 100 defaults), loses from 800 to 6400, and is level at the full label set. It adds nothing over a frozen encoder with a logistic head until 6400 defaults, and its probabilities are less well calibrated than the log-loss-tuned head. Pretraining and sequence order both matter after fine-tuning, at every budget tested. One pretraining seed and one fine-tuning seed (42).
