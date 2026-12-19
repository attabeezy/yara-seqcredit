# Replication protocol: Home Credit and Amex

Written 2026-12-19, and committed before any model was trained or scored on either dataset. Only the data profile (results/replications/profile.json: IDs, labels, dates and history lengths) has been looked at. Nothing below may change after the first scoring run; anything not fixed here is exploratory and must be labelled so. Code may still change in how the data are read and stored, not in what is compared or how it is judged.

## What is being replicated

Four findings from Alfa (results/paired_bootstrap.csv, results/calibration_summary.csv): logistic regression on full-pool embeddings beats tuned LightGBM on features at 50 and 100 defaults; it loses at large budgets; pretraining and sequence order both add AUC; and the log-loss-tuned head (logreg_ll) keeps the small-budget gain with calibration slope near 1. logreg_ll was confirmed on the Alfa validation set (docs/confirmatory-logloss.md), so here it is pre-specified, not secondary.

## Data and inputs

Both models see the histories only, as on Alfa. The Home Credit application form (about 120 static fields) and the bureau and previous-application tables are not used, so the question stays the one asked on Alfa: what a history alone gives.

Home Credit: one row per application in application_train (307,511, 24,825 defaults). The history is the events from installments_payments, POS_CASH_balance and credit_card_balance for that application's SK_ID_CURR, merged in time order (months converted to days as 30 per month), with a field naming the source table, truncated to the most recent 512 events. Applications with no events are kept (about 5 percent; their features are missing and their sequence is a single empty event), so the labelled population is the whole file.

Amex: one row per customer in train_labels (458,913, 118,828 defaults). The history is that customer's statements in date order, all 188 features, at most 13. The competition's data page states that the non-defaults were subsampled at 5 percent, so the 25.9 percent default rate is not a natural rate (unweighted it would be about 1.7 percent); budgets keep the dataset's own ratio, and calibration measures are relative to that rate. The paper must say so.

Hand-built features for the baseline, fixed now. Home Credit: per source table, the count of events and the mean, standard deviation, minimum, maximum and most recent value of every numeric field, plus derived days late (DAYS_ENTRY_PAYMENT minus DAYS_INSTALMENT) and payment ratio (AMT_PAYMENT over AMT_INSTALMENT) for instalments, the same five statistics for those, and the share of each contract status. Amex: the number of statements, and for each numeric feature the last value, mean, standard deviation, minimum and maximum; for each categorical feature the last value (coded by sorted value, missing kept missing) and the number of distinct values. The categorical features are the 11 the competition's data page names: B_30, B_38, D_114, D_116, D_117, D_120, D_126, D_63, D_64, D_66 and D_68 (checked against the page on 2026-12-19). Both use the same LightGBM and logistic regression code and tuning as Alfa.

Encoder inputs: categorical fields embedded (Home Credit: source table and contract status; Amex: the 11 categorical features, missing as its own code), numeric fields put on a signed log scale as on Alfa and then standardised with statistics from the training part's histories, clipped at 8 standard deviations, missing values set to zero with a missing flag for each numeric field that has missing values. Home Credit fields that belong to another source table are zero without a flag, since the source field already says which apply. Time enters as numeric fields: days before the application for Home Credit, and for Amex days before the last statement and days since the previous one. (This paragraph was made more specific before any scoring, at the time the build code was written.)

## Split and budgets

One split per dataset: random, stratified by default flag, 60/20/20, seed 42. No ID-order or date split exists (Home Credit's default rate is flat across ID tenths and its competition test IDs sit inside the train range; every Amex customer's last statement is in March 2018), so the drift finding rests on Alfa alone. The validation part is held back unused.

Budgets and draws as on Alfa: 50, 100, 200, 400 (20 draws each), 800 (10), 1600 (5), 3200, 6400 (3 each), 13554 (1), seed 42, models lgbm, logreg and logreg_ll on features and on every embedding set.

## Encoder and pretraining

The Alfa encoder and loss (src/coles.py) and src/06_pretrain.py settings, unchanged except the slice lengths, which follow the shorter histories and are fixed here, not tuned: Home Credit slices of 8 to 64 events, Amex 3 to 13 statements. Pretraining seed 42, 20,000 steps, batch 128, 4 slices per history. Pools nested from the training part only: 0 (untrained), 1,000, 10,000, 100,000 and all training histories. Shuffled-sequence control at the full pool. Label-permutation control at budgets 400 and 6400 with 3 draws, on features and on full-pool embeddings.

## Inference

src/07_paired_bootstrap.py as on Alfa: 1,000 replicates, seed 42, Poisson(1) weights on test rows shared by both sides, label draws resampled, Wald p, Holm within each family per dataset. Families as in its docstring (primary, same_head, order, pretrain, logloss), with logloss now pre-specified. Calibration from src/08_calibration.py.

## Criteria, decided now

Each dataset is judged on its own, and every outcome is reported, including failure.

R1, the main finding: logreg on full-pool embeddings minus lgbm on features has positive AUC difference with Holm p below 0.05 at 50 and at 100 defaults.

R2: the same for logreg_ll on full-pool embeddings, in the logloss family.

R3, the crossover: logreg on full-pool embeddings minus lgbm on features is negative with Holm p below 0.05 at 6400 and 13554 defaults.

R4: full pool minus untrained encoder, and full pool minus shuffled sequence, both positive with Holm p below 0.05 at 50, 400 and 6400 defaults, with the logreg head.

R5: median calibration slope of logreg_ll on full-pool embeddings between 0.8 and 1.25 at 50, 100 and 200 defaults.

A finding is called replicated on a dataset only if its criterion passes in every cell named; otherwise it is reported as not replicated, naming the failed cells. If R1 fails, the paper says the Alfa small-budget gain did not carry over to that dataset, whatever R2 to R5 show.

## Outcome: Home Credit

Run on Kaggle on 2026-12-19, as specified above, with no reruns. Pretraining ran at commit de251e1 for the first three pool sizes and at 0d10276 for the rest and for all grids and the bootstrap; the commits between them add fine-tuning code and change src/07_paired_bootstrap.py to compare only draws both sides have, which gives the same result here because every compared pair has the same draws. All grids are complete (306 runs per feature set). Numbers below are from results/replications/homecredit/paired_bootstrap.csv and calibration_summary.csv.

R1, not replicated. Logistic regression on full-pool embeddings minus LightGBM on features: at 50 defaults +0.0011 AUC (95 percent interval -0.0117 to 0.0124, Holm p 1.0), failing; at 100 defaults +0.0187 (0.0112 to 0.0268, Holm p 0.0002), passing. As fixed above, the paper says the Alfa small-budget gain did not carry over to Home Credit.

R2, replicated. logreg_ll on full-pool embeddings minus LightGBM on features: +0.0173 at 50 defaults (Holm p 0.0006) and +0.0159 at 100 (Holm p 0.0012).

R3, replicated. -0.0112 at 6400 defaults (Holm p 0.0009) and -0.0115 at 13554 (Holm p 0.0006).

R4, not replicated. Full pool minus untrained encoder passes in every cell (+0.0263, +0.0281 and +0.0258 at 50, 400 and 6400, Holm p below 0.001). Full pool minus shuffled sequence fails in every cell (-0.0054, -0.0048 and +0.0027, Holm p 1.0, 0.86 and 1.0): on Home Credit, event order adds nothing measurable once pretraining is done.

R5, not replicated. Median calibration slope of logreg_ll on full-pool embeddings is 0.66, 0.60 and 0.74 at 50, 100 and 200 defaults, below 0.8: its probabilities are too spread out rather than too flat.

The label-permutation control gives mean AUC between 0.48 and 0.51 (coles_random_pall_perm_random.csv, baselines_perm_random.csv).

Interpretation (post hoc, not tested; from the per-run grid files in results/replications/homecredit/ and, for Alfa, results/). Histories alone carry much less signal on Home Credit than on Alfa: at 100 defaults every method's mean AUC is between 0.566 and 0.595, against 0.669 to 0.702 on Alfa, so every difference is small in absolute terms. Because a budget counts defaults and Home Credit's default rate is about three times Alfa's, 50 defaults means 619 labelled histories on Home Credit against 1,813 on Alfa. With that little data, AUC-tuned logistic regression on embeddings chooses its regularisation erratically at 50 defaults (C from 0.0001 to 251 across draws, AUC standard deviation 0.036 across draws), while the log-loss-tuned head stays between 0.0001 and 0.004 (standard deviation 0.016). That is the likeliest reason R1 fails at 50 while R2 passes: the gain is there, and the AUC-tuned selection loses it. The same mechanism probably explains R5. The regularisation grid has six values a factor of 40 apart, so with few histories the log-loss choice can land on a value that is too weak, which gives overconfident probabilities (slope below 1). For R4, pretraining clearly helps, but order does not. A Home Credit history is monthly instalment, POS and card records from three tables, each carrying its own day count, rather than a stream of individual transactions. The shuffled control keeps those day counts, so order may add little beyond what the day field and the set of records already give. None of these explanations has been tested.

## Predictions for Amex (written before any Amex result was looked at)

Written 2026-12-19 19:49 GMT, after the Home Credit outcome and before the Amex bootstrap finished. No Amex grid or bootstrap result had been read. These are predictions, not criteria: the criteria above decide what counts as replicated. They rest on the Home Credit interpretation and on the Amex profile. Because non-defaults were subsampled, 50 defaults means about 193 labelled customers (against 619 on Home Credit and 1,813 on Alfa). A history is at most 13 monthly statements of 188 already-engineered features, and the hand-built features (908) are close to what works best on this data.

R3 very likely replicated: rich, well-aligned features with tens of thousands of rows are where boosting is strongest.

R1 likely not replicated, at least at 50 defaults: with about 193 histories, AUC-tuned selection of the regularisation should be even more erratic than on Home Credit.

R2 uncertain. LightGBM with 908 features and about 193 rows should be weak, the condition under which embeddings won on Alfa, but the features are already strong risk variables, which leaves the embedding less to add.

R4 likely not replicated, on the order comparison: pretraining should help as on both other datasets, but a history of a few monthly snapshots, each with its own time fields kept by the shuffled control, should gain little from order.

R5 likely not replicated, with slopes below 0.8: fewer histories than on Home Credit, with the same coarse regularisation grid, should give overconfident probabilities.

## Outcome: Amex

Run on Kaggle on 2026-12-19, as specified above, with no reruns. The baseline grid and pretraining at pools 0 and 1,000 ran at commit de251e1; the other pretraining runs and the embedding grids at 0d10276; the bootstrap at 0a008aa. Code under src/ and kaggle/ is identical between 0d10276 and 0a008aa; the change between de251e1 and 0d10276 is the one noted for Home Credit, and every compared pair here has the same draws. All grids are complete (306 runs per feature set). Numbers below are from results/replications/amex/paired_bootstrap.csv and calibration_summary.csv.

R1, not replicated. Logistic regression on full-pool embeddings minus LightGBM on features: -0.1224 AUC at 50 defaults (95 percent interval -0.1331 to -0.1128) and -0.0935 at 100 (-0.0988 to -0.0885), both Holm p below 1e-100. The embeddings lose by a wide margin, not narrowly.

R2, not replicated. logreg_ll on full-pool embeddings minus LightGBM on features: -0.1260 at 50 and -0.0897 at 100, both Holm p below 1e-100.

R3, replicated. -0.0511 at 6400 defaults and -0.0507 at 13554, both Holm p below 1e-100.

R4, not replicated. Full pool minus untrained encoder fails in every cell, with the opposite sign: -0.1290, -0.0620 and -0.0471 at 50, 400 and 6400 defaults (Holm p below 1e-100). Full pool minus shuffled sequence passes in every cell: +0.2124, +0.1716 and +0.1262.

R5, not replicated. Median calibration slope of logreg_ll on full-pool embeddings is 2.16, 2.07 and 1.71 at 50, 100 and 200 defaults, above 1.25: its probabilities are too flat rather than too spread out.

The label-permutation control gives mean AUC between 0.46 and 0.56 by model and budget (coles_random_pall_perm_random.csv, baselines_perm_random.csv; single runs range from 0.36 to 0.66 with three draws each).

Against the predictions recorded above: R1 and R3 came out as predicted. R4 and R5 were predicted not to replicate and did not, but for other reasons than predicted: R4 failed on pretraining, not on order, and R5 failed with slopes above 1.25, not below 0.8. R2, called uncertain, failed.

Interpretation (post hoc, not tested; from results/replications/amex/grid_summary.csv and the pretraining logs in results/replications/amex/pretrain/). On Amex the untrained encoder's embeddings are strong: with logistic regression, mean AUC 0.935 at 50 defaults against 0.929 for LightGBM on features, while every pretrained encoder gives between 0.757 and 0.806. So contrastive pretraining removes risk information that a random recurrent projection keeps. A likely reason is that the pretext task is too easy on Amex: a customer's monthly statements change little from month to month, so two slices of one history can be matched on stable, customer-specific values that need not relate to default. The pretraining loss starts lower on Amex (about 1.3 to 1.5 at step 100) than on Alfa (2.9 to 3.1) or Home Credit (5.0), which fits this. The large order effect probably has a narrower cause than order itself. The encoder keeps its last hidden state, so on ordered histories the embedding is weighted towards the latest statement, and on shuffled histories towards a random month. In a competition whose label is default after the last statement, the latest statement carries most of the signal. The shuffled control therefore tests access to the latest statement more than it tests sequence order. None of these explanations has been tested.

Two of these explanations were later tested in docs/amex-diagnostics.md (protocol committed before running): an audit found no pipeline error, slices of one Amex history match at 0.973 among 128 without any encoder (Alfa 0.226), and pretraining lowers the median R squared of predicting the latest statement's values from 0.817 to 0.259.
