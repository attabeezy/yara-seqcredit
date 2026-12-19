# Project brief for Claude Code

This is a research project by Benjamin, for YARA, on data-efficient machine learning for default prediction from transaction histories. Read this file first, then docs/plain-summary.md for the plain-language framing.

## The question

At what number of labelled defaults, and at what size of unlabeled pretraining pool, does a pretrained sequence model actually beat a carefully tuned conventional model, and are its probabilities trustworthy? A null or near-null answer is a legitimate result. Do not shape the study so that only a win counts.

## Decisions already made

Real data only. The earlier synthetic Telecel dataset is out of this paper (see docs/telecel-archive.md). Alfa is the main experiment. Home Credit and Amex (Kaggle competitions, rules accepted) are replications; their profile is below. MBD is optional and only for an unlabeled pool, since it has no default label.

Label budgets count labelled defaults, with non-defaults kept at the natural ratio: 50, 100, 200, 400, 800, 1600, 3200, 6400, 13554. Small budgets get many random draws because the label subsample is the main source of variance. The main split is random and stratified by (flag, product), 60/20/20. A second split by application ID order (train low IDs, test high IDs) checks drift. Say "ID order", not "time", unless that is confirmed.

Comparisons are named before running: pretrained encoder against tuned boosting at each label budget and pool size. Report calibration (Brier, ECE, mean predicted over observed rate) beside AUC and average precision. Include a shuffled-sequence control and a label-permutation control for every neural learning curve.

## Verified facts about the data

Everything here was computed from the downloaded files.

The open set is the Hugging Face dataset mllab/alfa_ct, licence tag cc-by-4.0, not gated, 50 parquet shards, about 8.3 GB. It holds 963,811 labelled histories, 26,577 defaults (2.76 percent) and 270,450,065 transactions. Its application IDs, flags and products match the training labels of the larger repo dllllb/alfa-scoring-trx exactly. Products run 0 to 4, and default rates differ by product (product 2 is 7.06 percent, the others 1.98 to 3.21 percent). History length: median 177, minimum 6, 95th percentile 891, maximum 9,580.

Each history is a list of transactions with 20 values each, in the order given in src/config.py (verified by the checks in src/00_profile_columns.py). Categorical codes are 1-indexed. days_before counts days back from the application date, so small values are recent. amnt is normalised (range 0 to about 0.88). hour_diff is -1 on the first transaction.

Application ID tracks drift. Across ID tenths the default rate rises from 2.4 percent to 3.4 percent, mean history length rises from 243 to 317, and the share of product 2 falls from 12.6 to 5.4 percent. The ID gap count is 39,240 missing IDs inside the range.

With the random split, expect about 15,946 train defaults, 5,315 validation and 5,316 test. The AUC standard error on the test set is about 0.004 (Hanley-McNeil), so differences of about 0.01 are detectable.

Replication data, from results/replications/profile.json (src/09_profile_replications.py on Kaggle, commit 61917ec). Home Credit: 307,511 labelled applications, 24,825 defaults (8.07 percent). The default rate is flat across ID tenths (7.9 to 8.3 percent) and the competition test IDs sit inside the train ID range, so ID order shows no drift and no ID-order split is planned. Histories per application come from five tables: installments_payments (median 23 rows, 95 percent of applications covered), POS_CASH_balance (median 21, 94 percent), bureau (median 4, 86 percent), previous_application (median 3, 95 percent) and credit_card_balance (28 percent covered). Amex: 458,913 customers, 118,828 defaults (25.9 percent; the competition data page states non-defaults were subsampled at 5 percent), 5,531,451 monthly statements with 188 anonymised features, 1 to 13 statements per customer (84 percent have 13), dates 2017-03-01 to 2018-03-31. Every customer's last statement is in March 2018, so no date split is possible. Customers whose first statement is late (short histories) default more often (34 and 40 percent in the last two tenths, against 22 to 24 percent).

The larger repo has 443,594,890 transaction rows, a labelled train part (the same 963,811 applications) and a test part of 502,716 applications with no labels. It states no licence. Do not train anything intended for release on it until that is resolved.

## What exists in this project

src/00_profile_columns.py checks the column order and writes config/columns.json. src/01_build_features.py downloads each shard, builds 119 features per history plus product, writes data/features/, and deletes the raw shard. src/02_run_baselines.py runs tuned LightGBM and logistic regression across budgets and draws, resumable. src/02_run_baselines.py also runs the same grid on encoder embeddings (--features-dir, --tag) and the label-permutation control (--permute-labels), and saves per-row test predictions to results/predictions/ (not in git). src/03_summarize_baselines.py aggregates every grid file into results/grid_summary.csv. src/04_learning_curves.py reads the baseline curves. src/05_build_sequences.py keeps the most recent 512 transactions per history (15 categorical and 3 numeric fields) in data/sequences/. src/coles.py holds the encoder (field embeddings, one GRU layer, last hidden state) and the CoLES-style contrastive loss; src/06_pretrain.py pretrains it on a nested pool drawn from the split's training part only, with a fixed number of steps for every pool size, and writes embeddings for every history to data/embeddings/<tag>/ (--pool 0 is the untrained encoder, --shuffle the shuffled-sequence control). src/02_run_baselines.py --eval val scores the validation rows instead, writing under results/validation/ (used only for the confirmatory test). src/08_calibration.py computes calibration from the saved predictions. src/09_profile_replications.py profiles the replication data (kernel kaggle/profile). src/10_build_replication.py builds Home Credit or Amex features and sequences in the Alfa layout, following docs/replication-protocol.md. Setting SEQCREDIT_DATASET=homecredit or amex points every script at data/<dataset>/ and results/replications/<dataset>/; unset means Alfa. The kaggle/replication kernel runs the build, and the pretrain, grid and bootstrap kernels take a DATASET variable (set with push.py --set). src/07_paired_bootstrap.py compares grid runs on their saved test predictions (comparisons fixed in its docstring; hierarchical bootstrap over test rows and label draws, Holm within each family) and writes results/paired_bootstrap.csv. tests/test_pipeline.py runs all of this end to end on synthetic shards (about 4 minutes, no network). data/alfa_open_summary.csv.gz holds app_id, product, flag and history length for every history.

kaggle/features, kaggle/sequences, kaggle/pretrain (GPU), kaggle/grid and kaggle/bootstrap are Kaggle script kernels, pushed with `python kaggle/push.py <name>`, which can also push a named variant with its own arguments (see its docstring). They clone this repo, so push code to GitHub first. Each kernel's output is the next one's input: features and sequences build all 50 shards (the features build took about 13 minutes); pretrain writes embeddings; grid runs 02_run_baselines.py jobs two at a time (the baseline grid took about 2.4 hours per split); bootstrap reads the five grid kernels' predictions. No data is downloaded to this machine.

The full baseline grid ran on Kaggle at commit 48170e2 (seed 42, 204 rows per split). Its results are results/baselines_random.csv, results/baselines_time.csv and results/grid_summary.csv. The seed column in the two per-run files was added afterwards from that run's default; the script now writes it.

## Next steps, in order

1. Done: full feature build and baseline grid for both splits, on Kaggle (see above).
2. Done: src/04_learning_curves.py writes results/learning_curves.png, results/baselines_paired.csv and results/ceiling_fit.csv. LightGBM is not at a ceiling (still gaining about 0.004 AUC per doubling at the top budget); logistic regression is nearly flat. Those runs saved no test predictions. 02_run_baselines.py now writes them to results/predictions/ (kept out of git), so the grid must be rerun on Kaggle before baselines can be compared with a neural model by paired bootstrap. Do that alongside step 3.
3. Done (grids at commit c006f7d, seed 42; seed and log-loss grids at ef23b89 and c9235b4): pretrained sequence encoder, CoLES-style contrastive, on pools of 0 (untrained), 1,000, 10,000, 100,000 and all training histories (578,286; validation and test histories never enter a pool), plus the shuffled-sequence control and the ID-order split at the full pool. Frozen embeddings went through the same grid as the baselines, so tuning is identical. Per-run grids are results/coles_<split>_<pool>_<split>.csv, the label-permutation controls results/*_perm_random.csv (budgets 400 and 6400, 3 draws), pretraining logs results/pretrain/, all summarised in results/grid_summary.csv. The baseline grid was rerun with prediction saving and matched the earlier AUCs exactly. The final paired bootstrap and calibration ran on Kaggle at commit c9235b4 (results/paired_bootstrap.csv, results/calibration_*.csv, results/reliability.csv, results/calibration.png). Full-pool pretraining was repeated with seeds 43 and 44 (coles_random_pall_s43/_s44, same split and label draws). Against tuned LightGBM on features, logistic regression on full-pool embeddings is better at 50 and 100 defaults for all three seeds and on the ID-order split (Holm p below 0.05), and worse from 1,600 (random) or 3,200 (ID order) defaults up; LightGBM on embeddings is never better. Untrained, 1,000-pool and shuffled-sequence embeddings are worse at every budget; pretraining and sequence order both add AUC at every budget. Calibration: AUC-tuned logistic regression on embeddings gives nearly flat probabilities at small budgets (median calibration slope about 18 at 50 defaults). A log-loss-tuned variant (model logreg_ll), added after seeing that and labelled as not pre-specified, keeps a significant AUC gain at 50 and 100 defaults (all seeds, both splits) with slope near 1, ECE about 0.002 and a lower Brier score than tuned LightGBM on features. Grids run before commit c9235b4 saved float32 predictions, so a few bootstrap differences at budget 50 are off by up to 0.003 (see the 07 docstring). Full fine-tuning: protocol fixed before scoring in docs/finetune-protocol.md (Alfa, random split; fine-tuned from the full-pool, untrained and shuffled encoders, plus a label-permutation control). src/11_finetune.py runs it in the grid layout (model "ft"), kernel kaggle/finetune; 07 adds the ft_* families. Done (outcome and commits in docs/finetune-protocol.md): fine-tuning beats tuned LightGBM at 50 and 100 defaults, loses from 800 to 6400, is level at 13554, and matches the frozen encoder with a logistic head up to 3200 defaults.
4. Calibration analysis: done (src/08_calibration.py, see step 3). logreg_ll stays a secondary, labelled finding: it was found on the test set, then confirmed on the unused validation set under a protocol committed beforehand (docs/confirmatory-logloss.md, results in results/validation/; all criteria passed). The AUC-tuned comparison remains the pre-specified main analysis. The validation set has now been used for this test and must not be used to choose anything else. Still to do: write it up.
5. Replications on Home Credit and Amex: protocol fixed in docs/replication-protocol.md (committed before any scoring), pipeline built and tested. Done; outcomes and predictions in docs/replication-protocol.md. Home Credit replicates R2 and R3; Amex replicates only R3.

## Tools and skills in this project

The project skill at .claude/skills/seqcredit-rigor/SKILL.md holds the comparison, split, numbers, citation and release rules for this study. Claude Code loads it when the work touches baselines, splits, calibration or reported numbers. tools/check_refs.py checks every DOI in a markdown or text file against Crossref and flags a wrong author or year, a missing record, or a retraction or correction notice. Run it over any reference list before it goes into a draft.

The Claude Science plugin skills are not bundled here. Its licence allows use with Claude Code for the user's own internal work but not redistribution, and most of its skills depend on compute tools that exist in the chat product. Use Claude Code's own search and fetch tools for literature, then tools/check_refs.py for checking.

## Hand-off between Claude Code and the chat

Claude Code runs the scripts and the GPU work. The chat is better for reading results and writing. To bring work back to the chat, attach these files: results/baselines_random.csv, results/baselines_time.csv, results/grid_summary.csv, any pretraining log, and the output of tools/check_refs.py. Every result file must carry the split name, budget, draw, method, trials and seed, so a number can be traced without the code open. When a pretraining run finishes on Kaggle, copy its metrics file into results/ under a name that includes the pool size and the date, and do not overwrite earlier runs.

## Rules for this project

Never use the test set to choose anything. Tuning uses inner cross-validation on the labelled subset only. The conventional baseline gets the same tuning protocol at every budget. If the number of trials is reduced at large budgets for time, record it in the results file (the trials column does this).

Quote only numbers that a script produced, and name the file. Mark any citation you did not read in full. Verify a DOI before citing it.

## Writing style

Benjamin prefers clean prose over bullet lists, minimal formatting, concise and specific language, no emojis and no em dashes. Push back on generic phrasing. Keep replies short and let him confirm sections before moving on.

## Gotchas

LightGBM needs feature_pre_filter off when min_child_samples varies between trials (already handled). The raw shards are deleted after feature building, so rebuilding features means downloading again. Downloads need network access to huggingface.co.

## Open items

The Home Credit and Amex rules allow academic and non-commercial use but no redistribution (see docs/release-considerations.md); YARA confirmed on 2026-12-19 that this work counts as non-commercial. The licence of the larger Alfa repo is unstated. Whether ID order reflects calendar time is unconfirmed. Whether the licence tag set by the uploader matches the original rights holder's terms is not confirmed. Release plans are in docs/release-considerations.md.
