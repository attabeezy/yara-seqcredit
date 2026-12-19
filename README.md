# When does a pretrained sequence encoder beat tuned boosting for default prediction?

We vary the number of labelled defaults (50 to 13,554) and the size of the unlabelled pool, and compare a contrastively pretrained GRU encoder (CoLES-style) with LightGBM tuned on hand-built features. Both get the same tuning at every budget. Alfa card transactions are the main dataset; Home Credit and Amex are replications. Every comparison and replication criterion was fixed in a committed protocol before scoring.

## Results

AUC of the encoder minus tuned LightGBM on features, random split, paired bootstrap with Holm correction. ns: not significant at 0.05.

| Dataset | Model on encoder | 50 defaults | 100 | 13,554 |
|---|---|---|---|---|
| Alfa | frozen, logistic head | +0.046 | +0.028 | −0.021 |
| Alfa | frozen, log-loss-tuned head | +0.039 | +0.021 | −0.021 |
| Alfa | fine-tuned end to end | +0.037 | +0.021 | +0.001 ns |
| Home Credit | frozen, logistic head | +0.001 ns | +0.019 | −0.012 |
| Home Credit | frozen, log-loss-tuned head | +0.017 | +0.016 | −0.012 |
| Amex | frozen, logistic head | −0.122 | −0.094 | −0.051 |
| Amex | frozen, log-loss-tuned head | −0.126 | −0.090 | −0.051 |

On Alfa the encoder wins only with very few labels; boosting wins from about 1,600 defaults. The gain holds across three pretraining seeds and an ID-order split, and needs both pretraining and event order (untrained and shuffled-sequence controls lose at every budget). The AUC-tuned head gives nearly flat probabilities at small budgets; a log-loss-tuned head keeps the gain with calibration slope near 1, confirmed on the held-out validation set. Home Credit replicates the gain only with that head. On Amex, monthly snapshots of engineered features, pretraining lowers AUC relative to an untrained encoder; an audit and diagnostics of that result are under way.

Sources: results/paired_bootstrap.csv and results/replications/*/paired_bootstrap.csv. Full outcomes against each protocol: docs/finetune-protocol.md, docs/replication-protocol.md, docs/confirmatory-logloss.md, docs/amex-diagnostics.md.

## Repository

```
src/
  00_profile_columns.py      check the Alfa column order
  01_build_features.py       hand-built features per history
  02_run_baselines.py        tuned LightGBM and logistic regression grid, on features or embeddings
  03_summarize_baselines.py  aggregate every grid into grid_summary.csv
  04_learning_curves.py      baseline learning curves
  05_build_sequences.py      Alfa event sequences for the encoder
  06_pretrain.py             contrastive pretraining on a nested pool, then embed every history
  07_paired_bootstrap.py     paired comparisons, Holm within each family
  08_calibration.py          calibration slope, ECE, Brier, reliability
  09_profile_replications.py profile Home Credit and Amex
  10_build_replication.py    replication features and sequences in the Alfa layout
  11_finetune.py             end-to-end fine-tuning
  12_diagnostics.py          audit and diagnostics of the replications
  coles.py, splits.py, ...   shared modules
kaggle/                      one kernel per stage; push with python kaggle/push.py <kernel>
results/                     Alfa grids, bootstrap, calibration
  replications/              the same for Home Credit and Amex
docs/
  *-protocol.md, confirmatory-logloss.md, amex-diagnostics.md
                             protocols fixed before scoring, outcomes appended
  references.md              reference list with reading status
  tmlr-submission/           paper draft
tests/test_pipeline.py       end-to-end run on synthetic data
tools/check_refs.py          DOI check against Crossref
```

Heavy work runs on Kaggle; kernels clone this repository, so push code first. `python tests/test_pipeline.py` runs everything locally on synthetic data (no network, about 30 minutes). Set SEQCREDIT_DATASET=homecredit or amex for a replication.

## Data

Alfa: mllab/alfa_ct on Hugging Face (cc-by-4.0), the AlfaBattle 2.0 data also used by CoLES (Babaev et al., 2022). Home Credit and Amex are Kaggle competitions that forbid redistribution: no data, features or predictions from them are in this repository.
