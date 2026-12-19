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

    src/          numbered pipeline, 00 (column profile) to 12 (diagnostics)
    kaggle/       one Kaggle kernel per stage; push with python kaggle/push.py <kernel>
    results/      per-run grids, bootstrap and calibration; replications in results/replications/
    docs/         protocols and outcomes, references, paper draft (docs/tmlr-submission/)
    tests/        end-to-end pipeline test on synthetic data

Heavy work runs on Kaggle; kernels clone this repository, so push code first. `python tests/test_pipeline.py` runs everything locally on synthetic data (no network, about 30 minutes). Set SEQCREDIT_DATASET=homecredit or amex for a replication.

## Data

Alfa: mllab/alfa_ct on Hugging Face (cc-by-4.0), the AlfaBattle 2.0 data also used by CoLES (Babaev et al., 2022). Home Credit and Amex are Kaggle competitions that forbid redistribution: no data, features or predictions from them are in this repository.
