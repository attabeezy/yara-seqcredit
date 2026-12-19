# When does a pretrained sequence encoder beat tuned boosting for default prediction?

We vary the number of labelled defaults (50 to 13,554) and the size of the unlabelled pool, and compare a contrastively pretrained GRU encoder (CoLES-style) with LightGBM tuned on hand-built features. Both get the same tuning at every budget. Alfa card transactions are the main dataset; Home Credit and Amex are replications. Every comparison and replication criterion was fixed in a committed protocol before scoring.

Paper: [PDF](docs/tmlr-submission/paper.pdf) (under review at TMLR; source in [docs/tmlr-submission/](docs/tmlr-submission/)).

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

On Alfa the encoder wins only with very few labels; boosting wins from about 1,600 defaults. The gain holds across three pretraining seeds and an ID-order split, and needs both pretraining and event order (untrained and shuffled-sequence controls lose at every budget). The AUC-tuned head gives nearly flat probabilities at small budgets; a log-loss-tuned head keeps the gain with calibration slope near 1, confirmed on the held-out validation set. Home Credit replicates the gain only with that head. On Amex, monthly snapshots of engineered features, pretraining lowers AUC relative to an untrained encoder. An audit found no pipeline error; the pretraining task there is solved without learning (slices of one history match at 0.97 by their raw means), and pretraining discards most information about the latest statement.

Sources: results/paired_bootstrap.csv and results/replications/*/paired_bootstrap.csv. Full outcomes against each protocol: docs/finetune-protocol.md, docs/replication-protocol.md, docs/confirmatory-logloss.md, docs/amex-diagnostics.md.

## Repository

```
yara-seqcredit/
├── src/                        pipeline, numbered in run order
│   ├── 00–05                   Alfa: profile, features, grid, summary, curves, sequences
│   ├── 06_pretrain.py          contrastive pretraining, embeds every history
│   ├── 07–08                   paired bootstrap, calibration
│   ├── 09–10                   replication profile and build
│   ├── 11_finetune.py          end-to-end fine-tuning
│   ├── 12_diagnostics.py       audit and diagnostics
│   ├── 13_figures.py           paper figures and tables from the result files
│   └── coles.py · splits.py …  shared modules
├── kaggle/                     one kernel per stage + push.py
├── results/                    Alfa grids, bootstrap, calibration
│   └── replications/           Home Credit, Amex
├── docs/
│   ├── *-protocol.md           fixed before scoring, outcomes appended
│   ├── confirmatory-logloss.md · amex-diagnostics.md
│   ├── references.md           reading status of every citation
│   └── tmlr-submission/        paper (paper.pdf, main.tex, figures/, tables/)
├── tests/test_pipeline.py      end-to-end test, synthetic data
└── tools/check_refs.py         DOI check against Crossref
```

## Data

Alfa: mllab/alfa_ct on Hugging Face (cc-by-4.0), the AlfaBattle 2.0 data also used by CoLES (Babaev et al., 2022). Home Credit and Amex are Kaggle competitions that forbid redistribution: no data, features or predictions from them are in this repository.
