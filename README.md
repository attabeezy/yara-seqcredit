# YARA label-efficiency project

A study of data-efficient learning for default prediction from transaction histories. At what number of labelled defaults, and at what size of unlabelled pool, does a pretrained sequence encoder beat a carefully tuned conventional model, and are its probabilities trustworthy? The main experiment is on Alfa card transactions, with replications on Home Credit and Amex. Plain-language version in docs/plain-summary.md. If you use Claude Code, it reads CLAUDE.md automatically.

## Design in brief

Label budgets count defaults (50 to 13,554), with non-defaults at the natural ratio and many random draws of the labelled set at small budgets. Unlabelled pools are nested subsets of the training histories, from none to all. A CoLES-style GRU encoder is pretrained contrastively on each pool; its embeddings go through the same tuning grid as tuned LightGBM and logistic regression on hand-built features. Every neural curve has an untrained-encoder, a shuffled-sequence and a label-permutation control. Comparisons use a paired bootstrap over test rows and label draws with Holm correction, and calibration is reported beside AUC. Comparisons and replication criteria were fixed in committed protocols before scoring.

## Status

Done: the Alfa grids for both splits, three pretraining seeds, calibration, a confirmatory test of the log-loss-tuned head on the validation set, end-to-end fine-tuning, and both replications. Outcomes are recorded against their protocols:

    docs/confirmatory-logloss.md    log-loss-tuned head, confirmed on the validation set
    docs/finetune-protocol.md       fine-tuning, protocol and outcome
    docs/replication-protocol.md    Home Credit and Amex, protocol, predictions and outcomes
    docs/amex-diagnostics.md        audit and exploratory checks of the Amex result (running)

In short: on Alfa, embeddings with a logistic head beat tuned LightGBM at 50 and 100 defaults and lose from 1,600 up; fine-tuning gives the same picture. Home Credit replicates the gain only with the log-loss-tuned head; Amex does not replicate it, and there pretraining lowers AUC relative to an untrained encoder. The paper draft is in docs/tmlr-submission/.

## Running

Heavy work runs as Kaggle kernels (kaggle/), which clone this repository; push code to GitHub before pushing a kernel with `python kaggle/push.py <kernel>`. No data is downloaded to the local machine. Locally:

    pip install -r requirements.txt
    python tests/test_pipeline.py     # end to end on synthetic data, no network, about 30 minutes

Every script is resumable. Set SEQCREDIT_DATASET=homecredit or amex to point the scripts at a replication; unset means Alfa.

## Layout

    CLAUDE.md                 project brief, verified data facts, next steps
    src/00 to 12              numbered scripts, from column profiling to diagnostics
    kaggle/                   one folder per Kaggle kernel, plus push.py
    results/                  per-run grids, bootstrap, calibration (Alfa); results/replications/ for the others
    docs/                     protocols, outcomes, references (references.md), release notes, paper draft
    tests/test_pipeline.py    end-to-end test on synthetic data
    tools/check_refs.py       checks DOIs against Crossref
    .claude/skills/           the study's rigour rules for Claude Code

Per-row predictions and all data stay out of git.

## Data

Alfa: mllab/alfa_ct on Hugging Face, licence tag cc-by-4.0, the AlfaBattle 2.0 credit scoring data also used by CoLES (Babaev et al., 2022). Home Credit Default Risk and American Express Default Prediction are Kaggle competitions whose rules allow academic, non-commercial use but no redistribution, so no data, derived features or predictions from them are in this repository. See CLAUDE.md and docs/release-considerations.md for open licence questions.
