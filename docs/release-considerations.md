# Releasing something from this work

Short answer: yes, something can be released, but what is best to release depends on the results, and there are licence and privacy checks to do first.

## What could be released

The evaluation harness and baseline results are the lowest-risk release and may be the most useful: the label-budget protocol, the strong baselines, the calibration checks and the splits, so that other people can test their own methods against a serious baseline. A pretrained sequence encoder is worth releasing only if pretraining actually helps at some label budget. A small distilled model that runs on a phone fits the efficient-ML theme and could come later. Decide after the baseline curves and the first pretraining results.

## Checks before releasing weights

Licence. The open Alfa set carries a cc-by-4.0 tag on Hugging Face, which allows derived models with attribution. The tag was set by the uploader, so confirm it matches the terms of the original rights holder and the competition before release. The larger repo has no licence, so do not train a released model on its unlabeled test histories until that is settled.

Replication data. Home Credit and Amex are Kaggle competition data, used only to replicate the Alfa findings. Section 7A of the Home Credit rules, as accepted on Kaggle, allows use "for the purposes of the Competition, ... academic research and education, and other non-commercial purposes", while 7B forbids redistributing the data and, read literally, using it for anything but the competition; 7A is the clause that permits this study. So: no Home Credit or Amex data, derived features, embeddings or per-row predictions go into the repository or any release, and no model trained on them is released. Only aggregate results go into the paper. YARA confirmed on 2026-12-19 that this work counts as non-commercial use, so the replications can be published as aggregate results under these terms. The Amex rules carry the same terms: "Non-Commercial & Academic Research Use", for the competition, academic research and education, and other non-commercial purposes, subject to the standard Section 7 (Competition Data), so the same limits apply.

Privacy. An encoder trained on bank customers' histories can memorise rare patterns. The data is anonymised, but run a memorisation or membership-inference check before publishing weights and say what was checked.

Intended use. Trained on one bank's card transactions, the model is a research artefact. State clearly that it is not validated for lending decisions, and that behaviour on mobile-money data in Ghana is unknown. The data has no protected attributes, so fairness cannot be assessed, and the model card should say so.

## Naming

Naming it after YARA is Benjamin's call together with YARA. Ask YARA for approval to use the name and for the credit line they want, and make sure the name does not imply their endorsement of the model's use. A simple pattern is name, what it is, size, for example a placeholder like YARA-Seq-small. These are placeholders only. Choose the real name with YARA.

## Where and how

Hugging Face is the natural home, with a model card covering training data and its licence, intended and out-of-scope use, evaluation including calibration, limits, and the exact code to reproduce it. Use a licence consistent with the data's attribution requirement, for example cc-by-4.0 for the weights.
