# Amex diagnostics: audit and two exploratory checks

Written 2026-12-19, after the Amex outcome (docs/replication-protocol.md) and before any of the checks below was run. Nothing here changes a replication verdict, and nothing here is used to choose a model, a setting or a run. The audit asks whether the Amex result could come from a pipeline error. The two diagnostics test the post hoc explanations given with the Amex outcome; they are exploratory, and a result against an explanation is reported as plainly as one for it. All three run in src/12_diagnostics.py, one Kaggle kernel per dataset (kaggle/diagnostics), each reading that dataset's sequence build and pretraining outputs. Labels, validation rows and test rows are not used: every check samples histories from the training part of the random split (seed 42), which is also where the pretraining pools came from.

## Code audit (done before this file, by reading the code)

src/10_build_replication.py sorts each Amex customer's statements by (customer, statement date), oldest first, keeps them all (at most 13), and feeds days before the last statement, days since the previous one and every numeric feature (signed log, standardised on training histories, clipped at 8, missing set to 0 with a flag) plus the 11 categorical features to the encoder. src/coles.py keeps the last hidden state, which is therefore the state after the latest statement. The Amex pretraining runs used slices of 3 to 13 statements, 4 per history, as the protocol fixed (results/replications/amex/pretrain/*_run.json). No error found.

## Audit on the data (replications only)

A1. Sequences and features hold the same customers in the same order, with the same flags.
A2. Within each history the time field is in order: Amex days before the last statement never increases and is the same (zero before scaling) on every last statement; Home Credit days before the application never decreases.
A3. Amex only: for every numeric feature, the scaled value on each history's last sequence row has Spearman correlation at least 0.999 with the raw last value in the features file, over customers where it is not missing. This checks both row alignment and that the last row is the latest statement.
A4. For every pretraining run: embeddings have the sequences' customers and flags in the same order; the pool lies inside the training part; the encoder's input width equals the categorical embedding widths plus the number of numeric fields.

Any failure is a pipeline error. It would be reported, fixed, and the affected dataset rerun in full under the unchanged replication protocol.

## D1. How easy is the pretraining task?

For each dataset (Alfa, Home Credit, Amex), draw 4,096 training-part histories with at least two events (generator seeded 42). Cut two random slices from each with that dataset's pretraining slice lengths (Alfa 16 to 128, Home Credit 8 to 64, Amex 3 to 13), as in pretraining. Represent each slice three ways: the untrained encoder (pool 0), the full-pool encoder, and, with no encoder, the mean of the slice's scaled numeric fields. Report top-1 matching accuracy (the other slice of the same history is the nearest by cosine similarity) among groups of 128 histories, as in a pretraining batch, and among all 4,096.

Reading. The explanation says that on Amex slices can be matched on stable customer-specific values. It is supported if, on Amex, the no-encoder mean already matches at least 0.9 of slices among 128 and clearly more than on Alfa. It is not supported if the Amex no-encoder accuracy is at or below Alfa's.

## D2. What does pretraining remove? (Home Credit and Amex)

Targets are the features file's last-value columns (Amex: each numeric feature's value on the latest statement; Home Credit: each table's most recent value of each field), each standardised. Draw two disjoint sets of 20,000 training-part customers (seeded 42). On the first, fit ridge regression (alpha 1, on standardised embeddings, fixed now and not tuned) from embeddings to each target, skipping rows where that target is missing; on the second, report R squared. Embeddings: untrained encoder, full-pool encoder, shuffled-sequence encoder. Report the median R squared across targets and the share of targets with R squared above 0.5.

Reading. The explanation says contrastive pretraining discards information about the latest statement that the untrained encoder keeps. It is supported on Amex if the full-pool encoder's median R squared is at least 0.1 below the untrained encoder's. It is not supported if it is equal or higher. The shuffled-sequence encoder shows whether its embedding is tied to the latest statement less than the ordered one's, which bears on the reading of the order comparison.

## Outcome

Run on Kaggle at commit a886284 (kernels diagnostics-alfa, diagnostics-homecredit, diagnostics-amex), as specified above. Outputs: results/diagnostics/match.csv (Alfa) and results/replications/<dataset>/diagnostics/{audit.json, match.csv, probe.csv}. One implementation detail not stated above: for the no-encoder representation, each field's slice mean was standardised across all slices before cosine similarity, so that no field dominates by scale.

Audit: every check passed on both replications. Rows, customers and flags align between sequences, features and every embedding file; time is in order within every history (no violations); on Amex every last statement sits at zero days before the last, and the last sequence row matches the features file's last value for all 176 numeric features checked (lowest Spearman correlation 0.9997); every pool lies inside the training part, and every encoder's input width matches its data. No pipeline error was found, so the Amex outcome stands as run.

D1, top-1 matching among 128 histories (among 4,096 in brackets):

| Dataset | Mean of fields | Untrained encoder | Full-pool encoder |
|---|---|---|---|
| Alfa | 0.226 (0.076) | 0.496 (0.288) | 0.995 (0.960) |
| Home Credit | 0.557 (0.308) | 0.214 (0.139) | 0.900 (0.761) |
| Amex | 0.973 (0.932) | 0.978 (0.931) | 1.000 (1.000) |

The explanation is supported. On Amex the mean of a slice's fields, with no encoder, already matches 0.973 of slices among 128, against 0.226 on Alfa. The pretraining task on Amex is solved before any training, by values that are stable within a customer. Between 3 and 6 percent of slice pairs are identical on every dataset, so this is not what separates them.

D2, ridge regression from embeddings to last-value targets, R squared on held-out customers (median across targets; share of targets above 0.5):

| Dataset | Targets | Untrained | Full pool | Shuffled |
|---|---|---|---|---|
| Home Credit | 33 | 0.613; 0.64 | 0.415; 0.42 | 0.348; 0.45 |
| Amex | 175 | 0.817; 0.79 | 0.259; 0.30 | 0.216; 0.17 |

The explanation is supported on Amex: the full-pool encoder's median R squared is 0.558 below the untrained encoder's, far beyond the 0.1 set above. Pretraining discards most of what the untrained encoder keeps about the latest statement. The shuffled-sequence encoder keeps slightly less again (0.216), so the latest-statement reading of the order comparison gets only weak support from this check. Home Credit shows the same direction with a smaller gap (0.613 to 0.415), although there the pretrained encoder still gave higher AUC than the untrained one; information about the last record is evidently not all that matters there. (Mean R squared is negative for some Home Credit runs because a few heavy-tailed targets are badly predicted; the median was fixed in advance for that reason.)

Reading. The Amex failure is not a pipeline error. It fits a pretext task that the data make trivial: matching slices of a customer's statements needs no learning, and the training that does happen pushes the encoder towards whatever identifies the customer, at the cost of the latest statement's risk information. These checks are exploratory and one seed; they explain the replication failure, they do not change it.
