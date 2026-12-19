# Reference list for the paper

Working list for docs/tmlr-submission/references.bib. An entry moves into the .bib file only after its DOI passes tools/check_refs.py (or, with no DOI, after its record has been checked by hand at the source named). "Read" says whether the work has been read in full; until it has, the paper marks it as not read in full or does not lean on it beyond what its abstract states.

## Method we build on

- [Babaev 2022](https://doi.org/10.1145/3514221.3526129): CoLES, contrastive learning for event sequences. The pretraining objective and slice sampling we follow. Read: no.
- [Babaev 2019](https://doi.org/10.1145/3292500.3330693): E.T.-RNN, deep learning on bank transaction histories for credit loan applications. Closest prior use of transaction sequences for credit scoring. Read: no.
- [Khosla 2020](https://doi.org/10.48550/arXiv.2004.11362): supervised contrastive loss; our multi-positive InfoNCE form. Read: no.
- [Oord 2018](https://doi.org/10.48550/arXiv.1807.03748): InfoNCE (contrastive predictive coding). Read: no.
- [Cho 2014](https://doi.org/10.3115/v1/D14-1179): the GRU. Read: no.
- [Loshchilov 2017](https://doi.org/10.48550/arXiv.1711.05101): AdamW. Cited as the arXiv preprint until its published version is checked. Read: no.
- [Padhi 2021](https://doi.org/10.1109/ICASSP39728.2021.9414142): tabular transformers for multivariate time series (TabFormer), a self-supervised model of transaction data. Read: no.

## Conventional baselines and the boosting comparison

- [Ke 2017](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html): LightGBM (NeurIPS, no DOI). Read: no.
- [Pedregosa 2011](https://jmlr.org/papers/v12/pedregosa11a.html): scikit-learn (JMLR, no DOI). Read: no.
- [Grinsztajn 2022](https://doi.org/10.48550/arXiv.2207.08815): why tree-based models still beat deep learning on tabular data. Read: no.
- [Shwartz-Ziv 2022](https://doi.org/10.1016/j.inffus.2021.11.011): tabular data, deep learning is not all you need. Read: no.
- [Lessmann 2015](https://doi.org/10.1016/j.ejor.2015.05.030): benchmark of classifiers for credit scoring. Read: no.

## Evaluation, variance and inference

- [Oliver 2018](https://doi.org/10.48550/arXiv.1804.09170): realistic evaluation of semi-supervised learning; tuning and baselines matter at small label counts. Read: no.
- [Bouthillier 2021](https://doi.org/10.48550/arXiv.2103.03098): sources of variance in machine learning benchmarks; why we draw labels many times. Read: no.
- [Hanley 1982](https://doi.org/10.1148/radiology.143.1.7063747): standard error of the AUC. Read: no.
- [Efron 1979](https://doi.org/10.1214/aos/1176344552): the bootstrap. Read: no.
- [Hanley 2006](https://doi.org/10.1016/j.cmpb.2006.04.006): bootstrap samples from Poisson frequencies. Read: no.
- [Holm 1979](https://www.jstor.org/stable/4615733): sequentially rejective multiple testing (JSTOR, no DOI). Read: no.
- [Viering 2022](https://doi.org/10.1109/TPAMI.2022.3220744): the shape of learning curves, a review. Read: no.

## Calibration

- [Brier 1950](https://doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2): the Brier score. Read: no.
- [Cox 1958](https://doi.org/10.1093/biomet/45.3-4.562): calibration slope and intercept via logistic recalibration. Read: no.
- [Naeini 2015](https://doi.org/10.1609/aaai.v29i1.9602): expected calibration error. Read: no.
- [Guo 2017](https://doi.org/10.48550/arXiv.1706.04599): calibration of modern neural networks (ICML). Read: no.
- [Calster 2019](https://doi.org/10.1186/s12916-019-1466-7): calibration as the Achilles heel of predictive analytics. Read: no.

## Pre-registration

- [Nosek 2018](https://doi.org/10.1073/pnas.1708274114): the preregistration revolution. Read: no.

## Data sources (no DOI; checked by hand)

- Alfa: Hugging Face dataset mllab/alfa_ct, "Alfa Card Transactions", licence tag cc-by-4.0, created by the organisation mllab on 2023-11-07 (Hugging Face API, checked 2026-12-19). Its card names no originating publication. The larger repository dllllb/alfa-scoring-trx is titled "Alfa Battle 2.0 contest scoring task" on its card, which links https://boosters.pro/championship/alfabattle2 and https://ods.ai/competitions/dl-fintech-card-transactions (neither opened yet).
- Home Credit Default Risk, Kaggle, 2018. Citation copied from the competition page on 2026-12-19: Ana Lina Morelia, inversion, KirillOdintsov, and Martin Kotek. Home Credit Default Risk. https://www.kaggle.com/competitions/home-credit-default-risk, 2018. Kaggle.
- American Express - Default Prediction, Kaggle, 2022. Citation copied from the competition page on 2026-12-19: Addison Howard, AritraAmex, Di Xu, Hossein Vashani, inversion, Negin, and Sohier Dane. American Express - Default Prediction. https://www.kaggle.com/competitions/amex-default-prediction, 2022. Kaggle.

## Check record

tools/check_refs.py on this file, 2026-12-19: 20 of 22 DOIs ok. The two flags were checked directly at Crossref and are correct: the Brier DOI contains parentheses, which the script's pattern cuts short, and Crossref lists the STRATOS topic group before Van Calster as first author. LightGBM (NeurIPS proceedings), scikit-learn (JMLR) and Holm (JSTOR 4615733) were checked against their publisher records. BibTeX for DOI entries was generated from the DOI registries, not typed by hand.

Still open: read the works the paper leans on (at least CoLES, E.T.-RNN, Grinsztajn, Oliver, Guo, Van Calster) before citing more than their abstracts; replace arXiv preprints with published versions where checked; identify the paper behind the Alfa data, if there is one.
