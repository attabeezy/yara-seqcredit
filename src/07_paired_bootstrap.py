"""Paired bootstrap of AUC and Brier differences between grid runs.

Reads the per-row test predictions written by src/02_run_baselines.py and
compares two runs (features tag and model) on the same split, budget and test
rows. The comparisons are fixed here, before looking at any difference:

  primary     each encoder run, either head, minus tuned LightGBM on the
              hand-built features (the comparison named in CLAUDE.md)
  same_head   each encoder run minus the same model on the hand-built features
  order       full pool minus the shuffled-sequence control, same head
  pretrain    full pool minus the untrained encoder (pool 0), same head
  logloss     added after the calibration analysis (not pre-specified): each
              encoder run with log-loss-tuned logistic regression (logreg_ll)
              minus tuned LightGBM on features, and minus logreg_ll on features
  ft_*        fine-tuned encoder runs (src/11_finetune.py, model "ft"), fixed
              in docs/finetune-protocol.md before scoring: ft_primary (full
              pool minus tuned LightGBM on features), ft_frozen (minus AUC-
              and log-loss-tuned logistic regression on frozen full-pool
              embeddings), ft_pretrain (minus the untrained start), ft_order
              (minus the shuffled-sequence start)

Label-permutation runs are not compared. Each bootstrap replicate reweights
the test rows with Poisson(1) counts (the same weights for both sides) and
resamples the label draws with replacement, then averages the per-draw
differences. The interval therefore covers test-set sampling and label-draw
variation; it is conditional on the single pretraining and tuning seed. p is
two-sided, from the observed difference over its bootstrap standard error (a
percentile p-value cannot go below 1/n_boot, too coarse for Holm over a
hundred comparisons); p_holm is Holm-adjusted within each family and split.

The step 3 grids saved predictions as float32. For heavily regularised
logistic regression on embeddings at budget 50 that merges near-equal scores
into ties, so delta_auc there can differ from the grid CSVs by up to 0.003;
everywhere else they agree to 1e-6. Grid runs now save float64.

Writes results/paired_bootstrap.csv.

    python src/07_paired_bootstrap.py
    python src/07_paired_bootstrap.py --predictions /path/to/predictions --n-boot 200
"""
import argparse
import re
import sys
import multiprocessing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.stats import norm

from config import PREDICTIONS, RESULTS, SEED
from metrics import weighted_auc_brier

BASE = "baselines"
_W = _Y = None                      # shared with forked worker processes


def comparisons(tags, split):
    """(family, a, b) pairs; a and b are (features tag, model)."""
    enc = sorted(t for t in tags if t.startswith("coles_") and not t.endswith("_perm"))
    full, shuf, zero = f"coles_{split}_pall", f"coles_{split}_pall_shuf", f"coles_{split}_p0"
    out = []
    for t in enc:
        for m in ("lgbm", "logreg"):
            out.append(("primary", (t, m), (BASE, "lgbm")))
            out.append(("same_head", (t, m), (BASE, m)))
        out.append(("logloss", (t, "logreg_ll"), (BASE, "lgbm")))
        out.append(("logloss", (t, "logreg_ll"), (BASE, "logreg_ll")))
    for m in ("lgbm", "logreg"):
        out.append(("order", (full, m), (shuf, m)))
        out.append(("pretrain", (full, m), (zero, m)))
    ft, ft0, ftshuf = f"ft_{split}_pall", f"ft_{split}_p0", f"ft_{split}_pall_shuf"
    out += [("ft_primary", (ft, "ft"), (BASE, "lgbm")),
            ("ft_frozen", (ft, "ft"), (full, "logreg")),
            ("ft_frozen", (ft, "ft"), (full, "logreg_ll")),
            ("ft_pretrain", (ft, "ft"), (ft0, "ft")),
            ("ft_order", (ft, "ft"), (ftshuf, "ft"))]
    return [c for c in out if c[1][0] in tags and c[2][0] in tags]


def score(path):
    return weighted_auc_brier(_Y, pd.read_parquet(path).p.to_numpy(), _W)


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out


def main():
    global _W, _Y
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, default=PREDICTIONS)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    pat = re.compile(r"^(.+)_(random|time)_(lgbm|logreg|logreg_ll|ft)_b(\d+)_d(\d+)\.parquet$")
    files = pd.DataFrame([dict(zip(["tag", "split", "model", "budget", "draw"], m.groups()), path=f)
                          for f in sorted(args.predictions.glob("*.parquet"))
                          if (m := pat.match(f.name))])
    files[["budget", "draw"]] = files[["budget", "draw"]].astype(int)
    rows = []
    for si, split in enumerate(sorted(files.split.unique())):
        fs = files[files.split == split]
        tags = set(fs.tag)
        comps = comparisons(tags, split)
        if not comps:
            continue
        test = {t: pd.read_parquet(args.predictions / f"{t}_{split}_test_rows.parquet") for t in tags}
        ref = test[BASE] if BASE in test else next(iter(test.values()))
        for t, d in test.items():
            assert (d.app_id.to_numpy() == ref.app_id.to_numpy()).all() and \
                (d.flag.to_numpy() == ref.flag.to_numpy()).all(), f"test rows differ: {t} {split}"
        _Y = ref.flag.to_numpy().astype(bool)
        rng = np.random.default_rng([args.seed, si])
        _W = rng.poisson(1.0, (len(_Y), args.n_boot + 1)).astype(np.float32)
        _W[:, 0] = 1                                # column 0: the observed sample
        used = {x for c in comps for x in (c[1], c[2])}
        todo = fs[[(t, m) in used for t, m in zip(fs.tag, fs.model)]]
        print(f"{split}: {len(comps)} comparisons, {len(todo)} prediction files, "
              f"{args.n_boot} replicates, {len(_Y)} test rows", flush=True)
        with multiprocessing.get_context("fork").Pool(args.workers) as pool:
            res = dict(zip(zip(todo.tag, todo.model, todo.budget, todo.draw),
                           pool.map(score, todo.path, chunksize=4)))
        for family, a, b in comps:
            for budget in sorted(set(todo.budget)):
                # draws both sides have (the fine-tuning controls use fewer draws)
                draws = sorted({d for (t, m, bb, d) in res if (t, m, bb) == (*a, budget)}
                               & {d for (t, m, bb, d) in res if (t, m, bb) == (*b, budget)})
                if not draws:
                    continue
                da = np.stack([res[(*a, budget, d)][0] - res[(*b, budget, d)][0] for d in draws])
                db = np.stack([res[(*a, budget, d)][1] - res[(*b, budget, d)][1] for d in draws])
                pick = np.random.default_rng([args.seed, si, budget]).integers(
                    0, len(draws), (args.n_boot, len(draws)))
                cols = np.arange(1, args.n_boot + 1)[:, None]
                boot_auc = da[pick, cols].mean(1)
                boot_brier = db[pick, cols].mean(1)
                se = boot_auc.std(ddof=1)
                p = 2 * norm.sf(abs(da[:, 0].mean()) / se) if se > 0 else 1.0
                rows.append({
                    "split": split, "family": family, "a_features": a[0], "a_model": a[1],
                    "b_features": b[0], "b_model": b[1], "budget_defaults": budget, "draws": len(draws),
                    "delta_auc": da[:, 0].mean(), "auc_ci_low": np.quantile(boot_auc, 0.025),
                    "auc_ci_high": np.quantile(boot_auc, 0.975), "auc_se": se, "p": p,
                    "delta_brier": db[:, 0].mean(), "brier_ci_low": np.quantile(boot_brier, 0.025),
                    "brier_ci_high": np.quantile(boot_brier, 0.975),
                    "n_boot": args.n_boot, "seed": args.seed})
    out = pd.DataFrame(rows)
    out["p_holm"] = out.groupby(["split", "family"]).p.transform(holm)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / "paired_bootstrap.csv", index=False, float_format="%.6g")
    show = out[out.family == "primary"].pivot_table(
        index="budget_defaults", columns=["split", "a_features", "a_model"], values="delta_auc")
    print(show.round(4).to_string())
    print("wrote", RESULTS / "paired_bootstrap.csv")


if __name__ == "__main__":
    main()
