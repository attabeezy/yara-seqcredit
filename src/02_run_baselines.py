"""Strong conventional baselines across label budgets.

Models: LightGBM with random-search tuning by inner cross-validation, and a
logistic regression on the same features, its regularisation chosen by inner
cross-validated AUC. logreg_ll (not run by default) is the same logistic
regression with the regularisation chosen by inner cross-validated log loss;
it was added after the calibration analysis showed AUC-tuned logistic
regression on embeddings giving nearly flat probabilities at small budgets. For every label budget (number of
labelled defaults, with non-defaults at the natural ratio) and every random
draw, the tuning protocol is identical, and the test set is never used to
choose anything.

Results append to results/<tag>_<split>.csv (tag "baselines" by default) and
the run resumes where it stopped, so it is safe to interrupt. Test-set
predictions for every run go to results/predictions/ (one parquet per model,
budget and draw, plus the test rows once per split), for paired bootstrap
comparisons later.

The same grid runs on encoder embeddings with --features-dir pointing at a
folder from src/06_pretrain.py, so both sides get an identical protocol.
--permute-labels shuffles the labels of each labelled draw (test labels are
untouched) for the label-permutation control; its tag gains "_perm".

--eval val scores the validation rows instead of the test rows and writes the
same files under results/validation/ (prediction files keep the names
*_test_rows.parquet etc., meaning the scored rows). It exists for the
confirmatory test in docs/confirmatory-logloss.md; nothing else reads the
validation rows.

    python src/02_run_baselines.py --split random
    python src/02_run_baselines.py --split time
    python src/02_run_baselines.py --split random --budgets 50,100 --draws 2 --trials 3  # smoke test
    python src/02_run_baselines.py --split random --features-dir data/embeddings/coles_random_pall --tag coles_random_pall
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler

from config import FEATURES, PREDICTIONS, RESULTS, SEED
from metrics import evaluate
from splits import draw_labelled, make_splits

DEFAULT_BUDGETS = "50,100,200,400,800,1600,3200,6400,13554"
# draws per budget: many for small budgets where the label subsample dominates variance
DEFAULT_DRAWS = "50:20,100:20,200:20,400:20,800:10,1600:5,3200:3,6400:3,13554:1"
LARGE_BUDGET = 3200          # at or above this, use --trials-large to keep run time sane


def load_features(folder):
    files = sorted(Path(folder).glob("*.parquet"))
    if not files:
        raise SystemExit(f"No parquet files in {folder}.")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    feat = [c for c in df.columns if c not in ("app_id", "flag")]
    return df, feat


def sample_lgb_params(rng):
    return {
        "objective": "binary", "verbosity": -1, "num_threads": 2, "bagging_freq": 1,
        "num_leaves": int(rng.choice([4, 8, 16, 32, 64])),
        "learning_rate": float(np.exp(rng.uniform(np.log(0.02), np.log(0.2)))),
        "min_child_samples": int(rng.choice([5, 10, 20, 40])),
        "feature_fraction": float(rng.uniform(0.4, 1.0)),
        "bagging_fraction": float(rng.uniform(0.6, 1.0)),
        "lambda_l2": float(np.exp(rng.uniform(np.log(0.01), np.log(30)))),
    }


def fit_lgb(Xtr, ytr, Xte, trials, folds, seed, max_rounds):
    rng = np.random.default_rng(seed)
    # feature_pre_filter must be off so min_child_samples can vary across trials
    ds = lgb.Dataset(Xtr, label=ytr, params={"feature_pre_filter": False}, free_raw_data=False)
    best = (-1, None, None)
    for _ in range(trials):
        params = sample_lgb_params(rng)
        params["seed"] = int(rng.integers(1 << 30))
        cv = lgb.cv({**params, "metric": "auc"}, ds, num_boost_round=max_rounds, nfold=folds,
                    stratified=True, seed=seed,
                    callbacks=[lgb.early_stopping(30, verbose=False)])
        key = [k for k in cv if k.endswith("auc-mean")][0]
        scores = np.array(cv[key])
        i = int(scores.argmax())
        if scores[i] > best[0]:
            best = (float(scores[i]), params, i + 1)
    _, params, rounds = best
    model = lgb.train(params, lgb.Dataset(Xtr, label=ytr, params={"feature_pre_filter": False}),
                      num_boost_round=max(10, int(rounds * 1.1)))
    return model.predict(Xte), {"cv_auc": best[0], "rounds": rounds, **{k: params[k] for k in
            ("num_leaves", "learning_rate", "min_child_samples")}}


def _slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def fit_logreg(Xtr, ytr, Xte, folds, seed, scoring="roc_auc"):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0, med)
    prep = lambda X: _slog(np.where(np.isnan(X), med, X))
    sc = StandardScaler().fit(prep(Xtr))
    m = LogisticRegressionCV(Cs=6, cv=folds, scoring=scoring, max_iter=500,
                             random_state=seed, n_jobs=2)
    m.fit(sc.transform(prep(Xtr)), ytr)
    return m.predict_proba(sc.transform(prep(Xte)))[:, 1], {"C": float(np.atleast_1d(m.C_)[0])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["random", "time"], default="random")
    ap.add_argument("--budgets", default=DEFAULT_BUDGETS)
    ap.add_argument("--draws", default=DEFAULT_DRAWS,
                    help="'50:20,100:20,...' or a single integer for every budget")
    ap.add_argument("--models", default="lgbm,logreg", help="any of lgbm, logreg, logreg_ll")
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--trials-large", type=int, default=6)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--max-rounds", type=int, default=600)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--features-dir", default=str(FEATURES))
    ap.add_argument("--tag", default="baselines")
    ap.add_argument("--permute-labels", action="store_true")
    ap.add_argument("--eval", choices=["test", "val"], default="test",
                    help="rows to score; val writes under results/validation/")
    args = ap.parse_args()
    tag = args.tag + ("_perm" if args.permute_labels else "")

    df, feat = load_features(args.features_dir)
    app_id, flag, product = df.app_id.to_numpy(), df.flag.to_numpy(), df["product"].to_numpy()
    X = df[feat].to_numpy(dtype=np.float32)
    splits = make_splits(app_id, flag, product, args.split, args.seed)
    test = splits[args.eval]                  # the scored rows: test, or validation
    ytest = flag[test]
    print(f"{tag}: {len(df)} histories, {len(feat)} features, split={args.split}; "
          f"train defaults {int(flag[splits['train']].sum())}, {args.eval} defaults {int(ytest.sum())}",
          flush=True)

    budgets = [int(b) for b in args.budgets.split(",")]
    if ":" in args.draws:
        draws = {int(k): int(v) for k, v in (p.split(":") for p in args.draws.split(","))}
    else:
        draws = {b: int(args.draws) for b in budgets}
    models = args.models.split(",")
    if set(models) - {"lgbm", "logreg", "logreg_ll"}:
        sys.exit(f"unknown model in --models: {args.models}")

    res_dir = RESULTS if args.eval == "test" else RESULTS / "validation"
    pred_dir = PREDICTIONS if args.eval == "test" else res_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"app_id": app_id[test], "flag": ytest}).to_parquet(
        pred_dir / f"{tag}_{args.split}_test_rows.parquet")
    out = res_dir / f"{tag}_{args.split}.csv"
    done = set()
    if out.exists():
        old = pd.read_csv(out)
        done = set(zip(old.model, old.budget_defaults, old.draw))

    for b in budgets:
        for d in range(draws.get(b, 1)):
            rng = np.random.default_rng([args.seed, b, d])
            idx = draw_labelled(flag, splits["train"], b, rng)
            Xtr, ytr = X[idx], flag[idx]
            if args.permute_labels:
                ytr = np.random.default_rng([args.seed, b, d, 99]).permutation(ytr)
            for name in models:
                if (name, b, d) in done:
                    continue
                t = time.time()
                if name == "lgbm":
                    trials = args.trials_large if b >= LARGE_BUDGET else args.trials
                    p, info = fit_lgb(Xtr, ytr, X[test], trials, args.folds,
                                      args.seed + 1000 * b + d, args.max_rounds)
                else:
                    trials = 0
                    p, info = fit_logreg(Xtr, ytr, X[test], args.folds, args.seed + 1000 * b + d,
                                         "neg_log_loss" if name == "logreg_ll" else "roc_auc")
                # predictions first, so a CSV row never exists without its file
                pd.DataFrame({"p": np.asarray(p, dtype=np.float64)}).to_parquet(
                    pred_dir / f"{tag}_{args.split}_{name}_b{b}_d{d}.parquet")
                row = {"split": args.split, "features": args.tag,
                       "labels": "permuted" if args.permute_labels else "true", "model": name, "budget_defaults": b, "draw": d,
                       "n_train": len(idx), "n_test": len(test), "test_defaults": int(ytest.sum()),
                       "trials": trials, "seed": args.seed, "eval_set": args.eval, "seconds": round(time.time() - t, 1),
                       **evaluate(ytest, p), "info": str(info)}
                pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
                print(f"{name:7s} budget={b:6d} draw={d:2d} auc={row['auc']:.4f} "
                      f"ap={row['ap']:.4f} brier={row['brier']:.5f} {row['seconds']}s", flush=True)
    print("done ->", out)


if __name__ == "__main__":
    main()
