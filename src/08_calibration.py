"""Calibration of every grid run, from its saved test predictions.

Questions, fixed before looking at any result:
  1. Is each method calibrated in the large at each budget? (mean predicted
     over observed rate; calibration intercept, the shift a in
     logit P(y) = a + logit p that matches the observed rate)
  2. Are its probabilities too extreme or too timid? (calibration slope b in
     logit P(y) = c + b logit p; 1 is ideal, below 1 too extreme)
  3. Does the encoder's AUC gain at small budgets come with worse
     probabilities? (the same measures side by side; Brier differences with
     intervals are in results/paired_bootstrap.csv)

Also equal-mass ECE (10 bins), and the scaled Brier score 1 - Brier / Brier of
the constant prediction at the test default rate (0 is no skill). Nothing here
is recalibrated: a post-hoc recalibration could only use the labelled budget,
and the grid did not save out-of-fold predictions to fit one.

Writes, in results/:
  calibration_runs.csv     one row per run (split, features, labels, model,
                           budget, draw)
  calibration_summary.csv  means and standard deviations over draws, the
                           median slope (a few draws can dominate the mean)
                           and constant_runs, draws whose predictions are all
                           equal (no slope; e.g. LightGBM made no split)
  reliability.csv          observed against predicted risk in 10 equal-mass
                           bins, averaged over draws, at budgets 50, 400, 13554
  calibration.png          reliability curves and slope by budget

    python src/08_calibration.py
    python src/08_calibration.py --predictions /path/to/predictions
"""
import argparse
import multiprocessing
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import PREDICTIONS, RESULTS
from metrics import ece_equal_mass

BINS = 10
EPS = 1e-6
_Y = {}                              # test labels per (tag, split), for forked workers


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def recalibration(y, lp, slope=True, iters=50):
    """Maximum-likelihood (c, b) of logit P(y) = c + b * lp by Newton's method;
    with slope=False, b is fixed at 1 and only the intercept is fitted."""
    c, b = 0.0, 1.0
    for _ in range(iters):
        q = 1 / (1 + np.exp(-(c + b * lp)))
        r, w = y - q, q * (1 - q)
        if slope:
            g = np.array([r.sum(), (r * lp).sum()])
            H = np.array([[w.sum(), (w * lp).sum()], [(w * lp).sum(), (w * lp * lp).sum()]])
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:   # constant predictions: no slope
                return c, np.nan
            c, b = c + step[0], b + step[1]
        else:
            step = r.sum() / w.sum()
            c += step
        if np.abs(step).max() < 1e-10:
            break
    return c, b


def one_run(job):
    path, tag, split = job
    y = _Y[(tag, split)]
    p = np.clip(pd.read_parquet(path).p.to_numpy().astype(np.float64), EPS, 1 - EPS)
    lp = logit(p)
    rate = y.mean()
    brier = np.mean((p - y) ** 2)
    order = np.argsort(p, kind="stable")
    bins = np.array_split(order, BINS)
    return {
        "mean_pred_over_rate": p.mean() / rate,
        "cal_intercept": recalibration(y, lp, slope=False)[0],
        "cal_slope": recalibration(y, lp)[1],
        "ece": ece_equal_mass(y, p, BINS),
        "brier": brier,
        "scaled_brier": 1 - brier / (rate * (1 - rate)),
    }, [(k, p[i].mean(), y[i].mean()) for k, i in enumerate(bins)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, default=PREDICTIONS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--curve-budgets", default="50,400,13554", help="budgets for reliability curves")
    args = ap.parse_args()
    curve_budgets = [int(b) for b in args.curve_budgets.split(",")]

    pat = re.compile(r"^(.+)_(random|time)_(lgbm|logreg|logreg_ll|ft)_b(\d+)_d(\d+)\.parquet$")
    runs = pd.DataFrame([dict(zip(["tag", "split", "model", "budget_defaults", "draw"], m.groups()),
                              path=f)
                         for f in sorted(args.predictions.glob("*.parquet")) if (m := pat.match(f.name))])
    runs[["budget_defaults", "draw"]] = runs[["budget_defaults", "draw"]].astype(int)
    for tag, split in set(zip(runs.tag, runs.split)):
        _Y[(tag, split)] = pd.read_parquet(
            args.predictions / f"{tag}_{split}_test_rows.parquet").flag.to_numpy().astype(float)
    print(f"{len(runs)} runs", flush=True)
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        res = pool.map(one_run, zip(runs.path, runs.tag, runs.split), chunksize=8)

    # a "_perm" tag is the label-permutation control of the tag before it
    runs["labels"] = np.where(runs.tag.str.endswith("_perm"), "permuted", "true")
    runs["features"] = runs.tag.str.replace(r"_perm$", "", regex=True)
    keys = ["split", "features", "labels", "model", "budget_defaults"]
    per = pd.concat([runs[keys + ["draw"]], pd.DataFrame([r[0] for r in res])], axis=1)
    per = per.sort_values(keys + ["draw"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    per.to_csv(RESULTS / "calibration_runs.csv", index=False, float_format="%.6g")

    metrics = ["mean_pred_over_rate", "cal_intercept", "cal_slope", "ece", "brier", "scaled_brier"]
    g = per.groupby(keys)
    summary = (g[metrics].mean().join(g[metrics].std().add_suffix("_sd"))
               .join(g.cal_slope.median().rename("cal_slope_median"))
               .join(g.cal_slope.apply(lambda x: x.isna().sum()).rename("constant_runs"))
               .join(g.size().rename("draws")))
    summary.reset_index().to_csv(RESULTS / "calibration_summary.csv", index=False, float_format="%.6g")

    curves = pd.DataFrame([{**{k: runs.loc[i, k] for k in keys}, "draw": runs.loc[i, "draw"],
                            "bin": b, "predicted": pm, "observed": om}
                           for i, (_, bins) in enumerate(res) for b, pm, om in bins])
    curves = curves[curves.budget_defaults.isin(curve_budgets) & (curves.labels == "true")]
    curves = curves.groupby(keys + ["bin"])[["predicted", "observed"]].mean().reset_index()
    curves.to_csv(RESULTS / "reliability.csv", index=False, float_format="%.6g")
    plot(summary.reset_index(), curves, curve_budgets)
    print(summary.reset_index().query("labels == 'true'")
          .pivot_table(index="budget_defaults", columns=["split", "features", "model"],
                       values="cal_slope_median").round(2).to_string())
    print("wrote calibration_runs.csv, calibration_summary.csv, reliability.csv, calibration.png")


def plot(summary, curves, budgets):
    """Reliability at three budgets and slope by budget, for the hand-built
    features and the full-pool encoder on the random split."""
    show = {("baselines", "lgbm"): ("features, LightGBM", "#1f5fa8", "-"),
            ("baselines", "logreg"): ("features, logistic regression", "#c2571a", "-"),
            ("coles_random_pall", "lgbm"): ("encoder, LightGBM", "#1f5fa8", "--"),
            ("coles_random_pall", "logreg"): ("encoder, logistic regression", "#c2571a", "--"),
            ("baselines", "logreg_ll"): ("features, log-loss-tuned logistic", "#3a8a3a", "-"),
            ("coles_random_pall", "logreg_ll"): ("encoder, log-loss-tuned logistic", "#3a8a3a", "--"),
            ("ft_random_pall", "ft"): ("fine-tuned encoder", "#7b3fa0", "-.")}
    fig, axes = plt.subplots(1, len(budgets) + 1, figsize=(4.2 * (len(budgets) + 1), 4))
    s = summary[(summary.split == "random") & (summary.labels == "true")]
    c = curves[curves.split == "random"]
    for ax, b in zip(axes, budgets):
        top = 0
        for (f, m), (name, col, ls) in show.items():
            d = c[(c.features == f) & (c.model == m) & (c.budget_defaults == b)]
            if len(d):
                ax.plot(d.predicted, d.observed, ls, color=col, marker="o", ms=3, label=name)
                top = max(top, d.predicted.max(), d.observed.max())
        ax.plot([0, top], [0, top], ":", color="grey", lw=1)
        ax.set(title=f"{b} labelled defaults", xlabel="mean predicted risk (bin)",
               ylabel="observed default rate (bin)")
    ax = axes[-1]
    for (f, m), (name, col, ls) in show.items():
        d = s[(s.features == f) & (s.model == m)].sort_values("budget_defaults")
        if len(d):
            ax.plot(d.budget_defaults, d.cal_slope_median, ls, color=col, marker="o", ms=3, label=name)
    ax.axhline(1, color="grey", ls=":", lw=1)
    ax.set(xscale="log", title="median calibration slope (1 is ideal)", xlabel="labelled defaults",
           ylabel="slope")
    axes[0].legend(fontsize=7)
    fig.suptitle("Random split, test set, averaged over label draws", fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULTS / "calibration.png", dpi=150)


if __name__ == "__main__":
    main()
