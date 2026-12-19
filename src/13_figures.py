"""Paper figures and appendix tables, drawn only from the committed result files.

Writes PDF figures to docs/tmlr-submission/figures/ and LaTeX tables to
docs/tmlr-submission/tables/. No data or predictions are read: grid
summaries, paired bootstrap tables, calibration summaries and diagnostics
outputs only.

    python src/13_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "docs" / "tmlr-submission" / "figures"
BUDGETS = [50, 100, 200, 400, 800, 1600, 3200, 6400, 13554]

# reference categorical palette, fixed order (validated light: dataviz validator)
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, GREY, LIGHT = "#191919", "#666666", "#9c9c9c"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 1.6,
    "lines.markersize": 4, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})

# (features, model) -> label, colour, line style, marker
SERIES = {
    ("baselines", "lgbm"): ("LightGBM on features", INK, "-", "s"),
    ("coles_random_pall", "logreg"): ("encoder, logistic (AUC-tuned)", BLUE, "-", "o"),
    ("coles_random_pall", "logreg_ll"): ("encoder, logistic (log-loss-tuned)", ORANGE, "--", "^"),
    ("ft_random_pall", "ft"): ("encoder, fine-tuned", AQUA, "-.", "D"),
    ("coles_random_p0", "logreg"): ("untrained encoder, logistic", LIGHT, ":", "v"),
    ("coles_random_pall_shuf", "logreg"): ("shuffled-sequence encoder, logistic", LIGHT, "--", "x"),
    ("ft_random_p0", "ft"): ("untrained encoder, fine-tuned", VIOLET, ":", "P"),
}


def budget_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(BUDGETS)
    ax.set_xticklabels(["50", "100", "200", "400", "800", "1.6k", "3.2k", "6.4k", "13.6k"])
    ax.minorticks_off()
    ax.set_xlabel("labelled defaults")


def grid(path, split="random"):
    g = pd.read_csv(path)
    return g[(g.labels.astype(str).str.lower() == "true") & (g.split == split)]


def boot(path):
    return pd.read_csv(path)


def pick(b, family, a, am, bf="baselines", bm="lgbm", split="random"):
    x = b[(b.split == split) & (b.family == family) & (b.a_features == a) & (b.a_model == am)
          & (b.b_features == bf) & (b.b_model == bm)]
    return x.sort_values("budget_defaults")


def diff_plot(ax, x, label, colour, ls, marker, offset=1.0):
    sig = x.p_holm < 0.05
    xs = x.budget_defaults * offset
    ax.errorbar(xs, x.delta_auc, yerr=[x.delta_auc - x.auc_ci_low, x.auc_ci_high - x.delta_auc],
                color=colour, ls=ls, marker=None, elinewidth=0.8, capsize=0, label=None)
    ax.plot(xs[sig], x.delta_auc[sig], marker, color=colour, ls="none", label=label)
    ax.plot(xs[~sig], x.delta_auc[~sig], marker, color=colour, ls="none", mfc="white")


def fig_curves():
    g = grid(RES / "grid_summary.csv")
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    for (f, m), (label, c, ls, mk) in SERIES.items():
        x = g[(g.features == f) & (g.model == m)].sort_values("budget_defaults")
        ax.plot(x.budget_defaults, x.auc, ls=ls, marker=mk, color=c, label=label)
        if f in ("baselines", "coles_random_pall") and m != "logreg_ll":
            ax.fill_between(x.budget_defaults, x.auc - x.auc_sd.fillna(0), x.auc + x.auc_sd.fillna(0),
                            color=c, alpha=0.12, lw=0)
    budget_axis(ax)
    ax.set_ylabel("test AUC (mean over draws)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.savefig(OUT / "alfa_curves.pdf")


def fig_differences():
    b = boot(RES / "paired_bootstrap.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    runs = [("coles_random_pall", "seed 42", BLUE, "-", "o", 0.93), ("coles_random_pall_s43", "seed 43", ORANGE, "--", "^", 1.0),
            ("coles_random_pall_s44", "seed 44", AQUA, "-.", "D", 1.07)]
    for ax, model, title in ((axes[0], "logreg", "AUC-tuned logistic head"), (axes[1], "logreg_ll", "log-loss-tuned logistic head")):
        fam = "primary" if model == "logreg" else "logloss"
        for tag, lab, c, ls, mk, off in runs:
            diff_plot(ax, pick(b, fam, tag, model), f"random split, {lab}", c, ls, mk, off)
        diff_plot(ax, pick(b, fam, "coles_time_pall", model, split="time"), "ID-order split, seed 42", VIOLET, ":", "s", 1.14)
        ax.axhline(0, color=GREY, lw=0.8)
        budget_axis(ax)
        ax.set_title(title)
    axes[0].set_ylabel("AUC difference vs LightGBM")
    axes[1].legend(loc="upper right")
    fig.savefig(OUT / "alfa_differences.pdf")


def fig_pool():
    b = boot(RES / "paired_bootstrap.csv")
    pools = [("coles_random_p0", 0), ("coles_random_p1000", 1), ("coles_random_p10000", 2),
             ("coles_random_p100000", 3), ("coles_random_pall", 4)]
    fig, ax = plt.subplots(figsize=(4.0, 2.6))
    for budget, c, ls, mk, off in ((50, BLUE, "-", "o", -0.12), (400, ORANGE, "--", "^", 0.0), (6400, AQUA, "-.", "D", 0.12)):
        rows = []
        for tag, i in pools:
            x = pick(b, "primary", tag, "logreg")
            rows.append(x[x.budget_defaults == budget].assign(pos=i + off))
        x = pd.concat(rows)
        sig = x.p_holm < 0.05
        ax.errorbar(x.pos, x.delta_auc, yerr=[x.delta_auc - x.auc_ci_low, x.auc_ci_high - x.delta_auc],
                    color=c, ls=ls, elinewidth=0.8)
        ax.plot(x.pos[sig], x.delta_auc[sig], mk, color=c, ls="none", label=f"{budget} defaults")
        ax.plot(x.pos[~sig], x.delta_auc[~sig], mk, color=c, ls="none", mfc="white")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["0\n(untrained)", "1k", "10k", "100k", "578k\n(all)"])
    ax.set_xlabel("unlabelled pretraining pool (histories)")
    ax.set_ylabel("AUC difference vs LightGBM")
    ax.legend(loc="lower right")
    fig.savefig(OUT / "alfa_pool.pdf")


def fig_calibration():
    c = pd.read_csv(RES / "calibration_summary.csv")
    c = c[(c.split == "random") & (c.labels.astype(str).str.lower() == "true")]
    r = pd.read_csv(RES / "reliability.csv")
    r = r[(r.split == "random") & (r.labels.astype(str).str.lower() == "true")]
    keys = [("baselines", "lgbm"), ("coles_random_pall", "logreg"), ("coles_random_pall", "logreg_ll"), ("ft_random_pall", "ft")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for f, m in keys:
        label, col, ls, mk = SERIES[(f, m)]
        x = c[(c.features == f) & (c.model == m)].sort_values("budget_defaults")
        a1.plot(x.budget_defaults, x.cal_slope_median, ls=ls, marker=mk, color=col, label=label)
        y = r[(r.features == f) & (r.model == m) & (r.budget_defaults == 50)].sort_values("bin")
        a2.plot(y.predicted, y.observed, ls=ls, marker=mk, color=col, label=label)
    a1.axhline(1, color=GREY, lw=0.8)
    a1.set_yscale("log")
    a1.set_yticks([0.5, 1, 2, 5, 10, 20])
    a1.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
    a1.minorticks_off()
    budget_axis(a1)
    a1.set_ylabel("median calibration slope")
    a1.set_title("slope across budgets (1 is ideal)")
    lim = 0.085
    a2.plot([0, lim], [0, lim], color=GREY, lw=0.8)
    a2.set_xlim(0, lim)
    a2.set_ylim(0, lim)
    a2.set_xlabel("mean predicted risk (decile bin)")
    a2.set_ylabel("observed default rate")
    a2.set_title("reliability at 50 defaults")
    a2.legend(loc="lower right")
    fig.savefig(OUT / "alfa_calibration.pdf")


def fig_replications():
    sets = [("Alfa", RES / "paired_bootstrap.csv"),
            ("Home Credit", RES / "replications" / "homecredit" / "paired_bootstrap.csv"),
            ("Amex", RES / "replications" / "amex" / "paired_bootstrap.csv")]
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.5))
    for ax, (name, path) in zip(axes, sets):
        b = boot(path)
        diff_plot(ax, pick(b, "primary", "coles_random_pall", "logreg"), "logistic (AUC-tuned)", BLUE, "-", "o", 0.95)
        diff_plot(ax, pick(b, "logloss", "coles_random_pall", "logreg_ll"), "logistic (log-loss-tuned)", ORANGE, "--", "^", 1.05)
        ax.axhline(0, color=GREY, lw=0.8)
        budget_axis(ax)
        ax.set_xticks([50, 400, 6400])
        ax.set_xticklabels(["50", "400", "6.4k"])
        ax.set_title(name)
    axes[0].set_ylabel("AUC difference vs LightGBM")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.16))
    fig.savefig(OUT / "replications.pdf")


def fig_diagnostics():
    m = pd.concat([pd.read_csv(RES / "diagnostics" / "match.csv")] +
                  [pd.read_csv(RES / "replications" / d / "diagnostics" / "match.csv") for d in ("homecredit", "amex")])
    p = pd.concat([pd.read_csv(RES / "replications" / d / "diagnostics" / "probe.csv") for d in ("homecredit", "amex")])
    reps = [("mean_of_fields", "no encoder (slice mean)", LIGHT), ("coles_random_p0", "untrained encoder", VIOLET),
            ("coles_random_pall", "pretrained encoder", BLUE)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.5))
    names = {"alfa": "Alfa", "homecredit": "Home Credit", "amex": "Amex"}
    w = 0.26
    for i, (rep, label, col) in enumerate(reps):
        x = m[m.representation == rep].set_index("dataset").reindex(list(names))
        a1.bar(np.arange(3) + (i - 1) * w, x.top1_among_128, w * 0.92, color=col, label=label)
    a1.set_xticks(range(3))
    a1.set_xticklabels(names.values())
    a1.set_ylim(0, 1.05)
    a1.set_ylabel("top-1 slice matching (of 128)")
    a1.set_title("how easy is the pretraining task?")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, fontsize=6.5)
    embs = [("coles_random_p0", "untrained", VIOLET), ("coles_random_pall", "pretrained", BLUE),
            ("coles_random_pall_shuf", "pretrained, shuffled", LIGHT)]
    for i, (e, label, col) in enumerate(embs):
        y = p[p.embedding == e].groupby("dataset").r2.median().reindex(["homecredit", "amex"])
        a2.bar(np.arange(2) + (i - 1) * w, y, w * 0.92, color=col, label=label)
    a2.set_xticks(range(2))
    a2.set_xticklabels(["Home Credit", "Amex"])
    a2.set_ylim(0, 1)
    a2.set_ylabel("median R² of last-value targets")
    a2.set_title("what does pretraining keep?")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, fontsize=6.5)
    for ax in (a1, a2):
        ax.grid(axis="x", visible=False)
    fig.savefig(OUT / "diagnostics.pdf")


TAB = ROOT / "docs" / "tmlr-submission" / "tables"


def cell(r):
    mark = "$^*$" if r.p_holm < 0.05 else ""
    return (f"\\shortstack{{${r.delta_auc:+.3f}${mark}\\\\"
            f"{{\\scriptsize[{r.auc_ci_low:+.3f}, {r.auc_ci_high:+.3f}]}}}}")


def table_bootstrap():
    """Every pre-specified comparison against tuned LightGBM, with intervals."""
    rows = [("Alfa", RES / "paired_bootstrap.csv", [
                ("random", "primary", "coles_random_pall", "logreg", "frozen, logistic, seed 42"),
                ("random", "primary", "coles_random_pall_s43", "logreg", "frozen, logistic, seed 43"),
                ("random", "primary", "coles_random_pall_s44", "logreg", "frozen, logistic, seed 44"),
                ("time", "primary", "coles_time_pall", "logreg", "frozen, logistic, ID order"),
                ("random", "logloss", "coles_random_pall", "logreg_ll", "frozen, log-loss head"),
                ("random", "primary", "coles_random_pall", "lgbm", "frozen, LightGBM"),
                ("random", "ft_primary", "ft_random_pall", "ft", "fine-tuned")]),
            ("Home Credit", RES / "replications" / "homecredit" / "paired_bootstrap.csv", [
                ("random", "primary", "coles_random_pall", "logreg", "frozen, logistic"),
                ("random", "logloss", "coles_random_pall", "logreg_ll", "frozen, log-loss head"),
                ("random", "primary", "coles_random_pall", "lgbm", "frozen, LightGBM")]),
            ("Amex", RES / "replications" / "amex" / "paired_bootstrap.csv", [
                ("random", "primary", "coles_random_pall", "logreg", "frozen, logistic"),
                ("random", "logloss", "coles_random_pall", "logreg_ll", "frozen, log-loss head"),
                ("random", "primary", "coles_random_pall", "lgbm", "frozen, LightGBM")])]
    lines = ["\\begin{tabular}{ll" + "c" * 5 + "}", "\\toprule",
             "Dataset & Encoder model & 50 & 100 & 400 & 1{,}600 & 13{,}554 \\\\", "\\midrule"]
    for name, path, specs in rows:
        b = boot(path)
        for i, (split, fam, a, m, label) in enumerate(specs):
            x = pick(b, fam, a, m, split=split).set_index("budget_defaults")
            lines.append(f"{name if i == 0 else ''} & {label} & " +
                         " & ".join(cell(x.loc[k]) for k in (50, 100, 400, 1600, 13554)) + " \\\\")
        lines.append("\\midrule" if name != "Amex" else "\\bottomrule")
    lines.append("\\end{tabular}")
    (TAB / "bootstrap.tex").write_text("\n".join(lines) + "\n")


def table_auc():
    """Mean test AUC (standard deviation over draws) of the main Alfa runs."""
    g = grid(RES / "grid_summary.csv")
    keys = [("baselines", "lgbm", "LightGBM, features"), ("baselines", "logreg", "logistic, features"),
            ("baselines", "logreg_ll", "log-loss logistic, features"),
            ("coles_random_p0", "logreg", "logistic, untrained encoder"),
            ("coles_random_p1000", "logreg", "logistic, pool 1k"), ("coles_random_p10000", "logreg", "logistic, pool 10k"),
            ("coles_random_p100000", "logreg", "logistic, pool 100k"), ("coles_random_pall", "logreg", "logistic, pool all"),
            ("coles_random_pall", "logreg_ll", "log-loss logistic, pool all"), ("coles_random_pall", "lgbm", "LightGBM, pool all"),
            ("coles_random_pall_shuf", "logreg", "logistic, shuffled"), ("ft_random_p0", "ft", "fine-tuned, untrained start"),
            ("ft_random_pall", "ft", "fine-tuned, pool all")]
    lines = ["\\begin{tabular}{l" + "c" * len(BUDGETS) + "}", "\\toprule",
             "Model, input & " + " & ".join(f"{b:,}".replace(",", "{,}") for b in BUDGETS) + " \\\\", "\\midrule"]
    for f, m, label in keys:
        x = g[(g.features == f) & (g.model == m)].set_index("budget_defaults")
        lines.append(label + " & " + " & ".join(f"{x.loc[b].auc:.3f}" if b in x.index else "" for b in BUDGETS) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "alfa_auc.tex").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    table_bootstrap()
    table_auc()
    for f in (fig_curves, fig_differences, fig_pool, fig_calibration, fig_replications, fig_diagnostics):
        f()
        print("wrote", f.__name__)


if __name__ == "__main__":
    main()
