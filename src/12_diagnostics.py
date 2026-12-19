"""Audit and exploratory diagnostics for the replication results.

Follows docs/amex-diagnostics.md (fixed before running). For the dataset in
SEQCREDIT_DATASET, using training-part histories only (no labels are fitted,
no validation or test rows are read):

    audit  (replications) data checks A1 to A4: row alignment, time order, the
           last sequence row against the features file, pretraining outputs
    match  (all datasets) D1: top-1 matching of two random slices of the same
           history, by the untrained encoder, the full-pool encoder and the
           mean of the slice's numeric fields
    probe  (replications) D2: ridge regression from embeddings to the features
           file's last-value columns, R squared on held-out customers

Writes results/.../diagnostics/{audit.json, match.csv, probe.csv}. The audit
exits with an error after writing audit.json if any check fails.

    SEQCREDIT_DATASET=amex python src/12_diagnostics.py
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from coles import Encoder, Sequences, sample_slices
from config import DATASET, EMBEDDINGS, FEATURES, REPLICATIONS, RESULTS, SEED, SEQUENCES
from splits import make_splits

AMEX_CATS = ["B_30", "B_38", "D_114", "D_116", "D_117", "D_120", "D_126",
             "D_63", "D_64", "D_66", "D_68"]
TIME_FIELD = {"amex": ("days_before_last", -1), "homecredit": ("day", 1)}   # name, direction


def load_encoder(tag, seq, device):
    info = json.loads((EMBEDDINGS / tag / "run.json").read_text())
    model = Encoder(seq.vocab, n_num=seq.nums.shape[1], hidden=info["hidden"])
    model.load_state_dict(torch.load(EMBEDDINGS / tag / "encoder.pt", map_location="cpu"))
    return model.to(device).eval(), info


def audit(seq, train, out):
    res = {}
    z = np.load(next(SEQUENCES.glob("*.npz")))
    names = list(z["num_names"])
    feats = pd.read_parquet(FEATURES / f"train_{DATASET}.parquet")
    res["A1_rows_aligned"] = bool(len(feats) == len(seq) and (feats.app_id.to_numpy() == seq.app_id).all()
                                  and (feats.flag.to_numpy() == seq.flag).all())

    name, sign = TIME_FIELD[DATASET]
    t = seq.nums[:, names.index(name)].astype(np.float32)
    hist = np.repeat(np.arange(len(seq)), seq.lengths)
    same = hist[1:] == hist[:-1]
    steps = sign * np.diff(t)[same]
    last = t[seq.offsets[1:] - 1]
    res["A2_time_in_order"] = bool((steps >= 0).all())
    res["A2_bad_steps"] = int((steps < 0).sum())
    if DATASET == "amex":
        res["A2_last_rows_equal"] = bool(np.ptp(last) == 0)

    if DATASET == "amex":
        lastrow = seq.nums[seq.offsets[1:] - 1].astype(np.float32)
        rho = {}
        for c in names:
            if c in AMEX_CATS or f"{c}_last" not in feats:
                continue
            raw = feats[f"{c}_last"].to_numpy(np.float64)
            m = ~np.isnan(raw)
            if m.sum() < 2 or np.ptp(raw[m]) == 0:
                continue
            rho[c] = float(pd.Series(lastrow[m, names.index(c)]).corr(pd.Series(raw[m]), method="spearman"))
        vals = np.array(list(rho.values()))
        res["A3_fields_checked"] = len(rho)
        res["A3_min_spearman"] = float(np.nanmin(vals))
        res["A3_fields_below_0.999"] = sorted(c for c, r in rho.items() if not r >= 0.999)
        res["A3_last_row_matches"] = not res["A3_fields_below_0.999"]

    train_ids = set(seq.app_id[train])
    res["A4"] = {}
    for d in sorted(EMBEDDINGS.iterdir()):
        e = pd.read_parquet(d / "embeddings.parquet", columns=["app_id", "flag"])
        pool = np.load(d / "pool_app_id.npy")
        sd = torch.load(d / "encoder.pt", map_location="cpu")
        width = sum(min(16, int(v)) for v in seq.vocab) + seq.nums.shape[1]
        res["A4"][d.name] = {
            "aligned": bool((e.app_id.to_numpy() == seq.app_id).all() and (e.flag.to_numpy() == seq.flag).all()),
            "pool_in_train": bool(set(pool) <= train_ids), "pool_size": int(len(pool)),
            "input_width_ok": bool(sd["norm.weight"].shape[0] == width)}
    ok = [res["A1_rows_aligned"], res["A2_time_in_order"], res.get("A2_last_rows_equal", True),
          res.get("A3_last_row_matches", True)] + [all(v for k, v in r.items() if k != "pool_size")
                                                   for r in res["A4"].values()]
    res["all_passed"] = bool(all(ok))
    (out / "audit.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    return res["all_passed"]


@torch.no_grad()
def slice_vectors(seq, starts, lens, model, device, batch=512):
    vecs = []
    for i in range(0, len(starts), batch):
        cats, nums, lt = seq.batch(starts[i:i + batch], lens[i:i + batch], device)
        if model is None:
            valid = (torch.arange(nums.shape[1])[None, :] < lt[:, None]).to(device)
            v = (nums * valid[..., None]).sum(1) / lt[:, None].to(device)
        else:
            v = model(cats, nums, lt)
        vecs.append(v.float().cpu().numpy())
    return np.concatenate(vecs)


def top1(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-12)
    b = b / np.linalg.norm(b, axis=1, keepdims=True).clip(1e-12)
    return float(((a @ b.T).argmax(1) == np.arange(len(a))).mean())


def match(seq, train, out, device, n, group):
    rng = np.random.default_rng(SEED)
    cand = train[seq.lengths[train] >= 2]
    ids = np.sort(rng.choice(cand, size=min(n, len(cand)), replace=False))
    rows = []
    models = {"mean_of_fields": (None, None)}
    for tag in ("coles_random_p0", "coles_random_pall"):
        models[tag] = load_encoder(tag, seq, device)
    min_len, max_len = models["coles_random_pall"][1]["min_len"], models["coles_random_pall"][1]["max_len"]
    starts, lens, _ = sample_slices(seq, ids, 2, min_len, max_len, np.random.default_rng([SEED, 1]))
    for name, (model, _) in models.items():
        v = slice_vectors(seq, starts, lens, model, device)
        if model is None:       # put every field on the same scale before cosine similarity
            v = (v - v.mean(0)) / np.where(v.std(0) > 0, v.std(0), 1)
        a, b = v[0::2], v[1::2]
        groups = [top1(a[i:i + group], b[i:i + group]) for i in range(0, len(a) - group + 1, group)]
        rows.append({"dataset": DATASET, "representation": name, "histories": len(ids),
                     "min_len": min_len, "max_len": max_len, "identical_slices": float(
                         ((starts[0::2] == starts[1::2]) & (lens[0::2] == lens[1::2])).mean()),
                     f"top1_among_{group}": float(np.mean(groups)), f"top1_among_{len(ids)}": top1(a, b)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "match.csv", index=False)


def probe(seq, train, out, n):
    feats = pd.read_parquet(FEATURES / f"train_{DATASET}.parquet")
    targets = [c for c in feats.columns if c.endswith("_last") and c.removesuffix("_last") not in AMEX_CATS]
    rng = np.random.default_rng(SEED)
    pick = rng.choice(train, size=min(2 * n, len(train)), replace=False)
    fit, ev = pick[: len(pick) // 2], pick[len(pick) // 2:]
    rows = []
    for tag in ("coles_random_p0", "coles_random_pall", "coles_random_pall_shuf"):
        e = pd.read_parquet(EMBEDDINGS / tag / "embeddings.parquet")
        X = e[[c for c in e.columns if c.startswith("e")]].to_numpy(np.float64)
        sc = StandardScaler().fit(X[fit])
        Xf, Xe = sc.transform(X[fit]), sc.transform(X[ev])
        for c in targets:
            y = feats[c].to_numpy(np.float64)
            mf, me = ~np.isnan(y[fit]), ~np.isnan(y[ev])
            if mf.sum() < 100 or me.sum() < 100 or np.std(y[fit][mf]) == 0:
                continue
            mu, sd = y[fit][mf].mean(), y[fit][mf].std()
            r = Ridge(alpha=1.0).fit(Xf[mf], (y[fit][mf] - mu) / sd)
            ye = (y[ev][me] - mu) / sd
            pred = r.predict(Xe[me])
            rows.append({"dataset": DATASET, "embedding": tag, "target": c, "n_fit": int(mf.sum()),
                         "n_eval": int(me.sum()), "r2": float(1 - ((ye - pred) ** 2).sum() / ((ye - ye.mean()) ** 2).sum())})
    df = pd.DataFrame(rows)
    df.to_csv(out / "probe.csv", index=False)
    print(df.groupby("embedding").r2.agg(["median", lambda s: (s > 0.5).mean(), "size"]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-match", type=int, default=4096)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--n-probe", type=int, default=20000, help="customers per probe half")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq = Sequences(sorted(SEQUENCES.glob("*.npz")))
    train = make_splits(seq.app_id, seq.flag, seq.product, "random", SEED)["train"]
    out = RESULTS / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    passed = audit(seq, train, out) if DATASET in REPLICATIONS else True
    match(seq, train, out, device, a.n_match, a.group)
    if DATASET in REPLICATIONS:
        probe(seq, train, out, a.n_probe)
    if not passed:
        raise SystemExit("audit failed: see audit.json")


if __name__ == "__main__":
    main()
