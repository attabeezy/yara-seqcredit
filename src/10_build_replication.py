"""Build baseline features and encoder sequences for a replication dataset.

Follows docs/replication-protocol.md. The dataset comes from SEQCREDIT_DATASET
(homecredit or amex); --input is the folder holding the competition CSVs.
Writes, in the layout the Alfa scripts already read (config.FEATURES and
config.SEQUENCES for that dataset):

    features/train_<dataset>.parquet  app_id, product (always 0), flag, features
    sequences/train_<dataset>.npz     app_id, product, flag, lengths, cats, nums,
                                      cat_names, num_names, nums_ready

Rows are in app_id order in both files, so the split made by src/splits.py
from either file is the same. Sequence numeric fields are stored already
scaled (signed log, standardised on the training part's histories, clipped at
8, missing set to 0 with a flag), so src/coles.py uses them as they are. Only
the training part of the random split (seed 42) is used for those statistics.

    SEQCREDIT_DATASET=homecredit python src/10_build_replication.py --input DIR
    SEQCREDIT_DATASET=amex python src/10_build_replication.py --input DIR
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv

from config import DATASET, FEATURES, REPLICATIONS, SEED, SEQUENCES
from splits import make_splits

MAX_LEN = 512
CLIP = 8.0
AMEX_CATS = ["B_30", "B_38", "D_114", "D_116", "D_117", "D_120", "D_126",
             "D_63", "D_64", "D_66", "D_68"]
HC_TABLES = {   # name: (file, time column, days per unit of the time column)
    "inst": ("installments_payments.csv", "DAYS_INSTALMENT", 1),
    "pos": ("POS_CASH_balance.csv", "MONTHS_BALANCE", 30),
    "card": ("credit_card_balance.csv", "MONTHS_BALANCE", 30),
}
STATUS = "NAME_CONTRACT_STATUS"
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:5.0f}s] {msg}", flush=True)


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def train_rows(flag):
    """Row positions of the training part of the random split (seed 42)."""
    return make_splits(np.arange(len(flag)), flag, np.zeros(len(flag), int), "random", SEED)["train"]


def keep_last(app, n_apps, max_len):
    """For events sorted by app, a mask keeping each app's last max_len, and lengths."""
    counts = np.bincount(app, minlength=n_apps)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    rank = np.arange(len(app)) - starts[app]
    keep = rank >= np.maximum(counts - max_len, 0)[app]
    return keep, np.minimum(counts, max_len)


def scale(V, train_ev, owner=None, row_owner=None):
    """Scaled float16 copy of V with a missing flag for every column that has
    missing values. With owner (table code per column) and row_owner (table
    code per row), a column only counts on its own table's rows: elsewhere it
    is 0 with no flag."""
    n, f = V.shape

    def own(j):
        return slice(None) if owner is None or owner[j] < 0 else row_owner == owner[j]

    miss = [j for j in range(f) if np.isnan(V[own(j), j]).any()]
    out = np.zeros((n, f + len(miss)), dtype=np.float16)
    for j in range(f):
        o = np.zeros(n, bool)
        o[own(j)] = True
        x = slog(V[:, j].astype(np.float64))
        ref = x[train_ev & o]
        ref = ref[~np.isnan(ref)]
        mu, sd = (ref.mean(), ref.std()) if len(ref) else (0.0, 1.0)
        z = np.clip((x - mu) / (sd if sd > 0 else 1.0), -CLIP, CLIP)
        z[np.isnan(z) | ~o] = 0
        out[:, j] = z
        if j in miss:
            out[:, f + miss.index(j)] = np.isnan(V[:, j]) & o
    return out, miss


def write(app_id, flag, feats, cats, cat_names, nums, num_names, lengths):
    FEATURES.mkdir(parents=True, exist_ok=True)
    SEQUENCES.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.DataFrame({"app_id": app_id, "product": 0, "flag": flag}),
                    feats.reset_index(drop=True).astype(np.float32)], axis=1)
    df.to_parquet(FEATURES / f"train_{DATASET}.parquet")
    np.savez_compressed(SEQUENCES / f"train_{DATASET}.npz", app_id=app_id,
                        product=np.zeros(len(app_id), np.int64), flag=flag,
                        lengths=lengths.astype(np.int32), cats=cats, nums=nums,
                        cat_names=np.array(cat_names), num_names=np.array(num_names),
                        nums_ready=np.array(True))
    log(f"wrote {len(df)} rows, {feats.shape[1]} features, {len(cats)} events, "
        f"{len(cat_names)} categorical and {nums.shape[1]} numeric sequence fields, "
        f"length median {np.median(lengths):.0f} max {lengths.max()}, "
        f"{int((lengths == MAX_LEN).sum())} truncated at {MAX_LEN}")


def agg(df, app, cols, prefix, n_apps, last_rows):
    g = df[cols].groupby(app, sort=True).agg(["mean", "std", "min", "max"])
    g.columns = [f"{prefix}_{c}_{s}" for c, s in g.columns]
    last = df[cols].iloc[last_rows].set_axis(app[last_rows]).add_prefix(f"{prefix}_").add_suffix("_last")
    out = pd.concat([g, last], axis=1).reindex(np.arange(n_apps))
    out.insert(0, f"{prefix}_count", np.bincount(app, minlength=n_apps))
    return out


def home_credit(d):
    apps = pd.read_csv(d / "application_train.csv", usecols=["SK_ID_CURR", "TARGET"]).sort_values("SK_ID_CURR")
    app_id, flag = apps.SK_ID_CURR.to_numpy(), apps.TARGET.to_numpy().astype(np.int64)
    n = len(app_id)
    tr = np.zeros(n, bool)
    tr[train_rows(flag)] = True
    statuses = set()
    tabs, feats = {}, []
    for code, (name, (fname, tcol, unit)) in enumerate(HC_TABLES.items()):
        t = pd.read_csv(d / fname)
        t = t[t.SK_ID_CURR.isin(app_id)].reset_index(drop=True)
        if name == "inst":
            t["days_late"] = t.DAYS_ENTRY_PAYMENT - t.DAYS_INSTALMENT
            t["pay_ratio"] = (t.AMT_PAYMENT / t.AMT_INSTALMENT).replace([np.inf, -np.inf], np.nan)
        app = np.searchsorted(app_id, t.SK_ID_CURR.to_numpy())
        order = np.lexsort((np.arange(len(t)), t[tcol].to_numpy(), app))
        t, app = t.iloc[order].reset_index(drop=True), app[order]
        cols = [c for c in t.columns if c not in ("SK_ID_PREV", "SK_ID_CURR", STATUS)]
        t[cols] = t[cols].astype(np.float32)
        last_rows = np.r_[np.flatnonzero(np.diff(app)), len(app) - 1] if len(app) else np.array([], int)
        f = agg(t, app, cols, name, n, last_rows)
        if STATUS in t:
            s = t[STATUS].fillna("missing")
            statuses |= set(s)
            share = pd.crosstab(app, s, normalize="index").reindex(np.arange(n))
            f = pd.concat([f, share.add_prefix(f"{name}_status_")], axis=1)
        feats.append(f)
        tabs[name] = (code, t, app, cols, t[tcol].to_numpy(np.float64) * unit)
        log(f"{name}: {len(t)} events, {f.shape[1]} features")
    feats = pd.concat(feats, axis=1)

    # events of all tables plus one empty event for each application without any
    has = np.zeros(n, bool)
    for _, _, app, _, _ in tabs.values():
        has[app] = True
    empty = np.flatnonzero(~has)
    ev_app = np.concatenate([tabs[k][2] for k in tabs] + [empty])
    ev_tab = np.concatenate([np.full(len(tabs[k][2]), tabs[k][0]) for k in tabs] + [np.full(len(empty), len(tabs))])
    ev_row = np.concatenate([np.arange(len(tabs[k][2])) for k in tabs] + [np.zeros(len(empty), int)])
    ev_day = np.concatenate([tabs[k][4] for k in tabs] + [np.zeros(len(empty))])
    order = np.lexsort((ev_row, ev_tab, ev_day, ev_app))
    ev_app, ev_tab, ev_row, ev_day = ev_app[order], ev_tab[order], ev_row[order], ev_day[order]
    keep, lengths = keep_last(ev_app, n, MAX_LEN)
    ev_app, ev_tab, ev_row, ev_day = ev_app[keep], ev_tab[keep], ev_row[keep], ev_day[keep]

    num_names, owner = ["day"], [-1]
    for name, (code, t, _, cols, _) in tabs.items():
        num_names += [f"{name}_{c}" for c in cols]
        owner += [code] * len(cols)
    V = np.full((len(ev_app), len(num_names)), np.nan, dtype=np.float32)
    V[:, 0] = ev_day
    status_code = {s: i + 2 for i, s in enumerate(sorted(statuses))}   # 1: no status
    cats = np.ones((len(ev_app), 2), dtype=np.int16)
    cats[:, 0] = ev_tab + 1
    j = 1
    for name, (code, t, _, cols, _) in tabs.items():
        m = ev_tab == code
        V[m, j:j + len(cols)] = t[cols].to_numpy(np.float32)[ev_row[m]]
        if STATUS in t:
            cats[m, 1] = t[STATUS].fillna("missing").map(status_code).to_numpy()[ev_row[m]]
        j += len(cols)
    nums, miss = scale(V, tr[ev_app], np.array(owner), ev_tab)
    num_names += [f"{num_names[k]}_missing" for k in miss]
    write(app_id, flag, feats, cats, ["source", "status"], nums, num_names, lengths)


def amex(d):
    lab = pd.read_csv(d / "train_labels.csv").sort_values("customer_ID").reset_index(drop=True)
    flag = lab.target.to_numpy().astype(np.int64)
    n = len(lab)
    index = pd.Index(lab.customer_ID)
    header = pd.read_csv(d / "train_data.csv", nrows=0).columns
    numeric = [c for c in header if c not in ("customer_ID", "S_2", *AMEX_CATS)]
    types = {"customer_ID": pa.string(), "S_2": pa.string(), **{c: pa.string() for c in AMEX_CATS},
             **{c: pa.float32() for c in numeric}}
    reader = pcsv.open_csv(d / "train_data.csv", read_options=pcsv.ReadOptions(block_size=1 << 26),
                           convert_options=pcsv.ConvertOptions(column_types=types))
    apps, dates, nums, catcols = [], [], [], {c: [] for c in AMEX_CATS}
    for b in reader:
        cid = index.get_indexer(b.column("customer_ID").to_pandas())
        if (cid < 0).any():
            raise SystemExit("train_data has a customer missing from train_labels")
        apps.append(cid)
        dates.append(pd.to_datetime(b.column("S_2").to_pandas()).to_numpy("datetime64[D]").astype(np.int64))
        nums.append(np.column_stack([b.column(c).to_numpy(zero_copy_only=False) for c in numeric]).astype(np.float32))
        for c in AMEX_CATS:
            catcols[c].append(b.column(c))
    app, day = np.concatenate(apps), np.concatenate(dates)
    order = np.lexsort((day, app))
    app, day = app[order], day[order]
    X = np.concatenate(nums)[order]
    del nums
    log(f"read {len(app)} statements, {len(numeric)} numeric and {len(AMEX_CATS)} categorical features")

    codes = {}
    for c in AMEX_CATS:
        v = pa.chunked_array(catcols[c]).to_pandas().to_numpy(object)[order]
        vals = pd.Series(v).dropna().unique()
        try:
            vals = sorted(vals, key=float)
        except ValueError:
            vals = sorted(vals)
        codes[c] = pd.Series(v).map({x: i for i, x in enumerate(vals)}).to_numpy(np.float64)  # NaN stays
    del catcols

    counts = np.bincount(app, minlength=n)
    if (counts == 0).any():
        raise SystemExit(f"{int((counts == 0).sum())} customers have no statements")
    last = np.cumsum(counts) - 1
    df = pd.DataFrame(X, columns=numeric, copy=False)
    g = df.groupby(app, sort=True).agg(["mean", "std", "min", "max"])
    g.columns = [f"{c}_{s}" for c, s in g.columns]
    feats = [pd.DataFrame({"n_statements": counts}), g.reset_index(drop=True),
             df.iloc[last].reset_index(drop=True).add_suffix("_last")]
    cf = pd.DataFrame(codes)
    feats.append(cf.iloc[last].reset_index(drop=True).add_suffix("_last"))
    feats.append(cf.groupby(app, sort=True).nunique().reset_index(drop=True).add_suffix("_nunique"))
    feats = pd.concat(feats, axis=1)
    del df, g

    keep, lengths = keep_last(app, n, MAX_LEN)
    assert keep.all()
    tr = np.zeros(n, bool)
    tr[train_rows(flag)] = True
    first = np.r_[True, np.diff(app) != 0]
    since_prev = np.where(first, np.nan, np.r_[0, np.diff(day)]).astype(np.float32)
    before_last = (day[last][app] - day).astype(np.float32)
    V = np.column_stack([before_last, since_prev, X])
    del X
    num_names = ["days_before_last", "days_since_prev"] + numeric
    nums, miss = scale(V, tr[app])
    del V
    num_names += [f"{num_names[k]}_missing" for k in miss]
    cats = np.column_stack([np.where(np.isnan(codes[c]), 1, codes[c] + 2) for c in AMEX_CATS]).astype(np.int16)
    write(lab.index.to_numpy(np.int64), flag, feats, cats, AMEX_CATS, nums, num_names, lengths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True, help="folder with the competition CSVs")
    a = ap.parse_args()
    if DATASET not in REPLICATIONS:
        raise SystemExit("set SEQCREDIT_DATASET to homecredit or amex")
    {"homecredit": home_credit, "amex": amex}[DATASET](a.input)


if __name__ == "__main__":
    main()
