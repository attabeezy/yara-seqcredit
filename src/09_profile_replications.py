"""Profile the Home Credit and Amex replication data before any design choice.

Reads only IDs, labels, dates and history lengths, never a model input, and
writes results/replications/profile.json. Nothing here looks at a relation
between a feature and the label beyond the default rate by ID or date order,
which decides whether an ID-order or a date split is possible.

    python src/09_profile_replications.py --home-credit DIR --amex DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.csv as pcsv

ROOT = Path(__file__).resolve().parents[1]

# Home Credit history tables: the ID they hang off and their time column.
HC_TABLES = {
    "bureau": ("SK_ID_CURR", "DAYS_CREDIT"),
    "previous_application": ("SK_ID_CURR", "DAYS_DECISION"),
    "POS_CASH_balance": ("SK_ID_CURR", "MONTHS_BALANCE"),
    "credit_card_balance": ("SK_ID_CURR", "MONTHS_BALANCE"),
    "installments_payments": ("SK_ID_CURR", "DAYS_INSTALMENT"),
}


def lengths(counts, ids):
    n = counts.reindex(ids).fillna(0).to_numpy()
    q = np.percentile(n, [0, 5, 50, 95, 100])
    return {"coverage": float((n > 0).mean()), "min": q[0], "p5": q[1], "median": q[2],
            "p95": q[3], "max": q[4], "mean": float(n.mean())}


def by_tenths(order, y):
    """Default rate in tenths of the given ordering."""
    idx = np.argsort(order, kind="stable")
    return [float(c.mean()) for c in np.array_split(np.asarray(y)[idx], 10)]


def home_credit(d):
    app = pd.read_csv(d / "application_train.csv", usecols=["SK_ID_CURR", "TARGET"])
    test_ids = pd.read_csv(d / "application_test.csv", usecols=["SK_ID_CURR"]).SK_ID_CURR
    ids = app.SK_ID_CURR
    out = {
        "rows": len(app), "unique_ids": int(ids.nunique()),
        "defaults": int(app.TARGET.sum()), "default_rate": float(app.TARGET.mean()),
        "id_min": int(ids.min()), "id_max": int(ids.max()),
        "test_rows": len(test_ids), "test_id_min": int(test_ids.min()), "test_id_max": int(test_ids.max()),
        "test_ids_inside_train_range": float(test_ids.between(ids.min(), ids.max()).mean()),
        "default_rate_by_id_tenth": by_tenths(ids.to_numpy(), app.TARGET),
        "train_columns": len(pd.read_csv(d / "application_train.csv", nrows=0).columns),
        "tables": {},
    }
    for name, (key, tcol) in HC_TABLES.items():
        t = pd.read_csv(d / f"{name}.csv", usecols=[key, tcol])
        counts = t.groupby(key).size()
        out["tables"][name] = {
            "rows": len(t), "columns": len(pd.read_csv(d / f"{name}.csv", nrows=0).columns),
            "time_column": tcol, "time_min": float(t[tcol].min()), "time_max": float(t[tcol].max()),
            "per_train_app": lengths(counts, ids),
        }
        print(name, out["tables"][name], flush=True)
    return out


def amex(d):
    lab = pd.read_csv(d / "train_labels.csv")
    reader = pcsv.open_csv(d / "train_data.csv",
                           convert_options=pcsv.ConvertOptions(include_columns=["customer_ID", "S_2"]),
                           read_options=pcsv.ReadOptions(block_size=1 << 26))
    parts = []
    for batch in reader:
        parts.append(batch.to_pandas())
    rows = pd.concat(parts, ignore_index=True)
    rows["S_2"] = pd.to_datetime(rows.S_2)
    per = rows.groupby("customer_ID").S_2.agg(["size", "min", "max"])
    lab = lab.set_index("customer_ID").join(per, how="left")
    n = lab["size"].fillna(0).to_numpy()
    q = np.percentile(n, [0, 5, 50, 95, 100])
    header = pd.read_csv(d / "train_data.csv", nrows=0).columns
    last_month = lab["max"].dt.to_period("M").astype(str)
    return {
        "customers": len(lab), "defaults": int(lab.target.sum()), "default_rate": float(lab.target.mean()),
        "statement_rows": len(rows), "feature_columns": len(header) - 2,
        "statements_per_customer": {"min": q[0], "p5": q[1], "median": q[2], "p95": q[3], "max": q[4],
                                    "share_with_13": float((n == 13).mean())},
        "date_min": str(rows.S_2.min().date()), "date_max": str(rows.S_2.max().date()),
        "customers_by_last_statement_month": last_month.value_counts().sort_index().to_dict(),
        "default_rate_by_last_statement_month":
            lab.groupby(last_month).target.mean().round(4).to_dict(),
        "default_rate_by_first_statement_tenth": by_tenths(lab["min"].to_numpy(), lab.target),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--home-credit", type=Path, required=True)
    ap.add_argument("--amex", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "replications" / "profile.json")
    a = ap.parse_args()
    prof = {"home_credit": home_credit(a.home_credit), "amex": amex(a.amex)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(prof, indent=2, default=float) + "\n")
    print(json.dumps(prof, indent=2, default=float))


if __name__ == "__main__":
    main()
