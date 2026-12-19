"""Shared constants for the label-efficiency project (Alfa and its replications)."""
import os
from pathlib import Path

# SEQCREDIT_ROOT lets tests run the scripts against a throwaway folder
ROOT = Path(os.environ.get("SEQCREDIT_ROOT", Path(__file__).resolve().parents[1]))
# SEQCREDIT_DATASET picks a replication (homecredit, amex); its data and
# results live in their own folders so nothing mixes with Alfa.
DATASET = os.environ.get("SEQCREDIT_DATASET", "alfa")
REPLICATIONS = ("homecredit", "amex")
if DATASET not in ("alfa", *REPLICATIONS):
    raise SystemExit(f"unknown SEQCREDIT_DATASET {DATASET!r}")
DATA = ROOT / "data" if DATASET == "alfa" else ROOT / "data" / DATASET
RAW_CACHE = DATA / "raw_cache"      # shards live here only while being processed
FEATURES = DATA / "features"        # one parquet of per-history features per shard
SEQUENCES = DATA / "sequences"      # one npz of truncated transaction sequences per shard
EMBEDDINGS = DATA / "embeddings"    # one folder of per-history encoder embeddings per run
RESULTS = ROOT / "results" if DATASET == "alfa" else ROOT / "results" / "replications" / DATASET
PREDICTIONS = RESULTS / "predictions"  # per-row test predictions, kept out of git
CONFIG = Path(__file__).resolve().parents[1] / "config"

HF_REPO = "mllab/alfa_ct"
HF_TREE = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main"
HF_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/"

# Order of the 20 values in every transaction, from the dataset card
# (confirmed by the sanity checks in 00_profile_columns.py before use).
COLS = [
    "app_id", "amnt", "currency", "operation_kind", "card_type",
    "operation_type", "operation_type_group", "ecommerce_flag",
    "payment_system", "income_flag", "mcc", "country", "city",
    "mcc_category", "day_of_week", "hour", "days_before", "weekofyear",
    "hour_diff", "transaction_number",
]
CI = {name: i for i, name in enumerate(COLS)}

SEED = 42
SPLIT_FRACTIONS = (0.6, 0.2, 0.2)   # train / validation / test
