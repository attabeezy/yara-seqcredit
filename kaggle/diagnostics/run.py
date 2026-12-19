"""Kaggle kernel: audit and diagnostics of docs/amex-diagnostics.md (CPU).

Inputs: the dataset's sequence build (the sequences kernel for Alfa, the
replication kernel for Home Credit and Amex, which also gives the features
file) and its pretraining kernels (kernel_sources, set by kaggle/push.py).
Each embeddings folder found under /kaggle/input appears as
data/<dataset>/embeddings/<tag>. Runs src/12_diagnostics.py and writes its
outputs to /kaggle/working/results.
"""
import os
import subprocess
import sys
from pathlib import Path

DATASET = "amex"
REPLICATIONS = ("homecredit", "amex")

REPO = "https://github.com/attabeezy/yara-seqcredit"
SRC = Path("/tmp/repo")
OUT = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

subprocess.run(["git", "clone", "--depth", "1", REPO, str(SRC)], check=True)
commit = subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
(OUT / "commit.txt").write_text(commit + "\n")


def mine(p):
    return p.parent.parent.name == DATASET if DATASET in REPLICATIONS else p.parent.parent.name not in REPLICATIONS


seqs = sorted(p for p in INPUT.rglob("sequences/train_*.npz") if mine(p))
if not seqs:
    sys.exit("sequence files not found under /kaggle/input")
data = SRC / "data" if DATASET == "alfa" else SRC / "data" / DATASET
data.mkdir(parents=True, exist_ok=True)
(data / "sequences").symlink_to(seqs[0].parent)
if DATASET in REPLICATIONS:
    feats = sorted(p for p in INPUT.rglob(f"features/train_{DATASET}.parquet") if mine(p))
    (data / "features").symlink_to(feats[0].parent)
(data / "embeddings").mkdir()
for enc in sorted(INPUT.rglob("embeddings/*/encoder.pt")):
    (data / "embeddings" / enc.parent.name).symlink_to(enc.parent)
(OUT / "results").mkdir(exist_ok=True)
subprocess.run(["rm", "-rf", str(SRC / "results")], check=True)
(SRC / "results").symlink_to(OUT / "results")
print(DATASET, "| commit", commit, "| encoders:", sorted(p.name for p in (data / "embeddings").iterdir()), flush=True)
subprocess.run([sys.executable, "src/12_diagnostics.py"], cwd=SRC, check=True,
               env={**os.environ, "SEQCREDIT_DATASET": DATASET})
