"""Kaggle kernel: build features and sequences for one replication dataset.

Clones the repo and runs src/10_build_replication.py on the attached
competition files for DATASET (set by kaggle/push.py, one variant per
dataset). The output lands in /kaggle/working/<dataset>/features and
/kaggle/working/<dataset>/sequences, where the grid and pretrain kernels read
it with their DATASET set the same way. Competition data stays on Kaggle.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

DATASET = "homecredit"
MARKER = {"homecredit": "application_train.csv", "amex": "train_labels.csv"}

REPO = "https://github.com/attabeezy/yara-seqcredit"
SRC = Path("/tmp/repo")
OUT = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

hits = list(INPUT.rglob(MARKER[DATASET]))
if len(hits) != 1:
    sys.exit(f"expected one {MARKER[DATASET]} under {INPUT}, found {hits}")
subprocess.run(["git", "clone", "--depth", "1", REPO, str(SRC)], check=True)
commit = subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
(OUT / "commit.txt").write_text(commit + "\n")
print(DATASET, "| commit", commit, flush=True)

data = SRC / "data" / DATASET
data.mkdir(parents=True)
for sub in ("features", "sequences"):
    (OUT / DATASET / sub).mkdir(parents=True, exist_ok=True)
    (data / sub).symlink_to(OUT / DATASET / sub)
subprocess.run([sys.executable, "src/10_build_replication.py", "--input", str(hits[0].parent)],
               cwd=SRC, check=True, env={**os.environ, "SEQCREDIT_DATASET": DATASET})
shutil.rmtree(SRC)
