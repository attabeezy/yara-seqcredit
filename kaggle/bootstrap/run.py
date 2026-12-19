"""Kaggle kernel: analyses that need the saved grid predictions.

Inputs: the grid kernel outputs (attached in kernel-metadata.json), whose
results/predictions/ folders are gathered into one folder of links. Runs
src/07_paired_bootstrap.py (with ARGS) and src/08_calibration.py, which write
paired_bootstrap.csv and the calibration files to results/. VALIDATION picks
the validation predictions (results/validation/predictions/) instead of the
test ones. DATASET picks a replication (homecredit, amex): only predictions
under results/replications/<dataset>/ are used, and output goes there too.
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ARGS = []
VALIDATION = False                 # True: use the validation predictions instead of the test ones
DATASET = "alfa"

REPO = "https://github.com/attabeezy/yara-seqcredit"
SRC = Path("/tmp/repo")
OUT = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

subprocess.run(["git", "clone", "--depth", "1", REPO, str(SRC)], check=True)
commit = subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
(OUT / "commit.txt").write_text(commit + "\n")

preds = SRC / "predictions_in"
preds.mkdir()
for f in sorted(INPUT.rglob("predictions/*.parquet")):
    if (f.parent.parent.name == "validation") != VALIDATION:
        continue
    if not (DATASET in f.parts if DATASET != "alfa" else "replications" not in f.parts):
        continue
    link = preds / f.name
    if link.exists():
        # every grid kernel writes the test rows of its tags; equal copies are fine
        same = f.name.endswith("_test_rows.parquet") and pd.read_parquet(f).equals(pd.read_parquet(link))
        if not same:
            sys.exit(f"duplicate prediction file across inputs: {f.name}")
        continue
    link.symlink_to(f)
if not any(preds.iterdir()):
    sys.exit(f"no prediction files found under {INPUT} (VALIDATION={VALIDATION})")
print("commit", commit, "| prediction files:", len(list(preds.iterdir())), flush=True)
env = {**os.environ, "SEQCREDIT_ROOT": str(OUT), "SEQCREDIT_DATASET": DATASET}
subprocess.run([sys.executable, "src/07_paired_bootstrap.py", "--predictions", str(preds), *ARGS],
               cwd=SRC, check=True, env=env)
subprocess.run([sys.executable, "src/08_calibration.py", "--predictions", str(preds)],
               cwd=SRC, check=True, env=env)
