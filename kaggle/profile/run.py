"""Kaggle kernel: profile the Home Credit and Amex replication data.

Clones the repo and runs src/09_profile_replications.py on the attached
competition files. Writes profile.json and commit.txt; nothing else is kept.
"""
import shutil
import subprocess
from pathlib import Path

REPO = "https://github.com/attabeezy/yara-seqcredit"
SRC = Path("/tmp/repo")
OUT = Path("/kaggle/working")


def folder(name):
    hits = list(Path("/kaggle/input").rglob(name))
    if len(hits) != 1:
        raise SystemExit(f"expected one {name}, found {hits}")
    return hits[0].parent


subprocess.run(["git", "clone", "--depth", "1", REPO, str(SRC)], check=True)
commit = subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
(OUT / "commit.txt").write_text(commit + "\n")
print("commit", commit, flush=True)

subprocess.run(["python", "src/09_profile_replications.py",
                "--home-credit", str(folder("application_train.csv")),
                "--amex", str(folder("train_labels.csv")),
                "--out", str(OUT / "profile.json")], check=True, cwd=SRC)
shutil.rmtree(SRC)
