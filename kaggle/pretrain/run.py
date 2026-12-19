"""Kaggle kernel: pretrain the encoder and embed every history (GPU).

Reads the npz files from the sequences kernel output and runs
src/06_pretrain.py with ARGS, which kaggle/push.py sets for each run. The
embeddings folder lands in /kaggle/working/embeddings/<tag>, where grid
kernels read it. DATASET picks a replication (homecredit, amex), whose
sequences come from the replication kernel's <dataset>/sequences folder.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ARGS = ["--split", "random", "--pool", "all"]
DATASET = "alfa"
REPLICATIONS = ("homecredit", "amex")

REPO = "https://github.com/attabeezy/yara-seqcredit"
SRC = Path("/tmp/repo")
OUT = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

subprocess.run(["git", "clone", "--depth", "1", REPO, str(SRC)], check=True)
commit = subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
(OUT / "commit.txt").write_text(commit + "\n")

seqs = sorted(p for p in INPUT.rglob("sequences/train_*.npz")
              if (p.parent.parent.name == DATASET if DATASET in REPLICATIONS
                  else p.parent.parent.name not in REPLICATIONS))
if not seqs:
    sys.exit("sequence files not found under /kaggle/input")
print(DATASET, len(seqs), "sequence files | commit", commit, "| args", ARGS, flush=True)
if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)

data = SRC / "data" if DATASET == "alfa" else SRC / "data" / DATASET
data.mkdir(parents=True)
(data / "sequences").symlink_to(seqs[0].parent)
(OUT / "embeddings").mkdir(exist_ok=True)
(data / "embeddings").symlink_to(OUT / "embeddings")
subprocess.run([sys.executable, "src/06_pretrain.py", *ARGS], cwd=SRC, check=True,
               env={**os.environ, "SEQCREDIT_DATASET": DATASET})
