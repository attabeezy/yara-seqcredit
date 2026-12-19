"""Kaggle kernel: fine-tune pretrained encoders on the labelled draws (GPU).

Inputs: the sequences kernel output and the pretrain kernel outputs whose
encoders are fine-tuned (kernel-metadata.json). Each embeddings folder found
under /kaggle/input appears as data/embeddings/<tag>. Runs
src/11_finetune.py once per entry of JOBS, one after another (one GPU), and
writes result rows and test predictions straight to /kaggle/working/results,
so a run cut short keeps what finished. JOBS is set by kaggle/push.py.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

JOBS = [["--init", "coles_random_pall"]]

REPO = "https://github.com/attabeezy/yara-seqcredit"
SRC = Path("/tmp/repo")
OUT = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

subprocess.run(["git", "clone", "--depth", "1", REPO, str(SRC)], check=True)
commit = subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
(OUT / "commit.txt").write_text(commit + "\n")

seqs = sorted(p for p in INPUT.rglob("sequences/train_*.npz") if "replications" not in p.parts
              and p.parent.parent.name not in ("homecredit", "amex"))
if not seqs:
    sys.exit("sequence files not found under /kaggle/input")
data = SRC / "data"
(data / "embeddings").mkdir(parents=True)
(data / "sequences").symlink_to(seqs[0].parent)
for enc in sorted(INPUT.rglob("embeddings/*/encoder.pt")):
    (data / "embeddings" / enc.parent.name).symlink_to(enc.parent)
(OUT / "results").mkdir(exist_ok=True)
shutil.rmtree(SRC / "results")      # committed results must not count as done runs
(SRC / "results").symlink_to(OUT / "results")
print("commit", commit, "| encoders:", sorted(p.name for p in (data / "embeddings").iterdir()), flush=True)
if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)

failed = []
for i, job in enumerate(JOBS):
    print(f"job {i}: {job}", flush=True)
    with open(OUT / f"finetune_{i:02d}.log", "w") as log:
        code = subprocess.run([sys.executable, "src/11_finetune.py", *job], cwd=SRC, env=os.environ,
                              stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"job {i} exit {code}", flush=True)
    if code:
        failed.append(i)
subprocess.run([sys.executable, "src/03_summarize_baselines.py"], cwd=SRC, check=True)
if failed:
    sys.exit(f"fine-tuning jobs failed: {failed}")
