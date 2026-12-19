"""Kaggle kernel: run src/02_run_baselines.py jobs, two at a time.

Inputs: the features kernel output and, for encoder jobs, pretrain kernel
outputs (attached by kaggle/push.py --sources). Each embeddings folder found
under /kaggle/input appears as data/embeddings/<tag>. Result rows and test
predictions are written straight to /kaggle/working/results, so a run cut
short keeps what finished. JOBS is set by kaggle/push.py; the default is the
baseline grid on both splits. DATASET picks a replication (homecredit, amex):
features come from the replication kernel's <dataset>/features folder,
embeddings appear as data/<dataset>/embeddings/<tag>, and results land in
results/replications/<dataset>/.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

JOBS = [["--split", "random"], ["--split", "time"]]
PARALLEL = 2                       # each job uses 2 threads; Kaggle CPU has 4
DATASET = "alfa"
REPLICATIONS = ("homecredit", "amex")

REPO = "https://github.com/attabeezy/yara-seqcredit"
SRC = Path("/tmp/repo")
OUT = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

subprocess.run(["git", "clone", "--depth", "1", REPO, str(SRC)], check=True)
commit = subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
(OUT / "commit.txt").write_text(commit + "\n")

data = SRC / "data" if DATASET == "alfa" else SRC / "data" / DATASET
(data / "embeddings").mkdir(parents=True)
features = sorted(p for p in INPUT.rglob("features/train_*.parquet")
                  if (p.parent.parent.name == DATASET if DATASET in REPLICATIONS
                      else p.parent.parent.name not in REPLICATIONS))
if not features:
    sys.exit("feature parquets not found under /kaggle/input")
(data / "features").symlink_to(features[0].parent)
for emb in sorted(INPUT.rglob("embeddings/*/embeddings.parquet")):
    (data / "embeddings" / emb.parent.name).symlink_to(emb.parent)
(OUT / "results").mkdir(exist_ok=True)
shutil.rmtree(SRC / "results")      # committed results must not count as done runs
(SRC / "results").symlink_to(OUT / "results")
res = OUT / "results" if DATASET == "alfa" else OUT / "results" / "replications" / DATASET
env = {**os.environ, "SEQCREDIT_DATASET": DATASET}
print(DATASET, "| commit", commit, "| embeddings:", sorted(p.name for p in (data / "embeddings").iterdir()),
      flush=True)

codes, running = {}, []


def wait_one():
    while True:
        for k, (j, p) in enumerate(running):
            if p.poll() is not None:
                running.pop(k)
                codes[j] = p.returncode
                print(f"job {j} exit {codes[j]}", flush=True)
                return
        time.sleep(10)


for i, job in enumerate(JOBS):
    if len(running) >= PARALLEL:
        wait_one()
    print(f"job {i}: {job}", flush=True)
    log = open(OUT / f"grid_{i:02d}.log", "w")
    running.append((i, subprocess.Popen([sys.executable, "src/02_run_baselines.py", *job],
                                        cwd=SRC, env=env, stdout=log, stderr=subprocess.STDOUT)))
while running:
    wait_one()

if any(res.glob("*.csv")):     # validation-only jobs write under results/validation/
    subprocess.run([sys.executable, "src/03_summarize_baselines.py"], cwd=SRC, check=True, env=env)
if any(codes.values()):
    sys.exit(f"a grid job failed: {codes}")
