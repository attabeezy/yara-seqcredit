"""Pretrain the CoLES-style encoder on an unlabeled pool, then embed every history.

The pool is drawn only from the training part of the chosen split (never
validation or test), as a nested random subset: the first N of one fixed
permutation, so smaller pools sit inside larger ones. Every pool size gets the
same number of optimisation steps, so pool size is the only thing that varies.
--pool 0 skips training and embeds with the randomly initialised encoder.
The split always uses the project seed (config.SEED), as the grid does; --seed
varies only initialisation, slice sampling, the pool draw and the shuffle, so
other seeds never pretrain on validation or test histories.

Writes data/embeddings/<tag>/: embeddings.parquet (app_id, product, flag,
e0..), pool_app_id.npy (every pretraining history), encoder.pt,
pretrain_log.csv (loss by step) and run.json.

    python src/06_pretrain.py --split random --pool all
    python src/06_pretrain.py --split random --pool 10000
    python src/06_pretrain.py --split random --pool all --shuffle   # control
    python src/06_pretrain.py --split random --pool all --seed 43 --tag coles_random_pall_s43
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch

from coles import Encoder, Sequences, contrastive_loss, embed_all, sample_slices
from config import EMBEDDINGS, SEED, SEQUENCES
from splits import make_splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["random", "time"], default="random")
    ap.add_argument("--pool", default="all", help="number of histories, or 'all'")
    ap.add_argument("--shuffle", action="store_true", help="shuffled-sequence control")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128, help="histories per step")
    ap.add_argument("--k", type=int, default=4, help="slices per history")
    ap.add_argument("--min-len", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--embed-batch", type=int, default=1024)
    ap.add_argument("--max-shards", type=int, default=None, help="for tests")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    torch.manual_seed(args.seed)

    files = sorted(SEQUENCES.glob("*.npz"))[: args.max_shards]
    if not files:
        raise SystemExit("No sequence files. Run src/05_build_sequences.py first.")
    seq = Sequences(files)
    if args.shuffle:
        seq.shuffle_within(args.seed)
    train = make_splits(seq.app_id, seq.flag, seq.product, args.split, SEED)["train"]
    perm = np.random.default_rng([args.seed, 7]).permutation(train)
    pool = perm if args.pool == "all" else perm[: int(args.pool)]
    tag = args.tag or f"coles_{args.split}_p{args.pool}" + ("_shuf" if args.shuffle else "")
    out = EMBEDDINGS / tag
    out.mkdir(parents=True, exist_ok=True)
    print(f"{tag}: {len(seq)} histories, pool {len(pool)}, device {device}, "
          f"loaded in {time.time() - t0:.0f}s", flush=True)

    model = Encoder(seq.vocab, n_num=seq.nums.shape[1], hidden=args.hidden).to(device)
    log = []
    if len(pool):
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps)
        scaler = torch.amp.GradScaler(enabled=amp)
        rng = np.random.default_rng([args.seed, 11])
        model.train()
        t1 = time.time()
        for step in range(1, args.steps + 1):
            ids = rng.choice(pool, size=min(args.batch, len(pool)), replace=False)
            starts, lens, labels = sample_slices(seq, ids, args.k, args.min_len, args.max_len, rng)
            cats, nums, lens_t = seq.batch(starts, lens, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                z = model(cats, nums, lens_t)
            loss = contrastive_loss(z, torch.from_numpy(labels).to(device), args.temperature)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if step % 100 == 0 or step == args.steps:
                log.append({"step": step, "loss": float(loss.detach()), "seconds": round(time.time() - t1, 1)})
                print(f"step {step} loss {log[-1]['loss']:.4f} {log[-1]['seconds']}s", flush=True)
    train_seconds = log[-1]["seconds"] if log else 0.0
    pd.DataFrame(log, columns=["step", "loss", "seconds"]).to_csv(out / "pretrain_log.csv", index=False)
    torch.save(model.state_dict(), out / "encoder.pt")

    t2 = time.time()
    emb = embed_all(model, seq, device, args.embed_batch, amp)
    if not np.isfinite(emb).all():
        raise SystemExit("non-finite embeddings")
    df = pd.DataFrame(emb, columns=[f"e{i}" for i in range(emb.shape[1])])
    df.insert(0, "flag", seq.flag)
    df.insert(0, "product", seq.product)
    df.insert(0, "app_id", seq.app_id)
    df.to_parquet(out / "embeddings.parquet")
    np.save(out / "pool_app_id.npy", seq.app_id[np.sort(pool)])   # not parquet: the grid reads those
    embed_seconds = round(time.time() - t2, 1)

    info = {**vars(args), "tag": tag, "split_seed": SEED, "pool_size": int(len(pool)), "n_histories": len(seq),
            "device": str(device), "train_seconds": train_seconds,
            "embed_seconds": embed_seconds, "final_loss": log[-1]["loss"] if log else None}
    (out / "run.json").write_text(json.dumps(info, indent=2))
    print(f"done -> {out} (train {train_seconds}s, embed {embed_seconds}s)", flush=True)


if __name__ == "__main__":
    main()
