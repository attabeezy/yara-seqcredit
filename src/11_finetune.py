"""Fine-tune a pretrained encoder end to end on each labelled draw (docs/finetune-protocol.md).

For every budget and draw the labelled subset is the grid's own
(src/splits.py draw_labelled, generator seeded by (seed, budget, draw)). The
encoder starts from data/embeddings/<init>/encoder.pt with a linear head on
its last hidden state. The epoch count is chosen on a stratified 20 percent
holdout of the labelled subset (held-out log loss, patience 3); the model is
then retrained from the same start on the whole subset for that many epochs
and scores the test rows. Nothing here reads validation or test labels to
choose anything.

Output matches the grid: results/<tag>_<split>.csv (model "ft"), and test
predictions in results/predictions/<tag>_<split>_ft_b<budget>_d<draw>.parquet
plus the test rows, so src/07_paired_bootstrap.py and src/08_calibration.py
read them. Resumable like the grid.

    python src/11_finetune.py --init coles_random_pall
    python src/11_finetune.py --init coles_random_pall_shuf --shuffle --budgets 50,400,6400 --draws 3
    python src/11_finetune.py --init coles_random_pall --permute-labels --budgets 400,6400 --draws 3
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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from coles import Encoder, Sequences
from config import EMBEDDINGS, PREDICTIONS, RESULTS, SEED, SEQUENCES
from metrics import evaluate
from splits import draw_labelled, make_splits

DEFAULT_BUDGETS = "50,100,200,400,800,1600,3200,6400,13554"
DEFAULT_DRAWS = "50:20,100:20,200:20,400:20,800:10,1600:5,3200:3,6400:3,13554:1"


class Classifier(nn.Module):
    def __init__(self, encoder, prior):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.hidden, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, float(np.log(prior / (1 - prior))))

    def forward(self, cats, nums, lengths):
        return self.head(self.encoder(cats, nums, lengths)).squeeze(1)


def batches(seq, rows, size, rng, block=50):
    """Shuffled batches of rows, grouped by similar length within blocks."""
    rows = rng.permutation(rows)
    out = []
    for i in range(0, len(rows), size * block):
        chunk = rows[i: i + size * block]
        chunk = chunk[np.argsort(seq.lengths[chunk], kind="stable")]
        out += [chunk[j: j + size] for j in range(0, len(chunk), size)]
    return [out[k] for k in rng.permutation(len(out))]


@torch.no_grad()
def predict(model, seq, rows, device, amp, size=1024):
    model.eval()
    out = np.empty(len(rows), dtype=np.float64)
    order = np.argsort(seq.lengths[rows], kind="stable")
    for i in range(0, len(order), size):
        k = order[i: i + size]
        r = rows[k]
        cats, nums, lens = seq.batch(seq.offsets[r], seq.lengths[r], device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logit = model(cats, nums, lens)
        out[k] = torch.sigmoid(logit.float()).double().cpu().numpy()
    return out


def train(seq, state, hidden, rows, y, epochs, args, device, amp, seed, holdout=None):
    """Train from the starting weights. With holdout (rows, labels), stop after
    args.patience epochs without improvement and return the best epoch count;
    otherwise train exactly `epochs` epochs and return the model."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc = Encoder(seq.vocab, n_num=seq.nums.shape[1], hidden=hidden)
    enc.load_state_dict(state)
    model = Classifier(enc, float(np.clip(y.mean(), 1e-4, 1 - 1e-4))).to(device)
    opt = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": args.lr_encoder},
                             {"params": model.head.parameters(), "lr": args.lr_head}],
                            weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(enabled=amp)
    label = dict(zip(rows.tolist(), y.astype(np.float32).tolist()))
    best, best_epoch, curve = np.inf, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        for b in batches(seq, rows, args.batch, rng):
            cats, nums, lens = seq.batch(seq.offsets[b], seq.lengths[b], device)
            target = torch.tensor([label[r] for r in b.tolist()], device=device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logit = model(cats, nums, lens)
            loss = F.binary_cross_entropy_with_logits(logit.float(), target)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        if holdout is None:
            continue
        p = np.clip(predict(model, seq, holdout[0], device, amp), 1e-6, 1 - 1e-6)
        yh = holdout[1]
        ll = float(-np.mean(yh * np.log(p) + (1 - yh) * np.log(1 - p)))
        curve.append(round(ll, 6))
        if ll < best - 1e-6:
            best, best_epoch = ll, epoch
        elif epoch - best_epoch >= args.patience:
            break
    return (max(best_epoch, 1), curve) if holdout is not None else model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["random", "time"], default="random")
    ap.add_argument("--init", required=True, help="folder in data/embeddings with encoder.pt")
    ap.add_argument("--shuffle", action="store_true", help="fine-tune on shuffled histories (control)")
    ap.add_argument("--permute-labels", action="store_true")
    ap.add_argument("--budgets", default=DEFAULT_BUDGETS)
    ap.add_argument("--draws", default=DEFAULT_DRAWS,
                    help="'50:20,100:20,...' or a single integer for every budget")
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr-encoder", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-shards", type=int, default=None, help="for tests")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    init = EMBEDDINGS / args.init
    info = json.loads((init / "run.json").read_text())
    if bool(info.get("shuffle")) != args.shuffle:
        sys.exit(f"--shuffle must match how {args.init} was pretrained")
    tag = (args.tag or "ft_" + args.init.removeprefix("coles_")) + ("_perm" if args.permute_labels else "")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    state = torch.load(init / "encoder.pt", map_location="cpu")

    files = sorted(SEQUENCES.glob("*.npz"))[: args.max_shards]
    if not files:
        sys.exit("No sequence files. Run src/05_build_sequences.py first.")
    seq = Sequences(files)
    if args.shuffle:
        seq.shuffle_within(info["seed"])          # the order the shuffled encoder saw
    flag = seq.flag
    splits = make_splits(seq.app_id, flag, seq.product, args.split, args.seed)
    test = splits["test"]
    ytest = flag[test]
    print(f"{tag}: {len(seq)} histories, init {args.init}, device {device}; "
          f"train defaults {int(flag[splits['train']].sum())}, test defaults {int(ytest.sum())}", flush=True)

    budgets = [int(b) for b in args.budgets.split(",")]
    if ":" in args.draws:
        draws = {int(k): int(v) for k, v in (p.split(":") for p in args.draws.split(","))}
    else:
        draws = {b: int(args.draws) for b in budgets}

    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"app_id": seq.app_id[test], "flag": ytest}).to_parquet(
        PREDICTIONS / f"{tag}_{args.split}_test_rows.parquet")
    out = RESULTS / f"{tag}_{args.split}.csv"
    done = set()
    if out.exists():
        old = pd.read_csv(out)
        done = set(zip(old.budget_defaults, old.draw))

    for b in budgets:
        for d in range(draws.get(b, 1)):
            if (b, d) in done:
                continue
            t = time.time()
            idx = draw_labelled(flag, splits["train"], b, np.random.default_rng([args.seed, b, d]))
            y = flag[idx]
            if args.permute_labels:
                y = np.random.default_rng([args.seed, b, d, 99]).permutation(y)
            run_seed = args.seed + 1000 * b + d
            fit, hold, yfit, yhold = train_test_split(idx, y, test_size=args.holdout, stratify=y,
                                                      random_state=run_seed)
            epochs, curve = train(seq, state, info["hidden"], fit, yfit, args.max_epochs, args,
                                  device, amp, run_seed, holdout=(hold, yhold))
            model = train(seq, state, info["hidden"], idx, y, epochs, args, device, amp, run_seed)
            p = predict(model, seq, test, device, amp)
            # predictions first, so a CSV row never exists without its file
            pd.DataFrame({"p": p}).to_parquet(PREDICTIONS / f"{tag}_{args.split}_ft_b{b}_d{d}.parquet")
            row = {"split": args.split, "features": tag.removesuffix("_perm"),
                   "labels": "permuted" if args.permute_labels else "true", "model": "ft",
                   "budget_defaults": b, "draw": d, "n_train": len(idx), "n_test": len(test),
                   "test_defaults": int(ytest.sum()), "trials": 0, "seed": args.seed, "eval_set": "test",
                   "seconds": round(time.time() - t, 1), **evaluate(ytest, p),
                   "info": str({"init": args.init, "epochs": epochs, "holdout_logloss": curve})}
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            print(f"ft budget={b:6d} draw={d:2d} epochs={epochs} auc={row['auc']:.4f} "
                  f"brier={row['brier']:.5f} {row['seconds']}s", flush=True)
    print("done ->", out)


if __name__ == "__main__":
    main()
