"""End-to-end test on synthetic shards with the Alfa schema, and on fake Home
Credit and Amex files for the replications. No network, no real data.

Runs feature building, sequence building, pretraining (trained, untrained and
shuffled), the grid on features and on embeddings, the label-permutation
control, the summary, the paired bootstrap, calibration, the Kaggle kernel
wrappers and a kaggle/push.py dry run, all in a temporary folder, and checks
the outputs line up. Needs torch, lightgbm, scikit-learn, pyarrow.

    python tests/test_pipeline.py
"""
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

N_SHARDS, PER_SHARD, MAX_LEN = 2, 900, 64


def synthetic_shard(path, start_id, rng):
    spec = json.loads((REPO / "config" / "columns.json").read_text())["categorical"]
    from config import COLS
    rows = []
    for i in range(PER_SHARD):
        n = int(rng.integers(6, 150))
        risky = rng.random() < 0.15
        tx = np.zeros((n, len(COLS)))
        tx[:, COLS.index("app_id")] = start_id + i
        tx[:, COLS.index("amnt")] = rng.uniform(0, 0.88, n)
        for name, s in spec.items():
            tx[:, COLS.index(name)] = rng.integers(1, s["max"] + 1, n)
        if risky:   # a sequence pattern the encoder could pick up
            tx[n // 2:, COLS.index("mcc")] = 7
        tx[:, COLS.index("hour")] = rng.integers(0, 24, n)
        tx[:, COLS.index("days_before")] = np.sort(rng.integers(1, 360, n))[::-1]
        tx[:, COLS.index("hour_diff")] = np.r_[-1, rng.integers(0, 500, n - 1)]
        tx[:, COLS.index("transaction_number")] = np.arange(1, n + 1)
        flag = int(rng.random() < (0.5 if risky else 0.05))
        rows.append({"app_id": start_id + i, "transactions": tx.tolist(),
                     "product": int(rng.integers(0, 5)), "flag": flag})
    pq.write_table(pa.Table.from_pylist(rows), path)


AMEX_CATS = ["B_30", "B_38", "D_114", "D_116", "D_117", "D_120", "D_126", "D_63", "D_64", "D_66", "D_68"]


def fake_home_credit(d, rng, n=900):
    """Home Credit layout: applications plus three history tables; the last 30
    applications have no history and one instalment row belongs to no application."""
    d.mkdir(parents=True)
    ids = np.sort(rng.choice(np.arange(100000, 200000), n, replace=False))
    risk = rng.random(n) < 0.2
    y = (rng.random(n) < np.where(risk, 0.4, 0.04)).astype(int)
    pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y, "AMT_INCOME_TOTAL": 1.0}).to_csv(d / "application_train.csv", index=False)
    inst, pos, card = [], [], []
    for i, a in enumerate(ids[:-30]):
        k = int(rng.integers(1, 60))
        due = -np.sort(rng.integers(1, 2000, k))[::-1]
        late = rng.integers(0, 40 if risk[i] else 5, k)
        amt = rng.uniform(1000, 9000, k)
        paid = amt * np.where(rng.random(k) < (0.3 if risk[i] else 0.02), 0.5, 1.0)
        paid[rng.random(k) < 0.02] = np.nan
        inst += [dict(SK_ID_PREV=1, SK_ID_CURR=a, NUM_INSTALMENT_VERSION=1, NUM_INSTALMENT_NUMBER=j,
                      DAYS_INSTALMENT=due[j], DAYS_ENTRY_PAYMENT=due[j] + late[j], AMT_INSTALMENT=amt[j],
                      AMT_PAYMENT=paid[j]) for j in range(k)]
        pos += [dict(SK_ID_PREV=2, SK_ID_CURR=a, MONTHS_BALANCE=-m - 1, CNT_INSTALMENT=12.0,
                     CNT_INSTALMENT_FUTURE=float(m), NAME_CONTRACT_STATUS=rng.choice(["Active", "Completed"]),
                     SK_DPD=int(risk[i]) * m, SK_DPD_DEF=0) for m in range(int(rng.integers(0, 15)))]
        if rng.random() < 0.3:
            card += [dict(SK_ID_PREV=3, SK_ID_CURR=a, MONTHS_BALANCE=-m - 1, AMT_BALANCE=rng.uniform(0, 5e4),
                          AMT_DRAWINGS_ATM_CURRENT=rng.choice([np.nan, 100.0]),
                          NAME_CONTRACT_STATUS=rng.choice(["Active", "Demand"]), SK_DPD=0)
                     for m in range(int(rng.integers(1, 12)))]
    inst.append(dict(SK_ID_PREV=9, SK_ID_CURR=999999, NUM_INSTALMENT_VERSION=1, NUM_INSTALMENT_NUMBER=0,
                     DAYS_INSTALMENT=-5, DAYS_ENTRY_PAYMENT=-5, AMT_INSTALMENT=0.0, AMT_PAYMENT=1.0))
    pd.DataFrame(inst).to_csv(d / "installments_payments.csv", index=False)
    pd.DataFrame(pos).to_csv(d / "POS_CASH_balance.csv", index=False)
    pd.DataFrame(card).to_csv(d / "credit_card_balance.csv", index=False)


def fake_amex(d, rng, n=900):
    """Amex layout: labels plus monthly statements in shuffled row order."""
    d.mkdir(parents=True)
    cust = [f"{h:064x}" for h in rng.integers(0, 2**62, n)]
    risk = rng.random(n) < 0.3
    y = (rng.random(n) < np.where(risk, 0.7, 0.1)).astype(int)
    pd.DataFrame({"customer_ID": cust, "target": y}).to_csv(d / "train_labels.csv", index=False)
    months = pd.date_range("2017-03-01", "2018-03-01", freq="MS")
    rows = []
    for i, c in enumerate(cust):
        for m in months[-int(rng.integers(1, 14)):]:
            row = {"customer_ID": c, "S_2": (m + pd.Timedelta(days=int(rng.integers(0, 28)))).strftime("%Y-%m-%d")}
            row.update({f"P_{j}": rng.normal(1.0 if risk[i] else 0.0) if rng.random() > 0.1 else np.nan
                        for j in range(5)})
            row.update({cc: rng.choice(["CO", "CR"]) if cc in ("D_63", "D_64")
                        else (float(rng.integers(0, 3)) if rng.random() > 0.2 else np.nan) for cc in AMEX_CATS})
            rows.append(row)
    pd.DataFrame(rows).sample(frac=1, random_state=0).to_csv(d / "train_data.csv", index=False)


def run(env, *cmd):
    r = subprocess.run([sys.executable, *cmd], cwd=REPO, env=env, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"FAILED: {' '.join(cmd)}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r.stdout


def run_kernel(kernel, root, subs):
    """Run kaggle/<kernel>/run.py locally with its Kaggle paths swapped for
    folders under root. It clones the committed HEAD of this repo, as on Kaggle."""
    code = (REPO / "kaggle" / kernel / "run.py").read_text()
    subs = {"REPO": repr(str(REPO)), "SRC": f"Path({str(root / 'clone')!r})",
            "OUT": f"Path({str(root / 'working')!r})", "INPUT": f"Path({str(root / 'input')!r})",
            **subs}
    for var, value in subs.items():
        code, n = re.subn(rf"^{var} = .*$", lambda m: f"{var} = {value}", code, flags=re.M)
        assert n == 1, (kernel, var)
    (root / "working").mkdir(parents=True)
    script = root / "run.py"
    script.write_text(code)
    env = {k: v for k, v in os.environ.items() if not k.startswith("SEQCREDIT_")}
    r = subprocess.run([sys.executable, str(script)], cwd=root, env=env, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"FAILED kernel {kernel}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return root / "working"


def main():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env = {**os.environ, "SEQCREDIT_ROOT": str(root), "SEQCREDIT_LOCAL_SHARDS": "1"}
        raw = root / "data" / "raw_cache"
        raw.mkdir(parents=True)
        for s in range(N_SHARDS):
            synthetic_shard(raw / f"train_{s:03d}.parquet", 1000 * s + 1, rng)

        run(env, "src/01_build_features.py", "--keep-raw")
        out = run(env, "src/05_build_sequences.py", "--keep-raw", "--max-len", str(MAX_LEN))
        assert "last no older than first in 1.0000" in out, out

        # sequences: order matches features, truncation keeps the most recent tail
        feats = pd.concat([pd.read_parquet(f) for f in sorted((root / "data/features").glob("*.parquet"))])
        z = [np.load(f) for f in sorted((root / "data/sequences").glob("*.npz"))]
        app = np.concatenate([x["app_id"] for x in z])
        lengths = np.concatenate([x["lengths"] for x in z])
        assert (app == feats.app_id.to_numpy()).all()
        assert lengths.max() == MAX_LEN and lengths.min() >= 6
        assert (feats.n_txn.to_numpy() >= lengths).all()
        cats0 = z[0]["cats"]
        assert cats0.min() >= 1 and len(cats0) == z[0]["lengths"].sum()
        first = pq.read_table(raw / "train_000.parquet").slice(0, 1).to_pylist()[0]
        tail = np.array(first["transactions"])[-MAX_LEN:]
        from config import CI
        days = z[0]["nums"][: z[0]["lengths"][0], 1].astype(float)
        assert np.allclose(days, tail[:, CI["days_before"]]), "truncation did not keep the tail"

        # shuffled control keeps each history's transactions, only reorders them
        from coles import Sequences
        files = sorted((root / "data/sequences").glob("*.npz"))
        a, b = Sequences(files), Sequences(files)
        b.shuffle_within(1)
        for i in (0, 5, 777):
            s, e = a.offsets[i], a.offsets[i + 1]
            ka = np.sort(np.c_[a.cats[s:e], a.nums[s:e].astype(np.float32)].view("V").ravel())
            kb = np.sort(np.c_[b.cats[s:e], b.nums[s:e].astype(np.float32)].view("V").ravel())
            assert (ka == kb).all()
        assert not (a.cats == b.cats).all()

        small = ["--steps", "40", "--batch", "32", "--hidden", "32", "--embed-batch", "256"]
        run(env, "src/06_pretrain.py", "--split", "random", "--pool", "all", *small)
        run(env, "src/06_pretrain.py", "--split", "random", "--pool", "0", *small)
        run(env, "src/06_pretrain.py", "--split", "random", "--pool", "200", "--shuffle", *small)
        emb_root = root / "data/embeddings"
        assert sorted(p.name for p in emb_root.iterdir()) == [
            "coles_random_p0", "coles_random_p200_shuf", "coles_random_pall"]
        e = pd.read_parquet(emb_root / "coles_random_pall/embeddings.parquet")
        assert (e.app_id.to_numpy() == app).all() and e.shape[1] == 3 + 32
        log = pd.read_csv(emb_root / "coles_random_pall/pretrain_log.csv")
        assert len(log) == 1 and np.isfinite(log.loss).all()
        assert len(pd.read_csv(emb_root / "coles_random_p0/pretrain_log.csv")) == 0
        info = json.loads((emb_root / "coles_random_p200_shuf/run.json").read_text())
        assert info["pool_size"] == 200

        # pool never contains validation or test histories
        from splits import make_splits
        sp = make_splits(a.app_id, a.flag, a.product, "random", 42)
        perm = np.random.default_rng([42, 7]).permutation(sp["train"])
        assert set(perm) == set(sp["train"]) and not set(perm[:200]) & set(sp["test"])
        # another pretraining seed keeps the project split
        run(env, "src/06_pretrain.py", "--split", "random", "--pool", "all", "--seed", "43",
            "--tag", "coles_random_pall_s43", *small)
        info = json.loads((emb_root / "coles_random_pall_s43/run.json").read_text())
        pool = set(np.load(emb_root / "coles_random_pall_s43/pool_app_id.npy"))
        assert info["split_seed"] == 42 and pool == set(a.app_id[sp["train"]])

        grid = ["--budgets", "10,20", "--draws", "2", "--trials", "2", "--max-rounds", "30"]
        run(env, "src/02_run_baselines.py", "--split", "random", *grid)
        run(env, "src/02_run_baselines.py", "--split", "random", *grid)   # resumes, adds nothing
        run(env, "src/02_run_baselines.py", "--split", "random", *grid,
            "--features-dir", str(emb_root / "coles_random_pall"), "--tag", "coles_random_pall")
        run(env, "src/02_run_baselines.py", "--split", "random", *grid,
            "--features-dir", str(emb_root / "coles_random_pall"), "--tag", "coles_random_pall",
            "--permute-labels")
        res = root / "results"
        base = pd.read_csv(res / "baselines_random.csv")
        enc = pd.read_csv(res / "coles_random_pall_random.csv")
        perm_res = pd.read_csv(res / "coles_random_pall_perm_random.csv")
        assert len(base) == len(enc) == len(perm_res) == 8
        assert set(perm_res.labels) == {"permuted"} and set(enc.features) == {"coles_random_pall"}
        assert (base.n_train.to_numpy() == enc.n_train.to_numpy()).all()
        preds = res / "predictions"
        t1 = pd.read_parquet(preds / "baselines_random_test_rows.parquet")
        t2 = pd.read_parquet(preds / "coles_random_pall_random_test_rows.parquet")
        assert len(t1) == len(t2) and (t1.app_id.to_numpy() == t2.app_id.to_numpy()).all() \
            and (t1.flag.to_numpy() == t2.flag.to_numpy()).all(), \
            f"test rows differ: {t1.dtypes.to_dict()} {t2.dtypes.to_dict()} {len(t1)} {len(t2)}"
        p = pd.read_parquet(preds / "coles_random_pall_random_lgbm_b20_d1.parquet")
        assert len(p) == len(t1) and p.p.between(0, 1).all()
        for extra in ([], ["--features-dir", str(emb_root / "coles_random_pall"), "--tag", "coles_random_pall"]):
            run(env, "src/02_run_baselines.py", "--split", "random", *grid, "--models", "logreg_ll", *extra)
        ll = pd.read_csv(res / "coles_random_pall_random.csv")
        assert len(ll) == 12 and (ll.model == "logreg_ll").sum() == 4
        summary = run(env, "src/03_summarize_baselines.py")
        assert "coles_random_pall" in summary and "permuted" in summary
        run(env, "src/07_paired_bootstrap.py", "--n-boot", "50", "--workers", "2")
        pb = pd.read_csv(res / "paired_bootstrap.csv")
        assert len(pb) == 12 and set(pb.family) == {"primary", "same_head", "logloss"}, pb
        r = pb[(pb.family == "primary") & (pb.a_model == "logreg") & (pb.budget_defaults == 20)].iloc[0]
        want = (enc[(enc.model == "logreg") & (enc.budget_defaults == 20)].auc.mean()
                - base[(base.model == "lgbm") & (base.budget_defaults == 20)].auc.mean())
        assert abs(r.delta_auc - want) < 1e-5 and r.auc_ci_low <= r.auc_ci_high and 0 < r.p_holm <= 1
        run(env, "src/08_calibration.py", "--workers", "2", "--curve-budgets", "10,20")
        cal = pd.read_csv(res / "calibration_runs.csv")
        assert len(cal) == 32 and set(cal.labels) == {"true", "permuted"}
        both = cal.merge(base, on=["model", "budget_defaults", "draw"]).query("features_x == 'baselines' and labels_x == 'true'")
        assert len(both) == 8 and np.allclose(both.mean_pred_over_rate_x, both.mean_pred_over_rate_y,
                                              rtol=1e-4)
        assert (res / "calibration.png").exists() and len(pd.read_csv(res / "reliability.csv"))
        cs = pd.read_csv(res / "calibration_summary.csv")
        assert {"cal_slope_median", "constant_runs"} <= set(cs.columns) and (cs.draws == 2).all()
        cal_mod = importlib.import_module("08_calibration")
        lp = np.random.default_rng(1).normal(-3, 1, 200000)
        yy = np.random.default_rng(2).random(lp.size) < 1 / (1 + np.exp(-(0.4 + 0.6 * lp)))
        c, b = cal_mod.recalibration(yy.astype(float), lp)
        assert abs(c - 0.4) < 0.1 and abs(b - 0.6) < 0.03, (c, b)

        # Kaggle kernel wrappers, with fake /kaggle/input layouts (committed code only)
        k = root / "k_pretrain"
        (k / "input" / "seq-kernel").mkdir(parents=True)
        (k / "input" / "seq-kernel" / "sequences").symlink_to(root / "data" / "sequences")
        w = run_kernel("pretrain", k, {"ARGS": repr(["--split", "random", "--pool", "100", "--steps",
                                                     "5", "--hidden", "16", "--tag", "ktest"])})
        assert (w / "embeddings" / "ktest" / "embeddings.parquet").exists()
        k = root / "k_grid"
        (k / "input" / "feat-kernel").mkdir(parents=True)
        (k / "input" / "feat-kernel" / "features").symlink_to(root / "data" / "features")
        (k / "input" / "pre-kernel" / "embeddings").mkdir(parents=True)
        (k / "input" / "pre-kernel" / "embeddings" / "coles_random_pall").symlink_to(
            emb_root / "coles_random_pall")
        tiny = ["--split", "random", "--budgets", "10", "--draws", "1", "--trials", "1", "--max-rounds", "20"]
        w = run_kernel("grid", k, {"JOBS": repr([tiny, tiny + ["--features-dir",
                       "data/embeddings/coles_random_pall", "--tag", "coles_random_pall"]])})
        assert len(pd.read_csv(w / "results" / "baselines_random.csv")) == 2
        assert len(pd.read_csv(w / "results" / "coles_random_pall_random.csv")) == 2
        assert (w / "results" / "grid_summary.csv").exists()
        k = root / "k_grid_val"
        (k / "input" / "feat-kernel").mkdir(parents=True)
        (k / "input" / "feat-kernel" / "features").symlink_to(root / "data" / "features")
        w = run_kernel("grid", k, {"JOBS": repr([tiny + ["--models", "lgbm", "--eval", "val"]])})
        assert len(pd.read_csv(w / "results" / "validation" / "baselines_random.csv")) == 1

        k = root / "k_bootstrap"
        (k / "input" / "grid-kernel" / "results").mkdir(parents=True)
        (k / "input" / "grid-kernel" / "results" / "predictions").symlink_to(preds)
        (k / "input" / "grid-kernel-2" / "results" / "predictions").mkdir(parents=True)
        shutil.copy(preds / "baselines_random_test_rows.parquet", k / "input" / "grid-kernel-2" / "results" / "predictions")
        w = run_kernel("bootstrap", k, {"ARGS": repr(["--n-boot", "20", "--workers", "1"])})
        assert len(pd.read_csv(w / "results" / "paired_bootstrap.csv")) == 12
        assert len(pd.read_csv(w / "results" / "calibration_runs.csv")) == 32

        # validation scoring (confirmatory test): separate folder, disjoint rows
        before = (res / "baselines_random.csv").read_text()
        run(env, "src/02_run_baselines.py", "--split", "random", *grid, "--models", "lgbm", "--eval", "val")
        run(env, "src/02_run_baselines.py", "--split", "random", *grid, "--models", "logreg_ll", "--eval", "val",
            "--features-dir", str(emb_root / "coles_random_pall"), "--tag", "coles_random_pall")
        val = res / "validation"
        vb = pd.read_csv(val / "baselines_random.csv")
        assert len(vb) == 4 and set(vb.eval_set) == {"val"} and (res / "baselines_random.csv").read_text() == before
        vrows = pd.read_parquet(val / "predictions" / "baselines_random_test_rows.parquet")
        assert len(vrows) and not set(vrows.app_id) & set(t1.app_id)
        run(env, "src/07_paired_bootstrap.py", "--predictions", str(val / "predictions"), "--n-boot", "50", "--workers", "2")
        vp = pd.read_csv(res / "paired_bootstrap.csv")
        assert len(vp) == 2 and set(vp.family) == {"logloss"} and set(vp.b_model) == {"lgbm"}, vp
        k = root / "k_bootstrap_val"
        (k / "input" / "grid-kernel" / "results").mkdir(parents=True)
        (k / "input" / "grid-kernel" / "results" / "predictions").symlink_to(preds)
        (k / "input" / "val-kernel" / "results" / "validation").mkdir(parents=True)
        (k / "input" / "val-kernel" / "results" / "validation" / "predictions").symlink_to(val / "predictions")
        w = run_kernel("bootstrap", k, {"ARGS": repr(["--n-boot", "20", "--workers", "1"]), "VALIDATION": "True"})
        assert len(pd.read_csv(w / "results" / "paired_bootstrap.csv")) == 2

        finetune(root, env, emb_root, preds, res, pb, base)
        dry =subprocess.run([sys.executable, "kaggle/push.py", "pretrain", "--name", "x",
                              "--set", 'ARGS=["--pool","10"]', "--sources", "a/b", "--dry-run"],
                             cwd=REPO, capture_output=True, text=True, check=True).stdout
        assert "yara-seqcredit-pretrain-x" in dry and "ARGS = ['--pool', '10']" in dry and "a/b" in dry
        replications(root, rng)
    print("all pipeline tests passed")


def finetune(root, env, emb_root, preds, res, pb, base):
    """Fine-tuning (src/11_finetune.py): same labelled draws as the grid, test
    predictions in the grid layout, and the ft_* bootstrap families."""
    tiny = ["--split", "random", "--max-epochs", "2", "--patience", "1", "--batch", "32"]
    run(env, "src/11_finetune.py", "--init", "coles_random_pall", "--budgets", "10,20", "--draws", "2", *tiny)
    out = run(env, "src/11_finetune.py", "--init", "coles_random_pall", "--budgets", "10,20", "--draws", "2", *tiny)
    assert "ft budget" not in out                     # resumed, nothing redone
    run(env, "src/11_finetune.py", "--init", "coles_random_p0", "--budgets", "10,20", "--draws", "2", *tiny)
    run(env, "src/11_finetune.py", "--init", "coles_random_p200_shuf", "--shuffle", "--tag", "ft_random_pall_shuf",
        "--budgets", "10", "--draws", "1", *tiny)
    run(env, "src/11_finetune.py", "--init", "coles_random_pall", "--permute-labels", "--budgets", "20",
        "--draws", "1", *tiny)
    r = subprocess.run([sys.executable, "src/11_finetune.py", "--init", "coles_random_p200_shuf", *tiny],
                       cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode and "--shuffle must match" in r.stderr, r.stderr[-500:]
    ft = pd.read_csv(res / "ft_random_pall_random.csv")
    assert len(ft) == 4 and set(ft.model) == {"ft"} and set(ft.features) == {"ft_random_pall"}
    lg = base[base.model == "lgbm"].set_index(["budget_defaults", "draw"]).n_train
    assert (ft.set_index(["budget_defaults", "draw"]).n_train == lg).all()
    perm = pd.read_csv(res / "ft_random_pall_perm_random.csv")
    assert len(perm) == 1 and set(perm.labels) == {"permuted"} and set(perm.features) == {"ft_random_pall"}
    t = pd.read_parquet(preds / "ft_random_pall_random_test_rows.parquet")
    tb = pd.read_parquet(preds / "baselines_random_test_rows.parquet")
    assert (t.app_id.to_numpy() == tb.app_id.to_numpy()).all() and (t.flag.to_numpy() == tb.flag.to_numpy()).all(), \
        (t.dtypes.to_dict(), tb.dtypes.to_dict(), len(t), len(tb))
    p = pd.read_parquet(preds / "ft_random_pall_random_ft_b20_d1.parquet").p
    assert len(p) == len(t) and p.between(0, 1).all() and p.dtype == np.float64

    run(env, "src/07_paired_bootstrap.py", "--n-boot", "50", "--workers", "2")
    pf = pd.read_csv(res / "paired_bootstrap.csv")
    old = pf[~pf.family.str.startswith("ft_")].reset_index(drop=True)
    pd.testing.assert_frame_equal(old.drop(columns="p_holm"), pb.drop(columns="p_holm"), check_dtype=False)
    n = pf.groupby("family").size().to_dict()
    assert n == {**pb.groupby("family").size().to_dict(),
                 "ft_primary": 2, "ft_frozen": 4, "ft_pretrain": 2, "ft_order": 1}, n
    o = pf[pf.family == "ft_order"].iloc[0]
    assert o.budget_defaults == 10 and o.draws == 1
    run(env, "src/08_calibration.py", "--workers", "2", "--curve-budgets", "10,20")
    cal = pd.read_csv(res / "calibration_runs.csv")
    assert (cal.model == "ft").sum() == 4 + 4 + 1 + 1

    k = root / "k_finetune"
    (k / "input" / "seq-kernel").mkdir(parents=True)
    (k / "input" / "seq-kernel" / "sequences").symlink_to(root / "data" / "sequences")
    (k / "input" / "pre-kernel" / "embeddings").mkdir(parents=True)
    (k / "input" / "pre-kernel" / "embeddings" / "coles_random_pall").symlink_to(emb_root / "coles_random_pall")
    w = run_kernel("finetune", k, {"JOBS": repr([["--init", "coles_random_pall", "--budgets", "10",
                                                   "--draws", "1", *tiny]])})
    assert len(pd.read_csv(w / "results" / "ft_random_pall_random.csv")) == 1
    assert (w / "results" / "predictions" / "ft_random_pall_random_ft_b10_d0.parquet").exists()


def replications(root, rng):
    """Home Credit and Amex: build kernel, pretraining, grid, bootstrap and
    calibration under SEQCREDIT_DATASET, kept apart from the Alfa folders."""
    build = importlib.import_module("10_build_replication")
    keep, lengths = build.keep_last(np.array([0, 0, 0, 1, 2, 2]), 4, 2)
    assert keep.tolist() == [False, True, True, True, True, True] and lengths.tolist() == [2, 1, 2, 0]
    alfa_results = sorted(p.name for p in (root / "results").iterdir())
    for ds, fake, slices in (("homecredit", fake_home_credit, ["--min-len", "8", "--max-len", "64"]),
                             ("amex", fake_amex, ["--min-len", "3", "--max-len", "13"])):
        k = root / f"k_build_{ds}"
        fake(k / "input" / "comp", rng)
        w = run_kernel("replication", k, {"DATASET": repr(ds)})
        feats = pd.read_parquet(w / ds / "features" / f"train_{ds}.parquet")
        z = np.load(w / ds / "sequences" / f"train_{ds}.npz")
        assert len(feats) == 900 and (feats.app_id.to_numpy() == z["app_id"]).all() and (feats["product"] == 0).all()
        assert z["lengths"].sum() == len(z["cats"]) == len(z["nums"]) and z["lengths"].min() >= 1
        assert z["cats"].min() >= 1 and np.isfinite(z["nums"].astype(np.float32)).all() and bool(z["nums_ready"])
        if ds == "homecredit":
            raw = pd.read_csv(k / "input" / "comp" / "installments_payments.csv")
            app = pd.read_csv(k / "input" / "comp" / "application_train.csv")
            r = feats.iloc[5]
            t = raw[raw.SK_ID_CURR == r.app_id].sort_values("DAYS_INSTALMENT", kind="stable")
            assert r.inst_count == len(t) and np.isclose(r.inst_AMT_PAYMENT_mean, t.AMT_PAYMENT.mean())
            assert np.isclose(r.inst_days_late_max, (t.DAYS_ENTRY_PAYMENT - t.DAYS_INSTALMENT).max())
            assert (feats.app_id.to_numpy() == np.sort(app.SK_ID_CURR)).all()
            empty = (feats[["inst_count", "pos_count", "card_count"]].sum(axis=1) == 0).to_numpy()
            starts = np.r_[0, np.cumsum(z["lengths"])[:-1]]
            assert empty.sum() == 30 and (z["lengths"][empty] == 1).all() and (z["cats"][starts[empty], 0] == 4).all()
        else:
            raw = pd.read_csv(k / "input" / "comp" / "train_data.csv")
            lab = pd.read_csv(k / "input" / "comp" / "train_labels.csv").sort_values("customer_ID")
            r = feats.iloc[5]
            t = raw[raw.customer_ID == lab.customer_ID.iloc[5]].sort_values("S_2")
            assert r.flag == lab.target.iloc[5] and r.n_statements == len(t) == z["lengths"][5]
            assert np.isclose(r.P_0_mean, t.P_0.mean()) and r.D_63_last == ["CO", "CR"].index(t.D_63.iloc[-1])
        dsroot = root / f"r_{ds}"
        (dsroot / "data" / ds).mkdir(parents=True)
        for sub in ("features", "sequences"):
            (dsroot / "data" / ds / sub).symlink_to(w / ds / sub)
        env = {**os.environ, "SEQCREDIT_ROOT": str(dsroot), "SEQCREDIT_DATASET": ds}
        small = ["--steps", "30", "--batch", "32", "--hidden", "16", "--embed-batch", "256", *slices]
        run(env, "src/06_pretrain.py", "--split", "random", "--pool", "all", *small)
        run(env, "src/06_pretrain.py", "--split", "random", "--pool", "all", "--shuffle", *small)
        emb = dsroot / "data" / ds / "embeddings"
        run(env, "src/06_pretrain.py", "--split", "random", "--pool", "0", *small)
        run(env, "src/12_diagnostics.py", "--n-match", "64", "--group", "16", "--n-probe", "200")
        diag = dsroot / "results" / "replications" / ds / "diagnostics"
        au = json.loads((diag / "audit.json").read_text())
        assert au["all_passed"] and set(au["A4"]) == {"coles_random_p0", "coles_random_pall", "coles_random_pall_shuf"}, au
        assert au["A4"]["coles_random_p0"]["pool_size"] == 0 and (ds != "amex" or au["A3_fields_checked"] > 0)
        m = pd.read_csv(diag / "match.csv")
        assert len(m) == 3 and m.top1_among_16.between(0, 1).all() and (m.histories == 64).all()
        pr = pd.read_csv(diag / "probe.csv")
        assert set(pr.embedding) == {"coles_random_p0", "coles_random_pall", "coles_random_pall_shuf"} and (pr.r2 <= 1).all()
        shutil.rmtree(emb / "coles_random_p0")
        info = json.loads((emb / "coles_random_pall" / "run.json").read_text())
        from splits import make_splits
        sp = make_splits(feats.app_id.to_numpy(), feats.flag.to_numpy(), feats["product"].to_numpy(), "random", 42)
        assert set(np.load(emb / "coles_random_pall" / "pool_app_id.npy")) == set(feats.app_id.to_numpy()[sp["train"]])
        assert info["pool_size"] == len(sp["train"])
        grid = ["--split", "random", "--budgets", "10,20", "--draws", "2", "--trials", "2", "--max-rounds", "30",
                "--models", "lgbm,logreg,logreg_ll"]
        run(env, "src/02_run_baselines.py", *grid)
        for tag in ("coles_random_pall", "coles_random_pall_shuf"):
            run(env, "src/02_run_baselines.py", *grid, "--features-dir", str(emb / tag), "--tag", tag)
        res = dsroot / "results" / "replications" / ds
        assert len(pd.read_csv(res / "baselines_random.csv")) == 12
        run(env, "src/07_paired_bootstrap.py", "--n-boot", "30", "--workers", "2")
        pb = pd.read_csv(res / "paired_bootstrap.csv")
        assert set(pb.family) == {"primary", "same_head", "logloss", "order"}, pb.family.unique()
        run(env, "src/08_calibration.py", "--workers", "2", "--curve-budgets", "10,20")
        assert len(pd.read_csv(res / "calibration_runs.csv")) == 36
        assert not (dsroot / "results" / "paired_bootstrap.csv").exists()

        # kernel wrappers with DATASET set; an Alfa folder is attached too and must be ignored
        kp = root / f"k_pretrain_{ds}"
        (kp / "input" / "rep" / ds).mkdir(parents=True)        # rglob does not enter symlinked folders
        (kp / "input" / "rep" / ds / "sequences").symlink_to(w / ds / "sequences")
        (kp / "input" / "alfa-seq").mkdir(parents=True)
        (kp / "input" / "alfa-seq" / "sequences").symlink_to(root / "data" / "sequences")
        wp = run_kernel("pretrain", kp, {"DATASET": repr(ds), "ARGS": repr(["--pool", "50", "--steps", "3",
                        "--hidden", "16", *slices, "--tag", "coles_random_pall"])})
        e = pd.read_parquet(wp / "embeddings" / "coles_random_pall" / "embeddings.parquet")
        assert (e.app_id.to_numpy() == feats.app_id.to_numpy()).all()
        kg = root / f"k_grid_{ds}"
        (kg / "input" / "rep" / ds).mkdir(parents=True)
        (kg / "input" / "rep" / ds / "features").symlink_to(w / ds / "features")
        (kg / "input" / "alfa-feat").mkdir(parents=True)
        (kg / "input" / "alfa-feat" / "features").symlink_to(root / "data" / "features")
        (kg / "input" / "pre" / "embeddings").mkdir(parents=True)
        (kg / "input" / "pre" / "embeddings" / "coles_random_pall").symlink_to(wp / "embeddings" / "coles_random_pall")
        tiny = ["--split", "random", "--budgets", "10", "--draws", "1", "--trials", "1", "--max-rounds", "20"]
        wg = run_kernel("grid", kg, {"DATASET": repr(ds), "JOBS": repr([tiny, tiny + ["--features-dir",
                        f"data/{ds}/embeddings/coles_random_pall", "--tag", "coles_random_pall"]])})
        rg = wg / "results" / "replications" / ds
        assert len(pd.read_csv(rg / "baselines_random.csv")) == 2 and (rg / "grid_summary.csv").exists()
        assert pd.read_csv(rg / "baselines_random.csv").n_test.iloc[0] == len(sp["test"])
        kb = root / f"k_boot_{ds}"
        (kb / "input" / "g" / "results" / "replications" / ds).mkdir(parents=True)
        (kb / "input" / "g" / "results" / "replications" / ds / "predictions").symlink_to(rg / "predictions")
        (kb / "input" / "alfa-grid" / "results").mkdir(parents=True)
        (kb / "input" / "alfa-grid" / "results" / "predictions").symlink_to(root / "results" / "predictions")
        wb = run_kernel("bootstrap", kb, {"DATASET": repr(ds), "ARGS": repr(["--n-boot", "20", "--workers", "1"])})
        assert len(pd.read_csv(wb / "results" / "replications" / ds / "paired_bootstrap.csv")) == 4
        kd = root / f"k_diag_{ds}"
        (kd / "input" / "rep" / ds).mkdir(parents=True)
        for sub in ("features", "sequences"):
            (kd / "input" / "rep" / ds / sub).symlink_to(w / ds / sub)
        (kd / "input" / "alfa-seq").mkdir(parents=True)
        (kd / "input" / "alfa-seq" / "sequences").symlink_to(root / "data" / "sequences")
        for tag in ("coles_random_pall", "coles_random_pall_shuf"):
            (kd / "input" / tag / "embeddings").mkdir(parents=True)
            (kd / "input" / tag / "embeddings" / tag).symlink_to(emb / tag)
        (kd / "input" / "p0" / "embeddings").mkdir(parents=True)
        (kd / "input" / "p0" / "embeddings" / "coles_random_p0").symlink_to(wp / "embeddings" / "coles_random_pall")
        wd = run_kernel("diagnostics", kd, {"DATASET": repr(ds)})
        dd = wd / "results" / "replications" / ds / "diagnostics"
        assert json.loads((dd / "audit.json").read_text())["all_passed"] and len(pd.read_csv(dd / "match.csv")) == 3
    assert sorted(p.name for p in (root / "results").iterdir()) == alfa_results


if __name__ == "__main__":
    main()
