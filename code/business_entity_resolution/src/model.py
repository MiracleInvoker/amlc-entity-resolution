"""Metric, decision layer and LightGBM stages.

Run `python src/model.py` for the self-checks (metric example, DP vs brute force).
"""
import gc
import itertools

import numpy as np
import polars as pl
from numba import njit, prange


def f05(s_idx, y, pred, n_true, w=1.0, distractor=None, per=False):
    """Macro F0.5 over all S1 entities (the challenge metric).

    s_idx: S1 index per candidate pair; y: 1 if the pair is a true match;
    pred: bool per pair; n_true: true-match count per S1 (from GT, so matches
    missed by blocking still count as FN). With w != 1, FPs on distractor
    records (in no GT list) count w times: F_w, the test-regime proxy.
    """
    n = len(n_true)
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp = np.bincount(s_idx, weights=y & pred, minlength=n)
    fp = pred & ~y
    if distractor is not None and w != 1.0:
        fp = fp * np.where(distractor, w, 1.0)
    npred = tp + np.bincount(s_idx, weights=fp, minlength=n)
    den = 0.25 * n_true + npred
    f = np.where(den > 0, 1.25 * tp / np.maximum(den, 1e-12), 1.0)  # empty vs empty -> 1
    return f if per else float(f.mean())


@njit(parallel=True, cache=True)
def best_k(p, off, min_p=0.01, v0=1.0):
    """Per S1 group (p sorted desc inside [off[g], off[g+1])), the k maximising
    expected F0.5 when the top-k are predicted, treating candidates as
    independent Bernoullis (Poisson-binomial DP). k=0 scores v0 * P(no true match):
    v0 < 1 accounts for true matches that blocking missed (then empty scores 0, not 1)."""
    n_g = off.size - 1
    out = np.zeros(n_g, np.int32)
    for g in prange(n_g):
        a = off[g]
        n = 0
        while a + n < off[g + 1] and p[a + n] >= min_p:
            n += 1
        if n == 0:
            continue
        q = p[a:a + n]
        suf = np.zeros((n + 1, n + 1))  # suf[k, j] = P(j true among q[k:])
        suf[n, 0] = 1.0
        for k in range(n - 1, -1, -1):
            for j in range(n - k + 1):
                v = suf[k + 1, j] * (1.0 - q[k])
                if j > 0:
                    v += suf[k + 1, j - 1] * q[k]
                suf[k, j] = v
        best, bestk = v0 * suf[0, 0], 0
        pre = np.zeros(n + 1)  # pre[i] = P(i true among q[:k])
        pre[0] = 1.0
        for k in range(1, n + 1):
            for i in range(k, 0, -1):
                pre[i] = pre[i] * (1.0 - q[k - 1]) + pre[i - 1] * q[k - 1]
            pre[0] *= 1.0 - q[k - 1]
            e = 0.0
            for i in range(1, k + 1):
                for j in range(n - k + 1):
                    e += pre[i] * suf[k, j] * 1.25 * i / (0.25 * (i + j) + k)
            if e > best:
                best, bestk = e, k
        out[g] = bestk
    return out


PARAMS = {"objective": "binary", "learning_rate": 0.08, "num_leaves": 127, "min_data_in_leaf": 200,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
          "max_bin": 255, "num_threads": -1, "verbose": -1, "seed": 0}
# Monotone directions (--mono): similarity up, rank/gap/one-sided-evidence down. Number differences
# stay free (a small unmatched difference is the distractor signature, not "more similar").
MONO_UP = {"cos_N", "cos_A", "cos_C", "n_ratio", "n_tset", "core_tsort", "core_partial", "nosp_jw", "nosp_ratio",
           "skel_ratio", "skel_tset", "a_tset", "a_partial", "street_ratio", "street_tset", "nt_cov_s", "nt_cov_c",
           "at_cov_s", "at_cov_c", "nt_idf_common", "at_idf_common", "num_n_inter", "num_first_in_c", "numseq_ratio",
           "lg_equal", "num_first_eq", "n_tset_inf", "a_tset_inf", "a_ratio_inf", "p1"}
MONO_DOWN = {"rk_N", "rk_A", "rk_C", "rev_rank", "rev_gap", "gap_C", "nt_maxidf_s_only", "nt_maxidf_c_only",
             "at_maxidf_s_only", "at_maxidf_c_only", "lg_conflict"}


def params(feats, mono=False, extra=""):
    """PARAMS with optional monotone constraints and 'k=v,...' overrides."""
    out = dict(PARAMS)
    if mono:
        out |= {"monotone_constraints": [1 if f in MONO_UP else -1 if f in MONO_DOWN else 0 for f in feats],
                "monotone_constraints_method": "intermediate"}
    for kv in filter(None, extra.split(",")):
        k, v = kv.split("=")
        out[k] = float(v) if "." in v else int(v)
    return out


NON_FEATS = {"s", "c", "y", "distractor", "fold", "gs", "n_true", "country", "id", "p"}


def weights(df, w):
    """Prior-shift correction: test has ~w x more distractor records per S1."""
    return np.where((df["y"].to_numpy() == 0) & (df["distractor"].to_numpy() == 1), w, 1.0)


def fit_oof(df, feats, w, rounds=4000, models_dir=None, tag="s1", X=None, full=True, prm=None, lowmem=False, resume=False):
    """5-fold LightGBM (folds fixed by S1 id); returns OOF probabilities.
    lowmem: bin X once and train on row subsets (no per-fold copies of X; bins from all rows)."""
    import lightgbm as lgb
    prm = prm or PARAMS
    X = df.select(feats).to_numpy().astype(np.float32) if X is None else X
    y = df["y"].to_numpy()
    wt = weights(df, w)
    fold = df["fold"].to_numpy()
    oof = np.zeros(len(y))
    iters = []
    ds = lgb.Dataset(X, y, weight=wt, feature_name=feats, free_raw_data=False, params=prm).construct() if lowmem else None
    for k in np.unique(fold):
        tr, va = fold != k, fold == k
        saved = models_dir / f"{tag}_fold{k}.txt" if models_dir else None
        if resume and saved and saved.exists():   # a crashed run's fold model: OOF from it, no retraining
            b = lgb.Booster(model_file=str(saved))
            oof[va] = b.predict(X[va])
            iters.append(b.num_trees())
            print(f"  fold {k}: {b.num_trees()} it (resumed)", flush=True)
            continue
        if lowmem:
            dtr, dva = ds.subset(np.flatnonzero(tr)), ds.subset(np.flatnonzero(va))
        else:
            dtr, dva = lgb.Dataset(X[tr], y[tr], weight=wt[tr], feature_name=feats), lgb.Dataset(X[va], y[va], weight=wt[va])
        b = lgb.train(prm, dtr, rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
        oof[va] = b.predict(X[va], num_iteration=b.best_iteration)
        iters.append(b.best_iteration)
        print(f"  fold {k}: {b.best_iteration} it", flush=True)
        if models_dir:
            b.save_model(str(models_dir / f"{tag}_fold{k}.txt"), num_iteration=b.best_iteration)
        del b, dtr, dva   # this fold's row subsets would otherwise stay alive through the next fit
        gc.collect()
    if models_dir and full and not (resume and (models_dir / f"{tag}_full.txt").exists()):   # one model on all rows for test
        n = int(np.mean(iters) * 1.15)
        lgb.train(prm, ds if lowmem else lgb.Dataset(X, y, weight=wt, feature_name=feats), n) \
            .save_model(str(models_dir / f"{tag}_full.txt"))
        print(f"  full model: {n} it", flush=True)
    return oof


CTX = ["p1", "p1_rank", "p1_max_other", "p1_second", "p1_sum", "p1_cnt50", "p1_n"]


def context(gs, p):
    """Within-S1 context of stage-1 probabilities (stage-2 inputs), row-aligned."""
    d = pl.DataFrame({"gs": gs, "p1": p.astype(np.float32)}).with_row_index("i")
    d = d.with_columns(p1_rank=pl.col("p1").rank("ordinal", descending=True).over("gs").cast(pl.Float32),
                       p1_max=pl.col("p1").max().over("gs"),
                       p1_sum=pl.col("p1").sum().over("gs"),
                       p1_cnt50=(pl.col("p1") > 0.5).sum().over("gs").cast(pl.Float32),
                       p1_n=pl.len().over("gs").cast(pl.Float32))
    second = d.filter(pl.col("p1_rank") == 2).select("gs", p1_second="p1")
    d = d.join(second, on="gs", how="left").sort("i").with_columns(pl.col("p1_second").fill_null(0.0))
    d = d.with_columns(p1_max_other=pl.when(pl.col("p1_rank") == 1).then(pl.col("p1_second"))
                       .otherwise(pl.col("p1_max")))
    return d.select(CTX)


COMP = ["comp_max_other", "comp_margin", "comp_rank", "comp_n50_other", "comp_n"]


def competition(k, c, p):
    """How each record's *other* S1 candidates score (row-aligned stage-2 inputs).

    k: country code, c: record index (unique within country), p: stage-1 probability.
    A record belongs to at most one S1, so a strong rival claim lowers this pair's odds.
    """
    d = pl.DataFrame({"k": k, "c": c, "p": np.asarray(p, np.float32)}).with_row_index("i")
    g = ["k", "c"]
    d = d.with_columns(r=pl.col("p").rank("ordinal", descending=True).over(g), mx=pl.col("p").max().over(g),
                       n=pl.len().over(g), n50=(pl.col("p") > 0.5).sum().over(g))
    d = d.join(d.filter(pl.col("r") == 2).select(*g, sec="p"), on=g, how="left").sort("i")
    other = pl.when(pl.col("r") == 1).then(pl.col("sec")).otherwise(pl.col("mx"))
    return d.select(comp_max_other=other, comp_margin=pl.col("p") - other,
                    comp_rank=pl.col("r").cast(pl.Float32),
                    comp_n50_other=(pl.col("n50") - (pl.col("p") > 0.5)).cast(pl.Float32),
                    comp_n=pl.col("n").cast(pl.Float32))


def decide(df, p, rule, t=0.5, v0=1.0):
    """Predicted mask per pair. rule: 'thr' (p >= t) or 'dp' (expected-F0.5 top-k)."""
    if rule == "thr":
        return p >= t
    o = np.lexsort((-p, df["gs"].to_numpy()))
    gs = df["gs"].to_numpy()[o]
    off = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1], True])
    k = best_k(p[o], off.astype(np.int64), 0.01, v0)
    rank = np.arange(len(o)) - np.repeat(off[:-1], np.diff(off))
    pred = np.zeros(len(p), bool)
    pred[o] = rank < np.repeat(k, np.diff(off))
    return pred


def score(df, pred, n_true, w, groups=None, core=None):
    """(F0.5, F_w) overall, per-group F_w when `groups` (label per S1) is given, and
    F_w on the fixed `core` S1 subset (bool per S1) so different samples compare."""
    gs = df["gs"].to_numpy()
    y = df["y"].to_numpy()
    f = f05(gs, y, pred, n_true, per=True)
    fw = f05(gs, y, pred, n_true, w, df["distractor"].to_numpy(), per=True)
    out = f"F0.5 {f.mean():.4f}  F_w {fw.mean():.4f}"
    if groups is not None:
        out += "  | " + " ".join(f"{g}:{fw[groups == g].mean():.4f}" for g in np.unique(groups))
    if core is not None and not core.all():
        out += f"  | core5% F_w {fw[core].mean():.4f}"
    return out


def _expected_f(q, chosen):
    """Brute-force E[F0.5] of predicting `chosen` (bool mask) over all outcomes."""
    e = 0.0
    for ys in itertools.product((0, 1), repeat=len(q)):
        ys = np.array(ys, bool)
        pr = np.prod(np.where(ys, q, 1 - q))
        tp, t, k = (ys & chosen).sum(), ys.sum(), chosen.sum()
        e += pr * (1.0 if t == 0 and k == 0 else 1.25 * tp / (0.25 * t + k))
    return e


if __name__ == "__main__":
    # metric: problem-statement example (P=2/3, R=1 -> 0.714) + singleton rules
    s = np.array([0, 0, 0])
    assert abs(f05(s, [1, 0, 1], [1, 1, 1], np.array([2])) - 0.714285) < 1e-5
    assert f05(np.array([0]), [0], [False], np.array([0])) == 1.0  # singleton, empty
    assert f05(np.array([0]), [0], [True], np.array([0])) == 0.0   # singleton, merged
    assert f05(np.array([0]), [1], [False], np.array([1])) == 0.0  # missed only match
    # F_w: one distractor FP weighted 2 -> 1.25*1/(0.25+1+2)
    assert abs(f05(np.array([0, 0]), [1, 0], [1, 1], np.array([1]), 2.0, np.array([0, 1]))
               - 1.25 / 3.25) < 1e-9
    # competition: record 7 is claimed by S1 pairs with p .9 and .6; record 8 has one claim
    cf = competition(np.array([0, 0, 0]), np.array([7, 7, 8]), np.array([0.9, 0.6, 0.4])).to_dicts()
    assert abs(cf[0]["comp_max_other"] - 0.6) < 1e-6 and abs(cf[1]["comp_max_other"] - 0.9) < 1e-6
    assert cf[0]["comp_rank"] == 1 and cf[1]["comp_rank"] == 2 and cf[1]["comp_n50_other"] == 1
    assert cf[2]["comp_max_other"] is None and cf[2]["comp_n"] == 1
    # DP: best top-k value equals brute-force optimum over all 2^n subsets
    rng = np.random.default_rng(0)
    for _ in range(300):
        q = np.sort(rng.random(rng.integers(1, 7)) ** rng.choice([0.3, 1, 3]))[::-1]
        k = best_k(q, np.array([0, len(q)]), 0.0)[0]
        dp = _expected_f(q, np.arange(len(q)) < k)
        bf = max(_expected_f(q, np.array(m, bool))
                 for m in itertools.product((0, 1), repeat=len(q)))
        assert abs(dp - bf) < 1e-9, (q, k, dp, bf)
    print("model.py self-check OK")
