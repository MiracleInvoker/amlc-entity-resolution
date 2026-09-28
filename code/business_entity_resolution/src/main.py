"""End-to-end CLI: prep -> block -> feats -> train -> predict.

  uv run python src/main.py prep  --split train
  uv run python src/main.py all
Each step writes parquet under --work and is skipped if its output exists (--force to redo).
"""
import argparse
import functools
import gc
import re
import time
from pathlib import Path

import numpy as np
import polars as pl

import model as M
from candidates import K, apply_token_map, block, learn_token_map, normalize, read_tsv, seg_vocab, segment_glued
from features import CONS, CONS_T, Featurizer, consensus

ROOT = Path(__file__).resolve().parents[3]


def countries(a, split):
    ccs = sorted(p.stem[3:] for p in (a.work / split).glob("r1_*.parquet"))
    return [c for c in ccs if c in a.countries.split(",")] if getattr(a, "countries", "") else ccs


def queries(r1, frac):
    """Deterministic S1 sample (digits independent of the fold digit)."""
    if frac >= 1:
        return np.arange(r1.height)
    keep = r1.select((s1_num(pl.col("id")) // 50 % 1000) < int(frac * 1000)).to_series()
    return np.flatnonzero(keep.to_numpy())


def gt_idx(a, cc, r1, r23):
    """Train GT as (s, c) row indices of this country's r1 / r23 tables."""
    gt = pl.read_parquet(a.work / "train" / "gt.parquet")
    return (gt.join(r1.select(s1="id", s=pl.int_range(pl.len(), dtype=pl.UInt32)), on="s1")
            .join(r23.select(c_id="id", c2=pl.int_range(pl.len(), dtype=pl.UInt32)), left_on="c", right_on="c_id")
            .select("s", c="c2"))


def recall_report(a, cc, cand, r1, r23, q):
    g = gt_idx(a, cc, r1, r23).filter(pl.col("s").is_in(pl.Series(q, dtype=pl.UInt32)))
    chain = r1.group_by("core").len("chain")
    tenant = r1.group_by("addr_n").len("tenant")
    s_info = r1.with_row_index("s").join(chain, on="core").join(tenant, on="addr_n").select("s", "chain", "tenant")
    c_info = r23.with_row_index("c").select("c", "f_indic", "f_empty_addr")
    h = (g.join(cand, on=["s", "c"], how="left")
         .join(s_info.with_columns(pl.col("s").cast(pl.UInt32)), on="s")
         .join(c_info.with_columns(pl.col("c").cast(pl.UInt32)), on="c")
         .with_columns(found=pl.col("cos_C").is_not_null(),
                       head=(pl.col("rk_N") <= 10) | (pl.col("rk_A") <= 10) | (pl.col("rk_C") <= 16)
                       | pl.col("rev_rank").is_not_null()))
    def agg(d):
        return d.select(n=pl.len(), recall=pl.col("found").mean(), at_2_3k=pl.col("head").fill_null(False).mean(),
                        **{f"by_{v}": pl.col(f"rk_{v}").is_not_null().mean() for v in "NACK"},
                        by_R=pl.col("rev_rank").is_not_null().mean())
    rows = [agg(h).with_columns(stratum=pl.lit("ALL"))]
    for name, f in [("chain>=5", pl.col("chain") >= 5), ("tenant>=3", pl.col("tenant") >= 3),
                    ("indic_c", pl.col("f_indic")), ("empty_addr_c", pl.col("f_empty_addr"))]:
        rows.append(agg(h.filter(f)).with_columns(stratum=pl.lit(name)))
    print(f"[recall] {cc}: {cand.height / len(q):.1f} cand/S1\n", pl.concat(rows), flush=True)


def pins(a, cc):
    """--pin <dir>: the candidate selection of a reference run, <dir>/<country>.parquet with (s, c, keep), listing the
    S1 records whose reference candidates differ from the deterministic ones. For these records blocking also retains
    the keep=True pairs (beyond the cap), and the stage-0 filter returns exactly the keep=True pairs."""
    f = Path(a.pin) / f"{cc}.parquet" if a.pin else None
    return pl.read_parquet(f).with_columns(pl.col("s", "c").cast(pl.UInt32)) if f is not None and f.exists() else None


def block_step(a, split):
    for cc in countries(a, split):
        out = a.work / split / f"cand_{cc}.parquet"
        if out.exists() and not a.force:
            continue
        t = time.time()
        cols = ["id", "core", "nosp", "skel", "addr_n", "numw", "nums"]   # only what blocking needs (RAM)
        r1 = pl.read_parquet(a.work / split / f"r1_{cc}.parquet", columns=cols)
        r23 = pl.read_parquet(a.work / split / f"r23_{cc}.parquet", columns=cols + ["f_indic", "f_empty_addr"])
        q = queries(r1, a.sample if split == "train" else 1.0)
        print(f"[block] {split} {cc}: {len(q)} queries vs {r23.height} records", flush=True)
        pin = pins(a, cc)
        cand = block(r1, r23, q, a.threads, cap=a.cap, extras=a.extras, pairs=a.pairs, keys2=a.keys2, reva=a.revA,
                     force=pin.filter(pl.col("keep")).select("s", "c") if pin is not None else None)
        pl.DataFrame({"s": q.astype(np.uint32)}).write_parquet(a.work / split / f"qry_{cc}.parquet")
        cand.write_parquet(out)
        print(f"[block] {split} {cc} done {time.time() - t:.0f}s, {cand.height} pairs", flush=True)
        if split == "train":
            recall_report(a, cc, cand, r1, r23, q)
        del r1, r23, cand
        gc.collect()


S0 = ["rk_N", "rk_A", "rk_C", "cos_N", "cos_A", "cos_C", "rev_rank", "rev_gap", "n_s", "rk_c_s", "gap_c", "gap_n",
      "gap_a", "key"]
S0_PRM = {"objective": "binary", "learning_rate": 0.1, "num_leaves": 63, "min_data_in_leaf": 200, "feature_fraction": 0.9,
          "verbose": -1, "num_threads": -1, "seed": 0}


def s0_inputs(cand):
    """Stage-0 inputs: blocking scores only, plus the S1's cosine context (NaN = view did not retrieve the pair)."""
    return cand.with_columns(
        n_s=pl.len().over("s").cast(pl.Float32),
        rk_c_s=pl.col("cos_C").rank("ordinal", descending=True).over("s").cast(pl.Float32),
        gap_c=pl.col("cos_C").max().over("s") - pl.col("cos_C"),
        gap_n=pl.col("cos_N").max().over("s") - pl.col("cos_N"),
        gap_a=pl.col("cos_A").max().over("s") - pl.col("cos_A"),
        key=pl.col("rk_K").is_not_null().cast(pl.Float32)).select([pl.col(f).cast(pl.Float32) for f in S0]).to_numpy()


def filter_step(a, split):
    """Stage 0 of candidate generation (--filter t): a small LightGBM on blocking scores alone drops candidates with
    p0 < t (5% sample: 51 -> 12 candidates per S1 at t = 3e-4, 99.94% of true candidates kept). Fold models are fit on
    train S1s with --s0-frac of the digit rule; a train candidate is scored by the model of its S1's fold (out of
    fold), a test candidate by the mean of the fold models. The unfiltered file stays as cand_<cc>_full.parquet."""
    import lightgbm as lgb
    mdir = a.work / "models"
    mdir.mkdir(exist_ok=True)
    folds = [mdir / f"s0_fold{k}.txt" for k in range(5)]
    if not all(f.exists() for f in folds):   # fit on train candidates (both countries pooled)
        Xs, ys, fs = [], [], []
        for cc in countries(a, "train"):
            d = a.work / "train"
            src = d / f"cand_{cc}_full.parquet" if (d / f"cand_{cc}_full.parquet").exists() else d / f"cand_{cc}.parquet"
            r1 = pl.read_parquet(d / f"r1_{cc}.parquet", columns=["id"])
            cand = pl.read_parquet(src).with_row_index("i")
            num = r1.select(s1_num(pl.col("id"))).to_series().to_numpy()
            keep = ((num // 50 % 1000) < int(a.s0_frac * 1000))[cand["s"].to_numpy()]
            cand = cand.filter(pl.Series(keep))
            g = gt_idx(a, cc, r1, pl.read_parquet(d / f"r23_{cc}.parquet", columns=["id"]))
            y = cand.join(g.with_columns(y=pl.lit(1, pl.UInt8)), on=["s", "c"], how="left").sort("i")["y"].fill_null(0)
            Xs.append(s0_inputs(cand.drop("i")))
            ys.append(y.to_numpy())
            fs.append((num % 5)[cand["s"].to_numpy()])
        X, y, fold = np.vstack(Xs), np.concatenate(ys), np.concatenate(fs)
        for k in range(5):
            lgb.train(S0_PRM, lgb.Dataset(X[fold != k], y[fold != k], feature_name=S0), 300).save_model(str(folds[k]))
        print(f"[filter] stage 0 fit on {len(y)} train candidates ({y.mean():.4f} true)", flush=True)
    bs = [lgb.Booster(model_file=str(f)) for f in folds]
    for cc in countries(a, split):
        d = a.work / split
        full = d / f"cand_{cc}_full.parquet"
        if not full.exists():
            (d / f"cand_{cc}.parquet").rename(full)
        cand = pl.read_parquet(full)
        X = s0_inputs(cand)
        if split == "train":   # out of fold: each S1's candidates scored by the model that did not see its fold
            num = pl.read_parquet(d / f"r1_{cc}.parquet", columns=["id"]).select(s1_num(pl.col("id"))).to_series().to_numpy()
            fold = (num % 5)[cand["s"].to_numpy()]
            p0 = np.zeros(len(fold))
            for k in range(5):
                p0[fold == k] = bs[k].predict(X[fold == k])
        else:
            p0 = np.mean([b.predict(X) for b in bs], axis=0)
        keep = p0 >= a.filter
        pin = pins(a, cc)
        if pin is not None:   # pinned records: exactly the reference run's candidate list
            f = cand.select("s", "c").join(pin, on=["s", "c"], how="left", maintain_order="left")["keep"].fill_null(False)
            pinned = cand.select("s").join(pin.select("s").unique().with_columns(p=pl.lit(True)), on="s", how="left",
                                           maintain_order="left")["p"].fill_null(False).to_numpy()
            keep = np.where(pinned, f.to_numpy(), keep)
        out = cand.filter(pl.Series(keep))
        out.write_parquet(d / f"cand_{cc}.parquet")
        n_s = pl.read_parquet(d / f"qry_{cc}.parquet").height
        print(f"[filter] {split} {cc}: {cand.height / n_s:.1f} -> {out.height / n_s:.1f} candidates per S1 (p0 >= {a.filter})", flush=True)
        if split == "train":
            recall_report(a, cc, out, pl.read_parquet(d / f"r1_{cc}.parquet"), pl.read_parquet(d / f"r23_{cc}.parquet"),
                          pl.read_parquet(d / f"qry_{cc}.parquet")["s"].to_numpy())


def feats_step(a, split):
    """Pair features in parts of <= --chunk pairs; train parts carry y + distractor flag."""
    for cc in countries(a, split):
        d = a.work / split
        if (d / f"done_feats_{cc}").exists() and not a.force:
            continue
        t = time.time()
        r1 = pl.read_parquet(d / f"r1_{cc}.parquet")
        r23 = pl.read_parquet(d / f"r23_{cc}.parquet")
        cand = pl.read_parquet(d / f"cand_{cc}.parquet").sort(["s", "c"])
        coin = pl.read_parquet(a.work / "coin_vocab.parquet")["w"] if a.synth else None
        fz = Featurizer(r1, r23, extras=a.extras, inf=a.inf, numsig=a.numsig, gap2=a.gap2, inf2=a.inf2, coin=coin, addr2=a.addr2,
                        legalraw=a.legalraw)
        s_ids = pl.read_parquet(d / f"qry_{cc}.parquet")["s"]
        info = pl.DataFrame({"s": s_ids, "id": r1["id"][s_ids.to_numpy()]})
        if split == "train":
            g = gt_idx(a, cc, r1, r23)
            cand = cand.join(g.with_columns(y=pl.lit(1, pl.UInt8)), on=["s", "c"], how="left") \
                .with_columns(pl.col("y").fill_null(0))
            in_gt = pl.Series(np.zeros(r23.height, bool)).scatter(g["c"].to_numpy(), True)
            cand = cand.with_columns(distractor=in_gt.not_().gather(cand["c"].to_numpy()).cast(pl.UInt8))
            n_true = g.group_by("s").len("n_true").with_columns(pl.col("n_true").cast(pl.Int32))
            info = info.join(n_true, on="s", how="left").with_columns(pl.col("n_true").fill_null(0))
        info.with_columns(fold=(s1_num(pl.col("id")) % 5).cast(pl.Int8), country=pl.lit(cc)) \
            .write_parquet(d / f"sinfo_{cc}.parquet")
        for f in d.glob(f"feat_{cc}_*.parquet"):
            f.unlink()
        for i, lo in enumerate(range(0, cand.height, a.chunk)):
            part = cand[lo:lo + a.chunk]
            f = fz(part)
            if split == "train":
                f = f.with_columns(part.select("y", "distractor"))
            f.write_parquet(d / f"feat_{cc}_{i:03d}.parquet")
        (d / f"done_feats_{cc}").touch()
        print(f"[feats] {split} {cc}: {cand.height} pairs {time.time() - t:.0f}s", flush=True)
        del r1, r23, cand, fz
        gc.collect()


def cc_name(cc):
    return re.sub(r"\W", "_", cc)


def s1_num(ids: pl.Expr) -> pl.Expr:
    """Deterministic integer from an entity id ('S1-925783039' -> 925783039)."""
    return ids.str.extract(r"(\d+)$").cast(pl.Int64)


def prep(a, split):
    out = a.work / split
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done_prep").exists() and not a.force:
        return
    for src in (1, 2, 3):
        t = time.time()
        normalize(read_tsv(a.data / split / f"{split}_source{src}.tsv"), src, a.leet, a.webfix, a.fradmin, a.dba, a.conn, a.frac, a.fr2,
                  a.legalraw) \
            .write_parquet(out / f"src{src}.parquet")
        gc.collect()
        print(f"[prep] {split} src{src} {time.time() - t:.0f}s", flush=True)
    if split == "train" and a.dba:   # generator coinage words: DBA prefixes never used in S1 names
        s1w = pl.read_parquet(out / "src1.parquet", columns=["name_n"]).select(w=pl.col("name_n").str.split(" ")).explode("w", empty_as_null=True).unique()
        pre = pl.concat([pl.read_parquet(out / f"src{k}.parquet", columns=["dba_pre"]) for k in (2, 3)]) \
            .select(w=pl.col("dba_pre").str.split(" ")).explode("w", empty_as_null=True).filter(pl.col("w").str.len_chars() >= 4)
        coin = pre.group_by("w").len().filter(pl.col("len") >= 2).join(s1w, on="w", how="anti")
        coin.write_parquet(a.work / "coin_vocab.parquet")
        print(f"[prep] coinage vocab: {coin.height} words, e.g. {coin.sort('len', descending=True).head(8)['w'].to_list()}", flush=True)
    if split == "train":   # Indic->Latin token map, mined on the artifact pool only
        gt = read_tsv(a.data / split / "train_ground_truth.tsv").select(
            s1="source1_entity_id", c=pl.col("matched_entity_ids").str.split(",")).explode("c", empty_as_null=True)
        gt = gt.filter((s1_num(pl.col("s1")) // 5 % 10) < 3)
        cols = ["id", "name_n", "f_indic"]
        m = learn_token_map(pl.read_parquet(out / "src1.parquet", columns=cols),
                            pl.concat([pl.read_parquet(out / f"src{s}.parquet", columns=cols) for s in (2, 3)]), gt)
        m.write_parquet(a.work / "token_map.parquet")
        print(f"[prep] token map: {m.height} entries, e.g. {m.sample(min(8, m.height), seed=0).rows()}", flush=True)
    m = pl.read_parquet(a.work / "token_map.parquet")
    for src in (1, 2, 3):
        apply_token_map(pl.read_parquet(out / f"src{src}.parquet"), m).write_parquet(out / f"src{src}.parquet")
    if a.seg:   # glued names -> vocabulary words (vocabulary = this split's name tokens, label-free)
        t = time.time()
        cost = seg_vocab(pl.concat([pl.read_parquet(out / f"src{s}.parquet", columns=["name_n"]) for s in (1, 2, 3)])["name_n"])
        for src in (1, 2, 3):
            segment_glued(pl.read_parquet(out / f"src{src}.parquet"), cost).write_parquet(out / f"src{src}.parquet")
        print(f"[prep] {split} glued-name segmentation ({len(cost)} words) {time.time() - t:.0f}s", flush=True)
    countries = pl.read_parquet(out / "src1.parquet", columns=["country"])["country"].unique().to_list()
    for cc in countries:
        f = pl.col("country") == cc
        pl.scan_parquet(out / "src1.parquet").filter(f).collect().write_parquet(out / f"r1_{cc_name(cc)}.parquet")
        pl.concat([pl.scan_parquet(out / f"src{s}.parquet").filter(f) for s in (2, 3)]).collect() \
            .write_parquet(out / f"r23_{cc_name(cc)}.parquet")
    if split == "train":
        gt = read_tsv(a.data / split / "train_ground_truth.tsv")
        gt.select(pl.col("source1_entity_id").alias("s1"),
                  pl.col("matched_entity_ids").str.split(",").alias("c")) \
            .explode("c", empty_as_null=True).filter(pl.col("c") != "").write_parquet(out / "gt.parquet")
    (out / "done_prep").touch()


SRC = ["src" + n[4:] for n in M.COMP]   # rival-claim stats reused within (S1, source): best S2 / S3 copy


def cons_rows(a, split, rows, p, tokens=False):
    """Consensus features aligned with `rows` (country, s, c): number sets (CONS), plus name and
    address token sets (CONS_T) when `tokens`."""
    cols = [None] + (["core", "addr_n"] if tokens else [])
    out = np.full((rows.height, 3 * len(cols)), np.nan, np.float32)
    for cc in rows["country"].unique().to_list():
        idx = np.flatnonzero((rows["country"] == cc).to_numpy())
        r1 = pl.read_parquet(a.work / split / f"r1_{cc}.parquet", columns=["nums", "addr_n", "core"])
        r23 = pl.read_parquet(a.work / split / f"r23_{cc}.parquet", columns=["nums", "addr_n", "core"])
        s, c = rows["s"].to_numpy()[idx], rows["c"].to_numpy()[idx]
        for j, col in enumerate(cols):
            out[idx, 3 * j:3 * j + 3] = consensus(r1, r23, s, c, p[idx], col=col)
    return pl.DataFrame(out, schema=CONS + (CONS_T if tokens else []))


C2C = ["c2c_name", "c2c_addr", "c2c_p"]


def c2c_rows(a, split, rows, p):
    """Candidate-to-candidate: similarity of c to the S1's most probable *other* candidate and that
    candidate's p. Copies agree with each other even where S1 itself is noisy (no p gate)."""
    from rapidfuzz import fuzz
    from rapidfuzz.process import cpdist
    out = np.full((rows.height, 3), np.nan, np.float32)
    for cc in rows["country"].unique().to_list():
        idx = np.flatnonzero((rows["country"] == cc).to_numpy())
        r23 = pl.read_parquet(a.work / split / f"r23_{cc}.parquet", columns=["core", "addr_n"])
        d = pl.DataFrame({"s": rows["s"].to_numpy()[idx], "c": rows["c"].to_numpy()[idx],
                          "p": np.asarray(p, np.float32)[idx]}).with_row_index("i")
        d = d.with_columns(r=pl.col("p").rank("ordinal", descending=True).over("s"))
        d = (d.join(d.filter(pl.col("r") == 1).select("s", c1="c", q1="p"), on="s", how="left")
             .join(d.filter(pl.col("r") == 2).select("s", c2="c", q2="p"), on="s", how="left").sort("i")
             .with_columns(ac=pl.when(pl.col("r") == 1).then(pl.col("c2")).otherwise(pl.col("c1")),
                           aq=pl.when(pl.col("r") == 1).then(pl.col("q2")).otherwise(pl.col("q1"))))
        has = d["ac"].is_not_null().to_numpy()
        ci, ai = d["c"].to_numpy()[has].astype(np.int64), d["ac"].to_numpy()[has].astype(np.int64)
        res = np.full((len(idx), 3), np.nan, np.float32)
        for j, col in enumerate(("core", "addr_n")):
            res[has, j] = cpdist(r23[col].gather(ci).to_list(), r23[col].gather(ai).to_list(),
                                 scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32) / 100
        res[has, 2] = d["aq"].to_numpy()[has]
        out[idx] = res
    return pl.DataFrame(out, schema=C2C)


def load_split(a, split):
    """Feature rows of the model S1 set + per-S1 info; gs = global S1 index.

    Train: drops the artifact pool (it mined the token map) and keeps the
    `--train-frac` sample of S1 (same digit rule as `--sample`); rows are filtered
    while scanning, so full-train blocking (every S1 a query) stays loadable."""
    d = a.work / split
    ccs = countries(a, split)
    info = pl.concat([pl.read_parquet(d / f"sinfo_{cc}.parquet") for cc in ccs], how="diagonal")
    if split == "train":
        num = s1_num(pl.col("id"))
        info = info.filter((num // 5 % 10 >= 3) & ((num // 50 % 1000 - int(a.train_off * 1000)) % 1000 < int(a.train_frac * 1000)))
    info = info.with_row_index("gs")
    df = pl.concat([pl.scan_parquet(sorted(d.glob(f"feat_{cc}_*.parquet")))
                    .filter(pl.col("s").is_in(info.filter(pl.col("country") == cc)["s"].implode()))
                    .collect().with_columns(country=pl.lit(cc)) for cc in ccs], how="diagonal")
    df = df.join(info.select("country", "s", "gs", "fold"), on=["country", "s"])
    if getattr(a, "extra_feats", ""):   # extra per-pair feature columns keyed (country, s, c), e.g. a text-model score
        df = df.join(pl.read_parquet(a.extra_feats), on=["country", "s", "c"], how="left")
    return df, info


@functools.lru_cache(maxsize=4)
def extra_rows(path, cc):
    return pl.read_parquet(path).filter(pl.col("country") == cc).drop("country")


def read_feats(a, cc, f, cols):
    """Columns of one feature part; --extra-feats columns (e.g. the cross-encoder score) joined on (s, c)."""
    ex = [c for c in cols if a.extra_feats and c not in ("s", "c") and c in extra_rows(a.extra_feats, cc).columns]
    x = pl.read_parquet(f, columns=[c for c in dict.fromkeys(["s", "c", *cols]) if c not in ex])
    if ex:
        x = x.join(extra_rows(a.extra_feats, cc).select("s", "c", *ex), on=["s", "c"], how="left", maintain_order="left")
    return x.select(cols)


def ce_step(a):
    """Cross-encoder I/O around a GPU run of src/ce.py (see the README).
    Export (no --ce-scores): every candidate pair of both splits -> <work>/ce_pairs.parquet (split, country, s, c, grp, y;
    grp 0/1 = the artifact-pool halves, the two cross-encoders' training data; 2 = train model pool; 3 = test) and
    <work>/ce_rows.parquet (r1/r23 sizes and first ids per split and country, asserted by the notebook).
    Import (--ce-scores <npy>, float16 logits in export order): <work>/{train,test}/ce.parquet for --extra-feats."""
    out = a.work / "ce_pairs.parquet"
    if a.ce_texts:
        return ce_texts(a, out)
    if a.ce_merge:   # scores of the part files -> one score per export row
        d = Path(a.ce_merge)
        n = pl.scan_parquet(out).select(pl.len()).collect().item()
        ce = np.full(n, np.nan, np.float32)
        for f in sorted(d.glob("part_*.parquet")):
            i = pl.read_parquet(f, columns=["i"])["i"].to_numpy()
            ce[i] = np.load(d / f"scores_{f.stem[5:]}.npy").astype(np.float32)
        assert not np.isnan(ce).any(), int(np.isnan(ce).sum())
        np.save(d / "ce_merged.npy", ce.astype(np.float16))
        print(f"[ce] merged {n} scores -> {d / 'ce_merged.npy'}", flush=True)
        return
    if not a.ce_scores:
        pairs, rows = [], []
        for split in ("train", "test"):
            d = a.work / split
            for cc in countries(a, split):
                num = s1_num(pl.col("id"))
                grp = pl.when(num // 5 % 10 < 3).then(num // 50 % 2).otherwise(2) if split == "train" else pl.lit(3)
                info = pl.read_parquet(d / f"sinfo_{cc}.parquet").select("s", grp=grp.cast(pl.UInt8))
                p = pl.scan_parquet(sorted(d.glob(f"feat_{cc}_*.parquet"))) \
                    .select("s", "c", y=pl.col("y").cast(pl.Int8) if split == "train" else pl.lit(-1, pl.Int8)).collect()
                pairs.append(p.join(info, on="s", how="left", maintain_order="left")
                             .select(split=pl.lit(split), country=pl.lit(cc), s="s", c="c", grp="grp", y="y"))
                r1, r23 = (pl.read_parquet(d / f"{t}_{cc}.parquet", columns=["id"])["id"] for t in ("r1", "r23"))
                rows.append({"split": split, "country": cc, "n1": len(r1), "n23": len(r23), "id1": r1[0], "id23": r23[0]})
        pairs = pl.concat(pairs)
        assert pairs["grp"].null_count() == 0
        pairs.write_parquet(out, compression_level=9)
        pl.DataFrame(rows).write_parquet(a.work / "ce_rows.parquet")
        print("[ce] export", out, pairs.group_by("split", "grp").len().sort("split", "grp"), flush=True)
        return
    pairs = pl.read_parquet(out, columns=["split", "country", "s", "c"])
    for j, f in enumerate(a.ce_scores.split(",")):   # one column per score file: ce, ce2, ce3, ...
        col = "ce" if j == 0 else f"ce{j + 1}"
        ce = np.load(f).astype(np.float32)
        assert len(ce) == pairs.height, (f, len(ce), pairs.height)
        pairs = pairs.with_columns(pl.Series(col, ce)).with_columns(   # relative forms, robust to per-country logit shifts
            pl.col(col).rank("ordinal", descending=True).over("split", "country", "s").cast(pl.Float32).alias(f"{col}_rank"),
            (pl.col(col).max().over("split", "country", "s") - pl.col(col)).alias(f"{col}_gap"),
            # the copy's view: this S1's rank / gap among every S1 that has the copy as a candidate (cf. rev_rank)
            pl.col(col).rank("ordinal", descending=True).over("split", "country", "c").cast(pl.Float32).alias(f"{col}_rev_rank"),
            (pl.col(col).max().over("split", "country", "c") - pl.col(col)).alias(f"{col}_rev_gap"))
    for split in ("train", "test"):
        if (pairs["split"] == split).any():   # a test-only export (France rerun) has no train rows
            pairs.filter(pl.col("split") == split).drop("split").write_parquet(a.work / split / "ce.parquet")
            print(f"[ce] import {split}: {(pairs['split'] == split).sum()} pairs", flush=True)


# French address components written by S1 but dropped by copies (regions, copy/S1 frequency 0.33x) or written only by
# copies (departements, >1000x): unsupervised on test France, used by --ce-fr-admin.
FR_ADMIN_COMPONENTS = ["hauts-de-france", "nouvelle-aquitaine", "pays de la loire", "nord", "gironde", "loire-atlantique",
                       "pas-de-calais"]
# Name tokens French copies inject (test France, copy/S1 frequency >10x: participations 1725x, snc 825x, holding 314x,
# distribution 93x, associes 70x, international 30x, developpement 11x; groupe 4.7x): used by --ce-fr-fill.
FR_FILL_CE = r"(?i)\b(participations|snc|holding|distribution|associ[ée]s|international|d[ée]veloppement|groupe)\b"


def ce_texts(a, pairs_file):
    """Texts ("name | address") for the cross-encoder runs:
    <dir>/train_A.parquet, train_B.parquet (y, a, b): a random S1 subset (--ce-train-max pairs) of artifact half 0 / 1;
    <dir>/part_NN.parquet (i = export row, a, b): grp 1/2/3 rows (scored by model A) in --ce-parts equal files, so each
    fits in memory when scored, then one file of grp 0 rows (scored by model B): every train pair is scored out of sample."""
    d = Path(a.ce_texts)
    d.mkdir(parents=True, exist_ok=True)
    pairs = pl.read_parquet(pairs_file).with_row_index("i")
    addr = pl.col("business_address")
    if a.ce_fr_admin:   # France: drop whole admin components (region / departement) from the cross-encoder text
        comps = addr.str.split(",").list.eval(pl.element().filter(
            ~pl.element().str.strip_chars().str.to_lowercase().is_in(FR_ADMIN_COMPONENTS))).list.join(",").str.strip_chars()
        addr = pl.when(pl.col("country") == "France").then(comps).otherwise(addr)
    name = pl.col("business_name")
    fr_name = name.str.replace_all(FR_FILL_CE, " ").str.replace_all(r"(?i)\bet\b", "&").str.replace_all(r"\s+", " ") \
        .str.strip_chars()
    if a.ce_fr_fill:    # France: filler words copies inject (>10x copy/S1 frequency) out; "et" -> "&" as S1 writes it
        name = pl.when(pl.col("country") == "France").then(fr_name).otherwise(name)
    txt = pl.concat_str([name, addr], separator=" | ")
    # --ce-fr-fill-num: the filler-free text is used only for French pairs whose S1 and copy share a house number
    # (filler + shifted number is the near-duplicate distractor signature; with a shared number the filler is noise)
    txtf = pl.concat_str([fr_name, addr], separator=" | ")
    nums = pl.col("business_address").str.extract_all(r"\d+").list.eval(pl.element().str.replace(r"^0+(\d)", "$1")).list.unique()
    t1, t23, t1f, t23f, n1, n23 = {}, {}, {}, {}, {}, {}
    for split in ("train", "test"):
        raw = {k: read_tsv(a.data / split / f"{split}_source{k}.tsv").select("entity_id", "country", t=txt, tf=txtf, n=nums)
               for k in (1, 2, 3)}
        for r in pl.read_parquet(a.work / "ce_rows.parquet").filter(pl.col("split") == split).iter_rows(named=True):
            cc = r["country"]
            x = raw[1].filter(pl.col("country") == cc)
            y = pl.concat([raw[2].filter(pl.col("country") == cc), raw[3].filter(pl.col("country") == cc)])
            assert (x.height, y.height, x["entity_id"][0], y["entity_id"][0]) == (r["n1"], r["n23"], r["id1"], r["id23"]), r
            t1[split, cc], t23[split, cc] = x["t"], y["t"]
            if a.ce_fr_fill_num and cc == "France":
                t1f[split, cc], t23f[split, cc], n1[split, cc], n23[split, cc] = x["tf"], y["tf"], x["n"], y["n"]
        del raw
        gc.collect()

    def texts(p):
        parts = []
        for (sp, cc), g in p.group_by("split", "country", maintain_order=True):
            ta, tb = t1[sp, cc].gather(g["s"]), t23[sp, cc].gather(g["c"])
            if (sp, cc) in t1f:
                share = (n1[sp, cc].gather(g["s"]).list.set_intersection(n23[sp, cc].gather(g["c"])).list.len() > 0).to_numpy()
                ta = pl.Series(np.where(share, t1f[sp, cc].gather(g["s"]).to_numpy(), ta.to_numpy()))
                tb = pl.Series(np.where(share, t23f[sp, cc].gather(g["c"]).to_numpy(), tb.to_numpy()))
                print(f"[ce] {sp} {cc}: filler-free texts for {share.mean():.3f} of pairs (shared house number)", flush=True)
            parts.append(g.with_columns(a=ta, b=tb))
        return pl.concat(parts).sort("i")

    for m, g in (("A", 0), ("B", 1)):
        t = pairs.filter(pl.col("grp") == g)
        if t.height == 0:   # test-only export (e.g. a France rerun): no training pairs
            continue
        s1 = t.select("split", "country", "s").unique(maintain_order=True)
        t = t.join(s1.sample(fraction=min(1.0, a.ce_train_max / max(t.height, 1)), seed=10 + g),
                   on=["split", "country", "s"], how="semi")
        texts(t).select("y", "a", "b").write_parquet(d / f"train_{m}.parquet")
        print(f"[ce] train_{m}: {t.height} pairs ({(t['y'] == 1).mean():.3f} true)", flush=True)
    rows_a = pairs.filter(pl.col("grp") != 0)
    n = a.ce_parts
    for k in range(n):
        lo, hi = k * rows_a.height // n, (k + 1) * rows_a.height // n
        texts(rows_a.slice(lo, hi - lo)).select("i", "a", "b").write_parquet(d / f"part_{k + 1:02d}.parquet")
    if (pairs["grp"] == 0).any():
        texts(pairs.filter(pl.col("grp") == 0)).select("i", "a", "b").write_parquet(d / f"part_{n + 1:02d}.parquet")
    print(f"[ce] {n} model-A files of ~{rows_a.height // n} pairs + 1 model-B file of {pairs.height - rows_a.height}",
          flush=True)


def p1_all(a, split, model_file, feats):
    """Stream every feature part of a split through one booster -> (k, s, c, p1).
    k = country code (index in countries())."""
    import lightgbm as lgb
    b = lgb.Booster(model_file=str(model_file))
    out = []
    for k, cc in enumerate(countries(a, split)):
        for f in sorted((a.work / split).glob(f"feat_{cc}_*.parquet")):
            x = read_feats(a, cc, f, ["s", "c"] + feats)
            p = b.predict(x.select(feats).to_numpy().astype(np.float32)).astype(np.float32)
            out.append(x.select("s", "c").with_columns(k=pl.lit(k, pl.UInt8), p1=p))
    return pl.concat(out)


def train_step(a):
    """Stage 1 (pair features) -> OOF p1 -> stage 2 (+ within-S1 context of p1),
    same folds. Calibrate stage-2 OOF (weighted isotonic), report decisions."""
    import joblib
    from sklearn.isotonic import IsotonicRegression
    mdir = a.work / "models"
    mdir.mkdir(exist_ok=True)
    df, info = load_split(a, "train")
    feats = [c for c in df.columns if c not in M.NON_FEATS and c not in a.drop.split(",")]
    n_true = info["n_true"].to_numpy()
    grp = info["country"].to_numpy()
    core = info.select(s1_num(pl.col("id")) // 50 % 1000 < 50).to_series().to_numpy()   # fixed 5% eval set
    print(f"[train] {df.height} pairs, {info.height} S1, {len(feats)} feats, w={a.w}", flush=True)
    X = df.select(feats).to_numpy().astype(np.float32)
    df = df.select("country", "s", "c", "gs", "y", "distractor", "fold")   # halve peak RAM
    gc.collect()
    p1 = M.fit_oof(df, feats, a.w, models_dir=mdir, tag="s1", X=X, prm=M.params(feats, a.mono, a.params), lowmem=a.lowmem,
                   resume=a.resume)
    p2 = p3 = p1
    feats2 = feats
    if a.stage >= 2:
        comp = None
        if a.comp:   # rival claims on the same record, over ALL train S1 (needs block --sample 1.0)
            code = {cc: k for k, cc in enumerate(countries(a, "train"))}
            allp = p1_all(a, "train", mdir / "s1_full.txt", feats)
            own = df.select(pl.col("country").replace_strict(code, return_dtype=pl.UInt8).alias("k"),
                            pl.col("s").cast(pl.UInt32), pl.col("c").cast(pl.UInt32)).with_columns(p_oof=p1)
            allp = allp.join(own, on=["k", "s", "c"], how="left") \
                .with_columns(p1=pl.coalesce("p_oof", "p1")).drop("p_oof")   # OOF where the S1 is trained on
            keys_k = own.select("k", "s", "c")
            parts = []
            for k in allp["k"].unique().to_list():   # per country: bounded transients (142M+ train pairs)
                sub = allp.filter(pl.col("k") == k)
                sub = sub.hstack(M.competition(sub["k"], sub["c"], sub["p1"]))
                parts.append(sub.join(keys_k, on=["k", "s", "c"], how="semi"))
                del sub
                gc.collect()
            allp = pl.concat(parts)
            comp = keys_k.with_row_index("i").join(allp, on=["k", "s", "c"], how="left").sort("i").select(M.COMP)
            print(f"[train] competition features over {allp.height} train pairs", flush=True)
            del allp, own
            extra_rows.cache_clear()   # --extra-feats tables of p1_all: not needed for stage 2
        src = X[:, feats.index("c_src3")].copy() if a.cons else None
        keys = df.select("country", "s", "c")

        def ctx_for(p):   # within-S1 context, rival claims (p1), within-source rivals, consensus, c2c
            ex = [M.context(df["gs"].to_numpy(), p)] + ([comp] if comp is not None else [])
            if a.cons:   # the S1's other likely copies corroborate c; 80% of S1 have a copy in each source
                ex.append(M.competition(df["gs"].to_numpy(), src, p).rename(lambda n: "src" + n[4:]))
                ex.append(cons_rows(a, "train", keys, p, a.tcons))
            if a.c2c:
                ex.append(c2c_rows(a, "train", keys, p))
            return np.hstack([e.to_numpy().astype(np.float32) for e in ex])
        feats2 = (feats + M.CTX + (M.COMP if a.comp else []) + ((SRC + CONS + (CONS_T if a.tcons else [])) if a.cons else [])
                  + (C2C if a.c2c else []))
        # --cand-p1 cascade: stage 2 trains on the stage-1 survivors only, as it is applied at test time; the context
        # features still see every candidate of the S1. Pruned pairs get p2 = 0.
        idx = np.flatnonzero(p1 >= a.cand_p1) if a.cand_p1 > 0 else None
        n2 = len(X) if idx is None else len(idx)
        X2 = np.empty((n2, len(feats2)), np.float32)   # one buffer: stage-1 columns + context, filled in place
        X2[:, :len(feats)] = X if idx is None else X[idx]
        del X
        gc.collect()
        ctx = ctx_for(p1)
        X2[:, len(feats):] = ctx if idx is None else ctx[idx]
        del ctx
        gc.collect()
        if idx is not None:
            print(f"[train] --cand-p1 {a.cand_p1}: stage 2 on {n2} of {df.height} pairs", flush=True)
        q = M.fit_oof(df if idx is None else df[idx], feats2, a.w, models_dir=mdir, tag="s2", X=X2,
                      prm=M.params(feats2, a.mono, a.params), lowmem=a.lowmem, full=not a.no_full2, resume=a.resume)
        if idx is not None:
            p2 = np.zeros(df.height)
            p2[idx] = q
            q = p2
        p2 = p3 = q
        gc.collect()
        if a.stage == 3:   # same features recomputed from stage-2 OOF (rival claims stay on p1)
            assert idx is None, "--stage 3 with --cand-p1 is not supported"
            X2[:, len(feats):] = ctx_for(p2)
            p3 = M.fit_oof(df, feats2, a.w, models_dir=mdir, tag="s3", X=X2, prm=M.params(feats2, a.mono, a.params),
                           lowmem=a.lowmem, full=not a.no_full2, resume=a.resume)
        X = X2 = None
    del X
    wt = M.weights(df, a.w)
    y = df["y"].to_numpy()
    ceil = M.f05(df["gs"].to_numpy(), y, y == 1, n_true)
    print(f"[train] blocking ceiling F0.5={ceil:.4f}", flush=True)
    isos = {}
    for name, p in [("stage1", p1), ("stage2", p2)] + ([("stage3", p3)] if a.stage == 3 else []):
        iso = isos[name] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y, sample_weight=wt)
        pc = iso.predict(p)
        print(f"[train] {name}", flush=True)
        for t in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85):
            print(f"  thr {t}: " + M.score(df, M.decide(df, pc, "thr", t), n_true, a.w, grp, core), flush=True)
        print("  dp     : " + M.score(df, M.decide(df, pc, "dp"), n_true, a.w, grp, core), flush=True)
    joblib.dump({"iso1": isos["stage1"], "iso2": isos["stage2"], "iso3": isos.get("stage3"), "feats": feats,
                 "feats2": feats2, "w": a.w}, mdir / "stage.pkl")
    df.select("country", "s", "c", "gs", "y", "distractor").with_columns(p1=p1, p2=p2, p3=p3, pc=pc) \
        .write_parquet(a.work / "train" / "oof.parquet")


def loco_step(a):
    """France proxy: train on all-but-one country, score the held-out one (fixed
    rounds, DP on raw probabilities), next to the in-distribution OOF of the same S1s."""
    import lightgbm as lgb
    df, info = load_split(a, "train")
    feats = [c for c in df.columns if c not in M.NON_FEATS and c not in a.drop.split(",")]
    X = df.select(feats).to_numpy().astype(np.float32)
    df = df.select("country", "gs", "y", "distractor")
    y, wt, n_true = df["y"].to_numpy(), M.weights(df, a.w), info["n_true"].to_numpy()
    oof = pl.read_parquet(a.work / "train" / "oof.parquet")["p1"].to_numpy()
    print(f"[loco] {len(feats)} feats, drop={a.drop or '-'}", flush=True)
    for cc in countries(a, "train"):
        te = (df["country"] == cc).to_numpy()
        b = lgb.train(M.params(feats, a.mono, a.params), lgb.Dataset(X[~te], y[~te], weight=wt[~te], feature_name=feats), 400)
        p = np.zeros(len(y))
        p[te] = b.predict(X[te])
        sub = df.with_columns(p=p)
        ids = info.filter(pl.col("country") == cc)["gs"].to_numpy()
        keep = np.zeros(len(n_true), bool)
        keep[ids] = True
        from sklearn.isotonic import IsotonicRegression
        orc = p.copy()   # oracle: calibrated on the held-out country's own labels (ranking-only loss bound)
        orc[te] = IsotonicRegression(out_of_bounds="clip").fit(p[te], y[te], sample_weight=wt[te]).predict(p[te])
        runs = [("LOCO", p)] + ([("in-dist OOF", oof)] if len(oof) == len(y) else []) + [("oracle-calib", orc)]   # OOF only at the same sample
        runs += [(f"odds x{r}", p * r / (p * r + 1 - p)) for r in (0.33, 0.5, 0.7, 1.4, 2.0, 3.0)]
        for name, q in runs:
            pred = M.decide(sub, q, "dp") & te
            f = M.f05(df["gs"].to_numpy(), y, pred, n_true, a.w, df["distractor"].to_numpy(), per=True)
            print(f"[loco] {cc:6s} {name:12s} F_w(dp) = {f[keep].mean():.4f}", flush=True)


NAME_STOP = ["sarl", "sas", "sa", "eurl", "sasu", "sci", "ei", "inc", "llc", "ltd", "lp", "llp", "corp", "co", "pvt", "private",
             "limited", "plc", "pllc", "and", "et", "de", "du", "des", "la", "le", "les", "of", "the"]


def name_edit_kind(d, pairs, fth=0.15, add=False):
    """Per (s, c): how the copy's name differs from the S1's, with token statistics of this split-country
    (unsupervised): 'subset' (no new token), 'filler' (every new token is over-represented in copies: log df-ratio
    copies/S1 >= fth), 'swap' (new tokens are common S1 vocabulary (S1 df >= 200, ratio < 0.5) and an S1 token is
    gone), 'other'."""
    r1 = pl.read_parquet(d / "r1_France.parquet", columns=["name_n"]).with_row_index("s")
    r23 = pl.read_parquet(d / "r23_France.parquet", columns=["name_n"]).with_row_index("c")
    def tok(x):
        return x.select(pl.col("name_n").str.split(" ").list.unique().alias("t")).explode("t", empty_as_null=True).filter(pl.col("t") != "")

    v = tok(r23).group_by("t").len("df23").join(tok(r1).group_by("t").len("df1"), on="t", how="full", coalesce=True).fill_null(0) \
        .with_columns(inj=((pl.col("df23") + 1) / (r23.height + 1)).log() - ((pl.col("df1") + 1) / (r1.height + 1)).log())
    common = v.filter((pl.col("df1") >= 200) & (pl.col("inj") < 0.5))["t"].implode()
    filler = v.filter(pl.col("inj") >= fth)["t"].implode()

    def keep(e):
        return e.list.eval(pl.element().filter(~pl.element().is_in(NAME_STOP) & (pl.element() != "")))

    split = pl.col("name_n").str.replace_all(r"\bcie\b", "compagnie") if add else pl.col("name_n")   # "& Cie" -> "& Compagnie" ("co" also abbreviates comite / college)
    x = pairs.join(r1.select("s", t1=split.str.split(" ")), on="s").join(r23.select("c", t2=split.str.split(" ")), on="c") \
        .with_columns(so=keep(pl.col("t1").list.set_difference("t2")), co=keep(pl.col("t2").list.set_difference("t1")))
    x = x.with_columns(nco=pl.col("co").list.len(), nso=pl.col("so").list.len(),
                       ncf=pl.col("co").list.eval(pl.element().is_in(filler).cast(pl.Int32)).list.sum(),
                       ncc=pl.col("co").list.eval(pl.element().is_in(common).cast(pl.Int32)).list.sum())
    x = x.with_columns(kind=pl.when(pl.col("nco") == 0).then(pl.lit("subset"))
                       .when(pl.col("ncf") == pl.col("nco")).then(pl.lit("filler"))
                       .when((pl.col("ncc") + pl.col("ncf") == pl.col("nco")) & (pl.col("nso") >= 1)).then(pl.lit("swap"))
                       .when(pl.lit(add) & (pl.col("nso") == 0)).then(pl.lit("add"))
                       .otherwise(pl.lit("other")))
    from rapidfuzz import fuzz   # swapped-token similarity: spelling variant (lakshmi/laxmi) vs another word (ecole/club)
    ssim = [max((fuzz.ratio(u, v) for u in so for v in co), default=0) / 100 if k == "swap" else 1.0
            for so, co, k in zip(x["so"].to_list(), x["co"].to_list(), x["kind"].to_list(), strict=True)]
    return x.select("s", "c", "kind").with_columns(ssim=pl.Series(ssim, dtype=pl.Float32))


def fr_boost(df, pc, parts, q, d, fth=0.15, mt=False, swap_cap=0.0, add=False, cap_mt=False, swap_sim=0.5):
    """FR_BOOST: in India/US train, a copy at the S1's exact address (same house-number set, street token-set >= 0.9,
    single-tenant S1) whose name partly matches (n_tset >= 0.5) is 98-99% true, and the model gives such pairs
    0.93-0.99. On France it gives them 0.66-0.89. By name edit (train, India / US): the copy drops words 99.96 /
    99.99% true, adds tokens over-represented in copies (log df-ratio >= 0.15: Groupe, Développement, Et Fils,
    France, Services) 98.2 / 97.1%, swaps a common word for another 24 / 39% (the near-duplicate distractor keeps its
    house number), other edits 93.5 / 97.4% (the model already agrees). France accepts only 80% of the filler kind.
    Raise subset and filler pairs to q unless another S1 claims the copy at > 0.5; cap swaps whose new word is not a
    spelling variant of the old one (token similarity < swap_sim) at swap_cap; other edits stay with the model."""
    cols = ["s", "c", "num_n_s", "num_n_c", "num_n_inter", "street_tset", "n_tset", "s_tenant", "c_f_empty_addr"]
    fx = pl.concat([pl.read_parquet(f, columns=cols) for cc, f in parts if cc == "France"]).filter(
        (pl.col("num_n_inter") >= 1) & (pl.col("num_n_s") == pl.col("num_n_inter")) & (pl.col("num_n_c") == pl.col("num_n_inter"))
        & (pl.col("street_tset") >= 0.9) & (pl.col("c_f_empty_addr") == 0) & (pl.col("n_tset") >= 0.5) & ((pl.col("s_tenant") <= 1) | mt))
    k = name_edit_kind(d, fx.select("s", "c"), fth, add)
    print("[predict] --fr-boost segment by name edit:", dict(k.group_by("kind").len().iter_rows()), flush=True)
    # swaps of one word for a dissimilar one at the same address, true in train (India / US): ratio < 0.5 2.9 / 24.5%,
    # 0.5-0.8 22 / 64%, spelling variants >= 0.8 94 / 91%; on France the model accepts 14% of the dissimilar ones
    cap = fx.filter((pl.col("s_tenant") <= 1) | cap_mt).join(k.filter((pl.col("kind") == "swap") & (pl.col("ssim") < swap_sim)), on=["s", "c"], how="semi") \
        .select("s", "c") if swap_cap > 0 else None
    # word additions (no S1 token dropped) at the same address: 99.7 / 99.9% true in train, France accepts 83%
    fx = fx.join(k.filter(pl.col("kind").is_in(["subset", "filler", "add"]) if fth < 1 else (pl.col("kind") != "swap")), on=["s", "c"], how="semi")
    if mt:   # multi-tenant addresses too, when this S1 is the only one the copy is a word-drop / filler copy of
        fx = fx.filter((pl.col("s_tenant") <= 1) | (pl.len().over("c") == 1))
    x = df.select("country", "s", "c").with_columns(pc=pc).with_row_index("i")
    top = x.group_by("country", "c").agg(t1=pl.col("pc").max(), t2=pl.col("pc").sort(descending=True).get(1, null_on_oob=True).fill_null(0))
    x = x.filter(pl.col("country") == "France").join(fx.select("s", "c"), on=["s", "c"]).join(top, on=["country", "c"]) \
        .filter(pl.when(pl.col("pc") >= pl.col("t1")).then(pl.col("t2")).otherwise(pl.col("t1")) <= 0.5) \
        .sort("pc", descending=True).unique("c", keep="first", maintain_order=True)   # one S1 per copy (partition)
    i = x["i"].to_numpy()
    print(f"[predict] --fr-boost {q}: {len(i)} France pairs in the segment, {(pc[i] < q).sum()} raised "
          f"({(pc[i] < 0.5).sum()} from < 0.5)", flush=True)
    pc = pc.copy()
    pc[i] = np.maximum(pc[i], q)
    if swap_cap > 0:
        j = df.select("country", "s", "c").with_row_index("i").filter(pl.col("country") == "France").join(cap, on=["s", "c"])["i"].to_numpy()
        print(f"[predict] --fr-swap-cap {swap_cap}: {len(j)} dissimilar same-address swaps, {(pc[j] > swap_cap).sum()} lowered "
              f"({(pc[j] > 0.5).sum()} from > 0.5)", flush=True)
        pc[j] = np.minimum(pc[j], swap_cap)
    return pc


def predict_step(a):
    """Two streaming passes over test feature parts: stage-1 (fold average) ->
    within-S1 context -> stage-2 (fold average). Then calibrate and decide globally."""
    import joblib
    import lightgbm as lgb
    d, mdir = a.work / "test", a.work / "models"
    st = joblib.load(mdir / "stage.pkl")
    feats = st["feats"]
    ccs = countries(a, "test")
    info = pl.concat([pl.read_parquet(d / f"sinfo_{cc}.parquet") for cc in ccs]).with_row_index("gs")
    parts = [(cc, f) for cc in ccs for f in sorted(d.glob(f"feat_{cc}_*.parquet"))]
    pfile = d / "p.parquet"
    nt = max(0, a.threads)
    if not pfile.exists() or a.force:
        full = mdir / "s1_full.txt"
        b1 = [lgb.Booster(model_file=str(full))] if full.exists() and not a.fold_avg else \
            [lgb.Booster(model_file=str(f)) for f in sorted(mdir.glob("s1_fold*.txt"))]
        print(f"[predict] stage-1 models: {len(b1)}", flush=True)
        full2 = mdir / "s2_full.txt"
        b2 = [lgb.Booster(model_file=str(full2))] if full2.exists() and not a.fold_avg else \
            [lgb.Booster(model_file=str(f)) for f in sorted(mdir.glob("s2_fold*.txt"))]
        rows, p1, srcs = [], [], []
        for cc, f in parts:                                   # pass 1: stage 1
            x = read_feats(a, cc, f, ["s", "c"] + feats)
            X = x.select(feats).to_numpy().astype(np.float32)
            p1.append(np.mean([b.predict(X, num_threads=nt) for b in b1], axis=0).astype(np.float32))
            srcs.append(X[:, feats.index("c_src3")].copy())   # a view would pin all of X
            rows.append(x.select("s", "c").with_columns(country=pl.lit(cc)))
            print(f"  scored {f.name}", flush=True)
        rows = pl.concat(rows).with_row_index("i").join(info.select("country", "s", "gs"), on=["country", "s"]) \
            .sort("i").drop("i")
        p1 = np.concatenate(p1)
        print(f"[predict] stage 1 done: {len(p1)} pairs", flush=True)
        p2 = p3 = np.full(len(p1), np.nan, np.float32)
        if a.stage >= 2:
            feats2 = st["feats2"]
            # rows are country-contiguous (parts are country-major), and every context is within one country:
            # compute each block per country into one float32 buffer (bounded transients at 120M+ test pairs)
            sp_ = rows.select("country").with_row_index("i").group_by("country", maintain_order=True) \
                .agg(lo=pl.col("i").min(), hi=pl.col("i").max() + 1)
            spans = list(zip(sp_["lo"].to_list(), sp_["hi"].to_list(), strict=True))
            assert sum(hi - lo for lo, hi in spans) == rows.height, spans
            gs_all, c_all = rows["gs"].to_numpy(), rows["c"].to_numpy()
            comp = None
            if M.COMP[0] in feats2:
                comp = np.empty((len(p1), len(M.COMP)), np.float32)
                for lo, hi in spans:
                    comp[lo:hi] = M.competition(np.zeros(hi - lo, np.uint8), c_all[lo:hi], p1[lo:hi]).to_numpy()
            srcv = np.concatenate(srcs) if SRC[0] in feats2 else None
            del srcs
            keys = rows.select("country", "s", "c")

            def ctx_for(p):
                mk = [lambda lo, hi: M.context(gs_all[lo:hi], p[lo:hi])] + ([lambda lo, hi: comp[lo:hi]] if comp is not None else [])
                if SRC[0] in feats2:
                    mk += [lambda lo, hi: M.competition(gs_all[lo:hi], srcv[lo:hi], p[lo:hi]),
                           lambda lo, hi: cons_rows(a, "test", keys[lo:hi], p[lo:hi], CONS_T[0] in feats2)]
                if C2C[0] in feats2:
                    mk.append(lambda lo, hi: c2c_rows(a, "test", keys[lo:hi], p[lo:hi]))
                out, j = np.empty((len(p), len(feats2) - len(feats)), np.float32), 0
                for f in mk:
                    for lo, hi in spans:
                        e = f(lo, hi)
                        e = e if isinstance(e, np.ndarray) else e.to_numpy()
                        out[lo:hi, j:j + e.shape[1]] = e
                        wd = e.shape[1]
                        del e
                        gc.collect()
                    j += wd
                assert j == out.shape[1], (j, out.shape)
                return out

            keep1 = p1 >= a.cand_p1   # --cand-p1 cascade: the stage-2 matcher runs only on the stage-1 survivors

            def run_pass(bs, ctx):
                out, off = [], 0
                for cc, f in parts:
                    X = read_feats(a, cc, f, feats).to_numpy().astype(np.float32)
                    X = np.hstack([X, ctx[off:off + len(X)]])
                    k = keep1[off:off + len(X)]
                    off += len(X)
                    o = np.zeros(len(X), np.float32)
                    if k.any():
                        o[k] = np.mean([b.predict(X[k], num_threads=nt) for b in bs], axis=0)
                    out.append(o)
                return np.concatenate(out)
            p2 = run_pass(b2, ctx_for(p1))
            print("[predict] stage 2 done", flush=True)
            if a.stage == 3:
                full3 = mdir / "s3_full.txt"
                b3 = [lgb.Booster(model_file=str(full3))] if full3.exists() and not a.fold_avg else \
                    [lgb.Booster(model_file=str(f)) for f in sorted(mdir.glob("s3_fold*.txt"))]
                p3 = run_pass(b3, ctx_for(p2))
                print("[predict] stage 3 done", flush=True)
        rows.with_columns(p1=p1, p2=p2, p3=p3).write_parquet(pfile)
        del rows, p1, p2, p3
    df = pl.read_parquet(pfile)
    pc = st[f"iso{a.stage}"].predict(df[f"p{a.stage}"].to_numpy())
    keep = (df["p1"] >= a.cand_p1).to_numpy()   # --cand-p1 cascade: stage 1 prunes the final candidate set
    ws = [Path(w) for w in filter(None, a.blend.split(","))]
    if ws:   # average calibrated probabilities of other runs; a pair missing from a run keeps the others' mean
        k = ["country", "s", "c"]
        df = df.select(*k, "gs").with_columns(q0=pc, keep=keep)
        for i, w in enumerate(ws, 1):
            o = pl.read_parquet(w / "test" / "p.parquet")
            q = joblib.load(w / "models" / "stage.pkl")[f"iso{a.stage}"].predict(o[f"p{a.stage}"].to_numpy())
            if o.select(k).equals(df.select(k)):
                df = df.with_columns(pl.Series(f"q{i}", q))
            else:
                df = df.join(o.select(*k, "gs").with_columns(pl.Series(f"q{i}", q)), on=k, how="full", coalesce=True) \
                    .with_columns(gs=pl.coalesce("gs", "gs_right"), keep=pl.col("keep").fill_null(True)).drop("gs_right")
            del o, q
            print(f"[predict] blend {w}: {df.height} pairs", flush=True)
        pc = np.nanmean(df.select([f"q{i}" for i in range(len(ws) + 1)]).to_numpy(), axis=1)
        keep = df["keep"].to_numpy()
        df = df.select(*k, "gs")
    if a.fr_boost > 0:   # France (unseen in train): see FR_BOOST
        pc = fr_boost(df, pc, parts, a.fr_boost, d, a.fr_boost_fth, a.fr_boost_mt, a.fr_swap_cap, a.fr_boost_add, a.fr_swap_cap_mt,
                      a.fr_swap_sim)
    # partition property: a record belongs to at most one S1 -> make competing
    # claims consistent (all S1 are present at test time, unlike the train sample)
    claim = df.select("country", "c").with_columns(pc=pc)
    multi = claim.filter(pl.col("pc") > 0.5).group_by("country", "c").len().filter(pl.col("len") > 1).height
    print(f"[predict] records claimed by >1 S1 at p>0.5: {multi}", flush=True)
    if a.excl == "norm":
        tot = claim.select(pl.col("pc").sum().over("country", "c")).to_series().to_numpy()
        pc = pc / np.maximum(tot, 1.0)
    elif a.excl == "argmax":
        best = claim.select(pl.col("pc").max().over("country", "c")).to_series().to_numpy()
        pc = np.where(pc >= best, pc, 0.0)
    if a.cand_p1 > 0:
        pc = np.where(keep, pc, 0.0)   # pruned pairs are neither candidates nor matches
        print(f"[predict] --cand-p1 {a.cand_p1}: {keep.mean():.4f} of pairs kept as candidates", flush=True)
    pred = M.decide(df, pc, a.rule, a.thr, a.v0)
    df = df.select("gs", "c", "country").with_columns(pred=pred, keep=keep)
    ids = pl.concat([pl.read_parquet(d / f"r23_{cc}.parquet", columns=["id"])
                     .with_row_index("c").with_columns(country=pl.lit(cc)) for cc in ccs])
    df = df.join(ids.with_columns(pl.col("c").cast(pl.UInt32)), on=["country", "c"])
    order = pl.read_parquet(d / "src1.parquet", columns=["id"])
    a.out.mkdir(parents=True, exist_ok=True)
    for name, col, sel in [("matching_results", "matched_entity_ids", pl.col("pred")),
                           ("candidate_pairs", "candidate_entity_ids", pl.col("keep") | pl.col("pred"))]:
        agg = df.filter(sel).group_by("gs").agg(pl.col("id").str.join(",").alias(col))
        res = order.join(info.select("gs", "id").join(agg, on="gs", how="left"), on="id", how="left") \
            .select(source1_entity_id="id", **{col: pl.col(col).fill_null("")})
        res.write_csv(a.out / f"{name}.tsv", separator="\t", quote_style="never")
    m = df.filter(pl.col("pred")).join(info.select("gs", "country"), on="gs", how="left", suffix="_s")
    n_s = info.group_by("country").len("n_s")
    stats = m.group_by("country").agg(matches=pl.len(), nonempty=pl.col("gs").n_unique()).join(n_s, on="country") \
        .with_columns(per_s1=pl.col("matches") / pl.col("n_s"), empty=1 - pl.col("nonempty") / pl.col("n_s"))
    print(f"[predict] stage={a.stage} rule={a.rule} thr={a.thr} excl={a.excl}\n", stats.sort("country"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["prep", "block", "filter", "feats", "train", "predict", "loco", "ce", "all"])
    p.add_argument("--split", default=None, choices=["train", "test"])
    p.add_argument("--data", type=Path, default=ROOT / "ML_Challenge/student_resource/dataset")
    p.add_argument("--work", type=Path, default=ROOT / "work")
    p.add_argument("--sample", type=float, default=0.1, help="fraction of train S1 used as queries")
    p.add_argument("--threads", type=int, default=-1)
    p.add_argument("--chunk", type=int, default=1_000_000, help="pairs per feature part")
    p.add_argument("--force", action="store_true")
    p.add_argument("--w", type=float, default=1.0, help="distractor weight (test prior shift)")
    p.add_argument("--rule", default="dp", choices=["dp", "thr"])
    p.add_argument("--thr", type=float, default=0.5)
    p.add_argument("--out", type=Path, default=ROOT / "output")
    p.add_argument("--excl", default="none", choices=["none", "norm", "argmax"])
    p.add_argument("--stage", type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--comp", action="store_true",
                   help="stage 2 adds rival-claim features over all S1 (train needs block --sample 1.0)")
    p.add_argument("--k", default="", help="blocking view depths, e.g. 'A=40,C=50' (default: candidates.K)")
    p.add_argument("--filter", type=float, default=0.0, help="stage-0 candidate filter: keep pairs with p0 >= this (e.g. 3e-4)")
    p.add_argument("--cand-p1", type=float, default=0.0,
                   help="predict: final candidates = pairs with stage-1 p >= this (cascade; the decision only picks among them)")
    p.add_argument("--s0-frac", type=float, default=0.2, help="filter: fraction of train S1 (digit rule) the stage-0 models fit on")
    p.add_argument("--cap", type=int, default=120, help="max candidates per S1 after the view union")
    p.add_argument("--pairs", action="store_true", help="blocking views add token-pair blocks (name + address)")
    p.add_argument("--leet", action="store_true", help="prep undoes digit-for-letter swaps in names (0o 1l 5s 8b 6g)")
    p.add_argument("--webfix", action="store_true", help="prep strips glued com/net/org from one-token web names")
    p.add_argument("--dba", action="store_true", help="prep keeps the name after dba/formerly/f/k/a... (+ coinage vocab)")
    p.add_argument("--conn", action="store_true", help="prep maps the connector 'et' to 'and' in names")
    p.add_argument("--frac", action="store_true", help="prep drops address fractions (1/2) after numbers")
    p.add_argument("--synth", action="store_true", help="features add the coinage share of the candidate name")
    p.add_argument("--numsig", action="store_true", help="features add +-1/2 and dropped-digit number signatures")
    p.add_argument("--gap2", action="store_true", help="features add gap_N / gap_A (relative to the S1's best)")
    p.add_argument("--inf2", action="store_true", help="features add informative-token jaccard / conflict (with --inf)")
    p.add_argument("--c2c", action="store_true", help="stage 2 adds similarity to the S1's most probable other candidate")
    p.add_argument("--countries", default="", help="block/feats only these countries, e.g. 'India' (split work across boxes)")
    p.add_argument("--seg", action="store_true", help="prep splits glued rare name tokens into vocabulary words")
    p.add_argument("--train-off", type=float, default=0.0, help="train: start of the --train-frac S1 slice (digit rule), e.g. 0.5")
    p.add_argument("--blend", default="", help="predict: average calibrated p with these work dirs' test/p.parquet (same test pairs)")
    p.add_argument("--revA", type=int, default=0, help="blocking adds each record's top-N S1 by address alone (reverse A view)")
    p.add_argument("--pin", default="", help="block/filter: pinned candidate selection of a reference run (dir of <country>.parquet)")
    p.add_argument("--extra-feats", default="", help="train/loco/predict: parquet of extra pair features keyed (country, s, c)")
    p.add_argument("--ce-scores", default="", help="ce: import these cross-encoder logits (.npy, export order; comma list -> ce, ce2, ...)")
    p.add_argument("--ce-texts", default="", help="ce: write the cross-encoder text pairs into this dir")
    p.add_argument("--ce-parts", type=int, default=11, help="ce --ce-texts: number of files for the model-A pairs (memory)")
    p.add_argument("--ce-train-max", type=int, default=1_000_000, help="ce --ce-texts: training pairs per cross-encoder")
    p.add_argument("--ce-merge", default="", help="ce: merge the scores (part_NN.parquet + scores_NN.npy) in this dir")
    p.add_argument("--ce-fr-admin", action="store_true", help="ce --ce-texts: drop French admin components from the texts")
    p.add_argument("--ce-fr-fill", action="store_true", help="ce --ce-texts: drop French injected filler words, et -> &")
    p.add_argument("--ce-fr-fill-num", action="store_true",
                   help="ce --ce-texts: like --ce-fr-fill, only for French pairs whose S1 and copy share a house number")
    p.add_argument("--addr2", action="store_true", help="features: street-window / locality conflict on rare tokens (needs --inf)")
    p.add_argument("--legalraw", action="store_true", help="prep keeps the raw legal-form spelling class; features compare it (chains)")
    p.add_argument("--fr2", action="store_true", help="prep: France-only dba tail, et->and, fractions, legal-first, articles, fillers, bis/ter")
    p.add_argument("--fradmin", action="store_true", help="prep strips French region/departement names (France only)")
    p.add_argument("--keys2", action="store_true", help="blocking adds empty-address and chain-locality exact keys")
    p.add_argument("--inf", action="store_true", help="features add similarities on informative tokens (df <= 1%%)")
    p.add_argument("--tcons", action="store_true", help="stage 2 adds name/address token consensus (with --cons)")
    p.add_argument("--drop", default="", help="train/loco without these features, e.g. 's_chain,c_chain'")
    p.add_argument("--resume", action="store_true", help="train: reuse saved stage-1 fold/full models of a crashed run (OOF from them)")
    p.add_argument("--lowmem", action="store_true", help="train: bin once, fit folds on row subsets (no per-fold copies)")
    p.add_argument("--no-full2", action="store_true",
                   help="train: no full-data stage-2/3 model (predict averages the 5 fold models; avoids the full fit's peak RAM)")
    p.add_argument("--mono", action="store_true", help="LightGBM monotone constraints (model.MONO_UP/MONO_DOWN)")
    p.add_argument("--params", default="", help="LightGBM overrides, e.g. 'num_leaves=63,min_data_in_leaf=1000'")
    p.add_argument("--fr-boost", type=float, default=0.0,
                   help="predict: France same-address single-tenant copies with a partly matching name -> p >= this (FR_BOOST)")
    p.add_argument("--fr-boost-fth", type=float, default=0.15,
                   help="predict: filler threshold of --fr-boost (0.15: subset + filler kinds; 1.0: every kind but swaps)")
    p.add_argument("--fr-boost-mt", action="store_true", help="predict: --fr-boost also at multi-tenant addresses (unique qualifying S1)")
    p.add_argument("--fr-boost-add", action="store_true", help="predict: --fr-boost also for pure word additions; Cie = Compagnie")
    p.add_argument("--fr-swap-cap-mt", action="store_true", help="predict: --fr-swap-cap also at multi-tenant addresses (needs --fr-boost-mt)")
    p.add_argument("--fr-swap-sim", type=float, default=0.5, help="predict: --fr-swap-cap applies to swaps with token similarity below this")
    p.add_argument("--fr-swap-cap", type=float, default=0.0,
                   help="predict with --fr-boost: cap p of French same-address dissimilar-word swaps at this (0 = off)")
    p.add_argument("--v0", type=float, default=1.0, help="predict: DP value multiplier of predicting nothing")
    p.add_argument("--cons", action="store_true",
                   help="stage 2 adds within-source context and copy-consensus (shared number deviation) features")
    p.add_argument("--train-frac", type=float, default=1.0,
                   help="fraction of blocked train S1 used as model rows (digit rule of --sample)")
    p.add_argument("--fold-avg", action="store_true", help="average the 5 fold models instead of the full model")
    p.add_argument("--extras", action="store_true",
                   help="iteration-A additions: name/address reverse views + digit edit-distance features "
                        "(off = the first pipeline version)")
    a = p.parse_args()
    for kv in filter(None, a.k.split(",")):   # candidates.K is read at call time
        v, n = kv.split("=")
        K[v] = int(n)
    splits = [a.split] if a.split else ["train", "test"]
    for s in splits:
        if a.step in ("prep", "all"):
            prep(a, s)
        if a.step in ("block", "all"):
            block_step(a, s)
        if a.step == "filter" or (a.step == "all" and a.filter > 0):
            filter_step(a, s)
        if a.step in ("feats", "all"):
            feats_step(a, s)
    if a.step in ("train", "all"):
        train_step(a)
    if a.step in ("predict", "all"):
        predict_step(a)
    if a.step == "loco":
        loco_step(a)
    if a.step == "ce":
        ce_step(a)
