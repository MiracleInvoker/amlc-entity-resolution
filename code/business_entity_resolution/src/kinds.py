"""Name-edit structure features per candidate pair (extra LightGBM features, joined with --extra-feats), with token
statistics of each split-country's own text (unsupervised: no labels). Usage:
    python src/kinds.py <work>/<split> <country> <out.parquet>      (one file per split-country; concat the train ones)
k_sub/k_fill/k_add/k_swap/k_typo/k_rare: how the copy's name differs from the S1's (legal forms and stopwords ignored;
filler = token over-represented in copies, log df-ratio >= 0.15; swap = replaced by common S1 vocabulary); k_ssim:
similarity of the dropped vs the added tokens; k_nso/k_nco: counts; k_addr_eq: identical normalized address; k_coin:
copy name is one unseen token (>= 6 letters); k_init: copy name = the S1 name's initials. France's errors came from
exactly these edits (fillers read as distractor signatures, common-word swaps read as harmless), so the model learns
their truth rates from India/US labels directly.
"""
import glob
import sys
import time
import polars as pl
from rapidfuzz import process, fuzz
W, cc, out = sys.argv[1:4]
STOP = ["sarl", "sas", "sa", "eurl", "sasu", "sci", "ei", "inc", "llc", "ltd", "lp", "llp", "corp", "co", "pvt", "private",
        "limited", "plc", "pllc", "and", "et", "de", "du", "des", "la", "le", "les", "of", "the", "d", "l"]
t0 = time.time()
r1 = pl.read_parquet(f"{W}/r1_{cc}.parquet", columns=["name_n", "addr_n"]).with_row_index("s")
r23 = pl.read_parquet(f"{W}/r23_{cc}.parquet", columns=["name_n", "addr_n"]).with_row_index("c")
def tok(x):
    return x.select(pl.col("name_n").str.split(" ").list.unique().alias("t")).explode("t", empty_as_null=True).filter(pl.col("t") != "")
v = tok(r23).group_by("t").len("df23").join(tok(r1).group_by("t").len("df1"), on="t", how="full", coalesce=True).fill_null(0) \
    .with_columns(inj=((pl.col("df23") + 1) / (r23.height + 1)).log() - ((pl.col("df1") + 1) / (r1.height + 1)).log())
common = v.filter((pl.col("df1") >= 200) & (pl.col("inj") < 0.5))["t"].implode()
filler = v.filter(pl.col("inj") >= 0.15)["t"].implode()
seen = v.filter(pl.col("df1") > 0)["t"].implode()
keep = lambda e: e.list.eval(pl.element().filter(~pl.element().is_in(STOP) & (pl.element() != "")))  # noqa: E731
r1 = r1.with_columns(t1=keep(pl.col("name_n").str.split(" ")))
r23 = r23.with_columns(t2=keep(pl.col("name_n").str.split(" ")))
r1 = r1.with_columns(init=pl.col("t1").list.eval(pl.element().str.slice(0, 1)).list.join(""))
parts = sorted(glob.glob(f"{W}/feat_{cc}_*.parquet"))
res = []
for fp in parts:
    x = pl.read_parquet(fp, columns=["s", "c"]).join(r1.select("s", "t1", "init", a1="addr_n"), on="s", how="left") \
        .join(r23.select("c", "t2", a2="addr_n"), on="c", how="left")
    x = x.with_columns(so=pl.col("t1").list.set_difference("t2"), co=pl.col("t2").list.set_difference("t1"))
    x = x.with_columns(nso=pl.col("so").list.len(), nco=pl.col("co").list.len(),
                       ncf=pl.col("co").list.eval(pl.element().is_in(filler).cast(pl.Int32)).list.sum(),
                       ncc=pl.col("co").list.eval(pl.element().is_in(common).cast(pl.Int32)).list.sum())
    sim = process.cpdist(x["so"].list.sort().list.join(" ").to_list(), x["co"].list.sort().list.join(" ").to_list(), scorer=fuzz.ratio, workers=-1) / 100
    x = x.with_columns(k_ssim=pl.Series(sim, dtype=pl.Float32))
    kind = pl.when(pl.col("nco") == 0).then(0).when(pl.col("ncf") == pl.col("nco")).then(1).when(pl.col("nso") == 0).then(2) \
        .when((pl.col("ncc") + pl.col("ncf") == pl.col("nco"))).then(3).when(pl.col("k_ssim") >= 0.5).then(4).otherwise(5)
    x = x.with_columns(kind=kind)
    x = x.select("s", "c", *[(pl.col("kind") == i).cast(pl.UInt8).alias(n) for i, n in enumerate(["k_sub", "k_fill", "k_add", "k_swap", "k_typo", "k_rare"])],
                 pl.when(pl.col("nco") == 0).then(1.0).otherwise(pl.col("k_ssim")).cast(pl.Float32).alias("k_ssim"),
                 pl.col("nso").cast(pl.UInt8).alias("k_nso"), pl.col("nco").cast(pl.UInt8).alias("k_nco"),
                 ((pl.col("a1") == pl.col("a2")) & (pl.col("a1") != "")).cast(pl.UInt8).alias("k_addr_eq"),
                 ((pl.col("t2").list.len() == 1) & (pl.col("t2").list.first().str.len_chars() >= 6) & ~pl.col("t2").list.first().is_in(seen)
                  & pl.col("t2").list.first().str.contains(r"^[a-z]+$")).fill_null(False).cast(pl.UInt8).alias("k_coin"),
                 ((pl.col("t2").list.len() == 1) & (pl.col("t1").list.len() >= 2) & (pl.col("t2").list.first() == pl.col("init"))).fill_null(False).cast(pl.UInt8).alias("k_init"))
    res.append(x.with_columns(country=pl.lit(cc)))
    print(f"  {fp.split('/')[-1]} {x.height} rows {time.time() - t0:.0f}s", flush=True)
pl.concat(res).write_parquet(out)
print("done", out, time.time() - t0)
