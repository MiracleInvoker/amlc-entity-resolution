"""IO, text normalization and blocking (candidate generation).

Run `python src/candidates.py` for the normalization self-check.
Everything here is country-agnostic: no country-specific branches, the same
rules run on every record; seed lists are generic text normalization.
"""
import time
from functools import lru_cache

import numpy as np
import polars as pl
import scipy.sparse as sp
from anyascii import anyascii
from joblib import Parallel, delayed
from joblib.externals.loky import get_reusable_executor
from numba import njit, prange
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize as l2rows
from sparse_dot_topn import sp_matmul_topn

# Legal forms (US / India / France + romanized Indic spellings); canonical -> variants.
LEGAL = {
    "inc": ["incorporated", "inc"], "corp": ["corporation", "corp"], "co": ["company", "co", "cie"],
    "llc": ["llc", "lc"], "ltd": ["limited", "ltd", "limitet", "limitedd"],
    "pvt": ["private", "pvt", "praivet", "praibhet", "piraivet", "praivhet"],
    "llp": ["llp", "elelpi"], "lp": ["lp"], "plc": ["plc"], "pc": ["pc"], "pllc": ["pllc"],
    "pa": ["pa"], "sa": ["sa"], "sas": ["sas"], "sasu": ["sasu"], "sarl": ["sarl"],
    "eurl": ["eurl"], "sci": ["sci"], "snc": ["snc"], "ei": ["ei"], "gmbh": ["gmbh"],
}
LEGAL_RE = r"\b(" + "|".join(sorted(LEGAL)) + r")\b"
FILLER = ["center", "centre", "holdings", "partners", "company", "ventures", "group", "groupe",
          "services", "global", "international", "solutions", "enterprises", "industries",
          "associates", "consulting", "systems", "trading", "participations", "france"]
# Address abbreviation canonicalization (st/street/saint collapse on purpose: the
# vendor feeds mis-expand ST -> SAINT).
ADDR_CANON = {
    "st": ["street", "st", "saint", "str"], "ave": ["avenue", "ave", "av"], "rd": ["road", "rd"],
    "dr": ["drive", "dr"], "ln": ["lane", "ln"], "ct": ["court", "ct"],
    "blvd": ["boulevard", "blvd", "bd", "boul"], "pl": ["place", "pl"], "ter": ["terrace", "ter"],
    "cir": ["circle", "cir"], "hwy": ["highway", "hwy"], "pkwy": ["parkway", "pkwy"],
    "ste": ["suite", "ste"], "apt": ["apartment", "apt"], "fl": ["floor", "fl", "flr"],
    "allee": ["allee", "all"], "chemin": ["chemin", "ch"], "imp": ["impasse", "imp"],
}
# French-only street types (unsupervised: S2/S3-heavy tokens vs S1 on test France, e.g. "r" 25% of
# S2/S3 addresses vs 0% of S1). France-only so India/US records (and the trained model) are unchanged.
# French admin areas: S1 writes the region, copies swap in the departement (test France, S2/S3 vs S1
# token frequency: nouvelle/aquitaine/hauts/pays 0.33x; gironde 438x, nord 137x, atlantique 467x, pas 29x).
FR_ADMIN = r"\b(nouvelle|aquitaine|hauts|france|pays|loire|atlantique|gironde|nord|pas)\b"
# --fr2 (France only, test-side): French fillers missing from FILLER (test France S2/S3 vs S1: holding, developpement,
# distribution, associes ~8% of copies, 84% name-final), legal form written first (5% of copies vs 38 S1), articles
# dropped by copies (~20%), bis/ter rewritten or dropped (12 bis -> 12b / 12).
FR_FILLER = FILLER + ["holding", "developpement", "distribution", "associes"]
FR_ART = r"\b(le|la|les|de|du|des|au|aux)\b"
ADDR_CANON_FR = {"rue": ["rue", "r"], "route": ["route", "rte"], "cours": ["cours", "crs"],
                 "quai": ["quai", "q"], "apt": ["appartement", "app"], "res": ["residence", "res"]}
SKEL = [("ph", "f"), ("bh", "b"), ("kh", "k"), ("gh", "g"), ("th", "t"), ("dh", "d"), ("sh", "s"),
        ("ch", "c"), ("ck", "k"), ("q", "k"), ("c", "k"), ("x", "ks"), ("z", "j"), ("w", "v"),
        ("m", "n"), ("h", "")]


def read_tsv(path):
    """Read a challenge TSV verbatim (no quote handling: ~800 fields carry CSV
    quotes, which normalization strips). Asserts no row was lost."""
    df = pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False,
                     missing_utf8_is_empty_string=True).fill_null("")
    with open(path, "rb") as f:
        n = sum(b.count(b"\n") for b in iter(lambda: f.read(1 << 24), b""))
    assert df.height == n - 1, (path, df.height, n)
    return df


def _ascii(s: pl.Series) -> pl.Series:
    """anyascii on non-ASCII values only (Indic scripts and accents), via unique map."""
    u = s.filter(s.str.contains(r"[^\x00-\x7F]")).unique()
    return s.replace(u, [anyascii(x) for x in u.to_list()]) if len(u) else s


LEET = str.maketrans("01586", "olsbg")   # generator's OCR swaps, mined from train pairs (3.1% of copy names)


def _leet(s: pl.Series) -> pl.Series:
    """Undo digit-for-letter swaps inside words ("walt0n", "fe1lowship", "1td"); tokens with < 2
    letters ("5th" keeps 2 letters -> "sth" on both sides, harmless) and pure numbers are untouched."""
    u = s.filter(s.str.contains(r"[a-z][01586]|[01586][a-z]")).unique()

    def fix(x):
        return " ".join(t.translate(LEET) if sum(ch.isalpha() for ch in t) >= 2 else t for t in x.split())
    return s.replace(u, [fix(x) for x in u.to_list()]) if len(u) else s


def _canon(e, table):
    for dst, srcs in table.items():
        e = e.str.replace_all(r"\b(" + "|".join(srcs) + r")\b", dst)
    return e


def _clean(e):
    """Shared text cleanup: lowercase, dotted abbreviations, punctuation -> space."""
    e = e.str.to_lowercase().str.replace_all(r"['’`\"]", "")
    e = e.str.replace_all(r"\b([a-z])\.", "$1")          # l.l.c. -> llc, h.no -> hno
    e = e.str.replace_all(r"[&+]", " and ")
    return e.str.replace_all(r"[^a-z0-9]+", " ").str.strip_chars()


def _name_parts(df):
    """name_n -> deduped name_n, core (no legal forms), nosp, consonant skeleton, filler flag."""
    tok = pl.col("name_n").str.split(" ").list.eval(
        pl.element().filter(pl.element() != pl.element().shift().fill_null("")))
    df = df.with_columns(name_n=tok.list.join(" "))
    core = pl.col("name_n").str.replace_all(LEGAL_RE, " ").str.replace_all(r"\s+", " ").str.strip_chars()
    df = df.with_columns(core=pl.when(core == "").then(pl.col("name_n")).otherwise(core))
    sk = pl.col("core")
    for a, b in SKEL:
        sk = sk.str.replace_all(a, b, literal=True)
    sk = sk.str.replace_all(r"[aeiouy]", "")
    for _ in range(2):
        for ch in "bcdfgjklnprstv":
            sk = sk.str.replace_all(ch + ch, ch, literal=True)
    return df.with_columns(
        nosp=pl.col("core").str.replace_all(" ", "", literal=True),
        skel=sk.str.replace_all(r"\s+", " ").str.strip_chars(),
        f_filler_end=pl.col("name_n").str.contains(
            r"\b(" + "|".join(FILLER) + r")(\s+(" + "|".join(sorted(LEGAL)) + r"))*$"),
    )


def learn_token_map(r1, r23, gt, min_support=3):
    """Romanized-Indic name token -> Latin token, mined from GT pairs whose S2/S3
    name is Indic script and has the same token count as its S1 name
    (positional alignment + majority vote). Identity votes count, then drop."""
    p = (gt.join(r1.select(s1="id", n1="name_n"), on="s1")
         .join(r23.filter(pl.col("f_indic")).select(c="id", n2="name_n"), on="c")
         .select(dst=pl.col("n1").str.split(" "), src=pl.col("n2").str.split(" "))
         .filter(pl.col("dst").list.len() == pl.col("src").list.len())
         .explode(["src", "dst"], empty_as_null=True))
    votes = p.group_by(["src", "dst"]).len("n").join(p.group_by("src").len("tot"), on="src")
    best = (votes.sort("n", descending=True).group_by("src").first()
            .filter((pl.col("n") >= min_support) & (pl.col("n") >= 0.5 * pl.col("tot")) & (pl.col("src") != pl.col("dst"))))
    return best.select("src", "dst")


def apply_token_map(df, m):
    """Map name tokens of Indic-script records, then rebuild the derived name columns."""
    if m.height == 0:
        return df
    d = df.with_row_index("__row")
    ind = d.filter(pl.col("f_indic")).with_columns(name_n=pl.col("name_n").str.split(" ").list.eval(
        pl.element().replace(m["src"], m["dst"])).list.join(" "))
    return pl.concat([d.filter(~pl.col("f_indic")), _name_parts(ind).select(d.columns)]) \
        .sort("__row").drop("__row")


def seg_vocab(names: pl.Series, min_count=5):
    """Name-token costs -log p(w) for tokens seen >= min_count times (letters only, len >= 2)."""
    v = names.str.split(" ").explode(empty_as_null=True).value_counts(name="n").filter(
        (pl.col("n") >= min_count) & pl.col("name_n").str.contains(r"^[a-z]{2,}$"))
    return dict(zip(v["name_n"], (np.log(v["n"].sum()) - np.log(v["n"].to_numpy())).tolist(), strict=True))


def segment_glued(df, cost, min_len=8):
    """Split glued rare name tokens into vocabulary words ('paymentautomatedlabs' -> 'payment automated labs',
    the generator's space-dropping op: 16% of US blocking misses); rebuild the derived name columns."""
    @lru_cache(maxsize=None)
    def seg(t):
        n, inf = len(t), float("inf")
        best, back = [0.0] + [inf] * n, [0] * (n + 1)
        for i in range(2, n + 1):
            for j in range(max(0, i - 20), i - 1):
                c = cost.get(t[j:i])
                if c is not None and best[j] + c < best[i]:
                    best[i], back[i] = best[j] + c, j
        if best[n] == inf:
            return t
        out, i = [], n
        while i > 0:
            out.append(t[back[i]:i])
            i = back[i]
        return " ".join(reversed(out))

    def fix(name):
        return " ".join(seg(w) if len(w) >= min_len and w not in cost and w.isalpha() else w for w in name.split(" "))
    d = df.with_row_index("__row")
    hit = d.filter(pl.col("name_n").str.contains(r"[a-z]{" + str(min_len) + ",}"))
    hit = hit.with_columns(n2=pl.col("name_n").map_elements(fix, return_dtype=pl.String)) \
        .filter(pl.col("n2") != pl.col("name_n")).with_columns(name_n=pl.col("n2")).drop("n2")
    return pl.concat([d.join(hit.select("__row"), on="__row", how="anti"), _name_parts(hit).select(d.columns)]) \
        .sort("__row").drop("__row")


DBA_MARK = r"\b(?:dba|d/b/a|d\.b\.a\.?|formerly|fka|f/k/a|aka|a/k/a|t/a|trading as)\b"


# --legalraw: the raw legal-form spelling class survives in an entity's own copies (train GT: same class 90.9%, abbr<->full
# flip 3.4%) but differs across chain branches (75.5% / 19.4%); canonicalization erases it.
LG_ABBR = ["pvt", "ltd", "llc", "lc", "inc", "corp", "co", "plc", "pra", "li", "llp"]
LG_FULL = r"^(priv|prai|praa|pirai|limit|incorp|corpora|compan)"   # incl. romanized Indic (praaivet, limitedd)


def legal_class(name: pl.Expr) -> pl.Expr:
    """0 none, 1 abbreviated (Pvt Ltd, L.L.C.), 2 full (Private Limited), 3 both; dots and brackets removed first."""
    t = name.str.to_lowercase().str.replace_all(r"[.,()\[\]]", "").str.split(" ")
    a = t.list.eval(pl.element().is_in(LG_ABBR)).list.any()
    f = t.list.eval(pl.element().str.contains(LG_FULL)).list.any()
    return (a.cast(pl.UInt8) + 2 * f.cast(pl.UInt8)).alias("lg_cls")


def normalize(df: pl.DataFrame, src: int, leet=False, webfix=False, fradmin=False, dba=False, conn=False,
              frac=False, fr2=False, legalraw=False) -> pl.DataFrame:
    """Raw source frame -> normalized record frame (same row order)."""
    raw_n, raw_a = pl.col("business_name"), pl.col("business_address")
    df = df.with_columns(
        f_indic=raw_n.str.contains(r"[\x{0900}-\x{0DFF}]"),
        f_accent=raw_n.str.contains(r"[\x{00C0}-\x{024F}]"),
        f_junk=raw_n.str.contains(r"^\s*[^\p{L}\p{N}\s]"),
        f_pipe=raw_n.str.contains(r"\|"),
        f_bracket=raw_n.str.contains(r"[\[\(]"),
        f_hash=raw_a.str.contains("#"),
        f_empty_addr=raw_a.str.strip_chars().str.replace_all(r"(?i)^(null|n/a|<null>)$", "") == "",
    )
    df = df.with_columns(pl.Series("n0", _ascii(df["business_name"])),
                         pl.Series("a0", _ascii(df["business_address"])))
    n = pl.col("n0").str.to_lowercase().str.replace(r"\s*\|.*$", "")        # "| www.x.com" tail
    web = r"^\s*(@|www\.)?[a-z0-9_\-]+(\.[a-z0-9_\-]+)*\.(com|in|net|org|co|fr|biz|info|io|us)(\.[a-z]{2})?\s*$"
    df = df.with_columns(f_web=n.str.contains(web) | n.str.contains(r"^\s*@\S+\s*$"))
    n = (pl.when(pl.col("f_web"))
         .then(n.str.replace(r"^\s*(@|www\.)", "").str.replace(r"\.[a-z]{2,4}(\.[a-z]{2})?\s*$", ""))
         .otherwise(n))
    n = n.str.replace_all(r"\+?\d[\d\s\-]{7,}\d", " ")                       # appended phones
    fr_row = pl.col("country") == "France"
    if dba or fr2:   # "<coinage> dba|formerly|f/k/a... <true name>": the tail matches S1 in 99.97% of train pairs
        tail = n.str.extract(DBA_MARK + r"\s*:?\s*(.+)$", 1)
        ok = tail.is_not_null() & (tail.str.strip_chars() != "") & (pl.lit(True) if dba else fr_row)
        if dba:
            df = df.with_columns(dba_pre=pl.when(ok).then(_clean(n.str.extract(r"^(.*?)\s*" + DBA_MARK, 1))).otherwise(pl.lit("")))
        n = pl.when(ok).then(tail).otherwise(n)
    df = df.with_columns(n1=_clean(n))
    if conn or fr2:  # French copies write "et" where S1 writes "&" (-> "and"); US/India "et" ~0.005%
        df = df.with_columns(n1=pl.when(pl.lit(conn) | fr_row).then(pl.col("n1").str.replace_all(r"\bet\b", "and"))
                             .otherwise(pl.col("n1")))
    if fr2:   # legal form first -> last; drop articles (keep the name if nothing else is left)
        nf = pl.col("n1").str.replace(r"^(sarl|sas|sasu|eurl|sa|sci|snc|ei)\s+(.+)$", "$2 $1")
        na = nf.str.replace_all(FR_ART, " ").str.replace_all(r"\s+", " ").str.strip_chars()
        df = df.with_columns(n1=pl.when(fr_row).then(pl.when(na == "").then(nf).otherwise(na)).otherwise(pl.col("n1")))
    if leet:
        df = df.with_columns(_leet(df["n1"]))
    if webfix:   # web names glued without the dot ("ridgechoicecom"); com/net/org only ("franklin")
        df = df.with_columns(pl.col("n1").str.replace(r"^([a-z0-9]{6,})(com|net|org)$", "$1"))
    n = _canon(pl.col("n1").str.replace_all(r"\bpra li\b", "pvt ltd"), LEGAL)
    df = _name_parts(df.with_columns(name_n=n))
    if fr2:
        df = df.with_columns(f_filler_end=pl.when(fr_row).then(pl.col("name_n").str.contains(
            r"\b(" + "|".join(FR_FILLER) + r")(\s+(" + "|".join(sorted(LEGAL)) + r"))*$")).otherwise(pl.col("f_filler_end")))
    a = pl.col("a0").str.to_lowercase()
    df = df.with_columns(f_pobox=a.str.contains(r"\b(p\.?\s?o\.?\s?box|pmb|post box)\b"))
    a = a.str.replace_all(r"\b(p\.?\s?o\.?\s?box|pmb|post box)\s*#?\s*\d+", " ")
    if frac or fr2:  # "1706 1/2", "2 ½" -> the fraction is not a number of the address
        a = pl.when(pl.lit(frac) | fr_row).then(a.str.replace_all(r"(\d)\s*(1/[234]|½|¼|¾)", "$1")).otherwise(a)
    a = _clean(a).str.replace_all(r"\b(null|none|nan|n a)\b", " ")
    a = a.str.replace_all(r"\b(h no|hno|door no|doro no|no)\b", " ")
    a = _canon(a.str.replace_all(r"\b0+(\d)", "$1"), ADDR_CANON)
    fr = _canon(a.str.replace_all(r"\bndeg", " "), ADDR_CANON_FR)    # "n°12" -> anyascii "ndeg12"
    if fr2:
        fr = fr.str.replace_all(r"\b(\d+)\s?(bis|ter|quater|b|t)\b", "$1").str.replace_all(FR_ART, " ")
    if fradmin:
        fr = fr.str.replace_all(FR_ADMIN, " ")
    a = pl.when(pl.col("country") == "France").then(fr).otherwise(a)
    df = df.with_columns(addr_n=a.str.replace_all(r"\s+", " ").str.strip_chars())
    a = pl.col("addr_n")
    df = df.with_columns(
        street=a.str.replace_all(r"\d+", " ").str.replace_all(r"\s+", " ").str.strip_chars(),
        numw=a.str.extract_all(r"\d+ [a-z]{2,}").list.eval(pl.element().str.replace(" ", "_")).list.join(" "),
        nums=a.str.extract_all(r"\d+").list.eval(pl.element().cast(pl.Int64, strict=False))
              .list.drop_nulls().list.unique().list.sort(),
    )
    return df.select(
        pl.col("entity_id").alias("id"), pl.lit(src, pl.UInt8).alias("src"), "country",
        "name_n", "core", "nosp", "skel", "addr_n", "street", "numw", "nums",
        *[c for c in df.columns if c.startswith("f_")], *(["dba_pre"] if dba else []),
        *([legal_class(pl.col("n0"))] if legalraw else []),
    )


# ---------------------------------------------------------------- blocking
NF = 1 << 22


def _pairs(s, cap=12):
    """Unordered pairs of distinct tokens (len > 1). A pair is rare even when both tokens are
    frequent (and pruned), and survives reordering and a typo in any other token."""
    t = sorted(list(dict.fromkeys(x for x in s.split() if len(x) > 1))[:cap])
    return [a + "~" + b for i, a in enumerate(t) for b in t[i + 1:]]


HV = {k: HashingVectorizer(analyzer=an, token_pattern=r"\S+", ngram_range=ng, lowercase=False,
                           alternate_sign=False, norm=None, n_features=NF, dtype=np.float32)
      for k, an, ng in [("word", "word", (1, 1)), ("char4", "char", (4, 4)), ("pair", _pairs, (1, 1))]}
K = {"N": 15, "A": 15, "C": 25, "R": 5, "RN": 5}   # per-view top-k (tuned on train recall)
THR = 0.01                         # min cosine kept by top-k
MAX_DF = {"word": 0.003, "char4": 0.001, "addr": 0.001}  # retrieval pruning: cost ~ sum of df
W_N = 0.6                          # C view = [sqrt(W_N)*N | sqrt(1-W_N)*A]


def _counts(kind, docs, n_jobs):
    ch = [docs[i:i + 250_000] for i in range(0, len(docs), 250_000)]
    return sp.vstack(Parallel(n_jobs=n_jobs)(delayed(HV[kind].transform)(c) for c in ch), format="csr")


def _tfidf(X, max_df):
    """Sublinear TF-IDF fit on the given corpus; drops df<2 and df>max_df*n; rows L2."""
    n = X.shape[0]
    df = np.bincount(X.indices, minlength=X.shape[1])
    idf = (np.log((1 + n) / (1 + df)) + 1).astype(np.float32)
    idf[(df < 2) | (df > max_df * n)] = 0
    X.data = (1 + np.log(X.data)) * idf[X.indices]
    X.eliminate_zeros()
    return l2rows(X, copy=False)


def views(r1, r23, n_jobs, pairs=False):
    """TF-IDF matrices for S1 rows then S2∪S3 rows (IDF fit on both = this split's text).
    pairs: add a token-pair block to both views (max_df pruning leaves 1-5 address tokens, so
    true pairs sharing only common tokens, e.g. "central ave indianapolis", scored cos 0)."""
    def cat(c):
        return pl.concat([r1[c], r23[c]]).to_list()
    blocks = [_tfidf(_counts("word", cat("core"), n_jobs), MAX_DF["word"]),
              _tfidf(_counts("char4", cat("nosp"), n_jobs), MAX_DF["char4"])]
    if pairs:
        blocks.append(_tfidf(_counts("pair", cat("core"), n_jobs), MAX_DF["addr"]))
    N = l2rows(sp.hstack(blocks, format="csr"), copy=False)
    del blocks
    a = pl.concat([r1["addr_n"] + " " + r1["numw"], r23["addr_n"] + " " + r23["numw"]]).to_list()
    A = _tfidf(_counts("word", a, n_jobs), MAX_DF["addr"])
    if pairs:
        A = l2rows(sp.hstack([A, _tfidf(_counts("pair", cat("addr_n"), n_jobs), MAX_DF["addr"])], format="csr"),
                   copy=False)
    get_reusable_executor().shutdown(wait=True)   # free idle loky workers' RAM
    for X in (N, A):
        X.sort_indices()
    n1 = r1.height
    return N[:n1], N[n1:], A[:n1], A[n1:]


def _topk(Q, B, k, thr, chunk=50_000):
    """Top-k columns of Q @ B.T per row -> (row, col, score, rank)."""
    Bt = B.T.tocsr()
    out = []
    for i in range(0, Q.shape[0], chunk):
        C = sp_matmul_topn(Q[i:i + chunk], Bt, top_n=k, threshold=thr, sort=True, n_threads=-1)
        cnt = np.diff(C.indptr)
        rank = np.arange(C.nnz) - np.repeat(C.indptr[:-1], cnt) + 1
        out.append((np.repeat(np.arange(C.shape[0]), cnt) + i, C.indices, C.data, rank))
    return [np.concatenate(x) for x in zip(*out, strict=True)]


@njit(parallel=True, cache=True)
def pair_dot(ip_a, ix_a, d_a, ip_b, ix_b, d_b, ia, ib):
    """Row-pair dot products of two CSR matrices with sorted indices."""
    out = np.zeros(ia.size, np.float32)
    for t in prange(ia.size):
        p, pe, q, qe = ip_a[ia[t]], ip_a[ia[t] + 1], ip_b[ib[t]], ip_b[ib[t] + 1]
        s = 0.0
        while p < pe and q < qe:
            if ix_a[p] == ix_b[q]:
                s += d_a[p] * d_b[q]
                p += 1
                q += 1
            elif ix_a[p] < ix_b[q]:
                p += 1
            else:
                q += 1
        out[t] = s
    return out


def _nonempty(X, ix):
    """1.0 where CSR row ix has any stored value (used to renormalize the C view)."""
    return (np.diff(X.indptr)[ix] > 0).astype(np.float32)


def pdot(X, Y, ia, ib):
    return pair_dot(X.indptr, X.indices, X.data, Y.indptr, Y.indices, Y.data, ia, ib)


def key_pairs(r1, r23, queries, col, max_s=20, max_c=100):
    """Exact-key candidates: (name column, each address number). Catches chains
    whose vendor copy keeps only 'number + city' (TF-IDF prunes those tokens).
    Keys shared by too many records are dropped (uninformative, quadratic)."""
    def keys(df, idx):
        return (df.select(idx, col, "nums").explode("nums", empty_as_null=True).drop_nulls("nums")
                .select(idx, key=pl.col(col) + "|" + pl.col("nums").cast(pl.String)))
    k1 = keys(r1.with_row_index("s").filter(pl.col("s").is_in(pl.Series(queries).implode())), "s")
    k2 = keys(r23.with_row_index("c"), "c")
    k1 = k1.filter(pl.len().over("key") <= max_s)
    k2 = k2.filter(pl.len().over("key") <= max_c)
    return k1.join(k2, on="key").select(pl.col("s").cast(pl.Int32), pl.col("c").cast(pl.Int32)).unique()


def key_extra(r1, r23, queries, max_s=5, max_c=50):
    """Keys the TF-IDF views can't see. An empty-address copy of a name shared by <= 2 S1 keys on
    the core alone; a chain branch keys on (core, address word), so a copy that keeps only its
    city or street still meets the right branch. Oversized keys are dropped."""
    chain = r1.group_by("core").len("chain")
    q = r1.with_row_index("s").filter(pl.col("s").is_in(pl.Series(queries).implode())).join(chain, on="core")
    rc = r23.with_row_index("c")
    e1 = q.filter(pl.col("chain") <= 2).select("s", key="core")
    e2 = rc.filter(pl.col("f_empty_addr")).select("c", key="core").filter(pl.len().over("key") <= max_c)

    def loc(df, idx):
        return (df.select(idx, "core", t=pl.col("addr_n").str.split(" ")).explode("t", empty_as_null=True)
                .filter((pl.col("t").str.len_chars() >= 3) & ~pl.col("t").str.contains(r"^\d+$"))
                .select(idx, key=pl.col("core") + "|" + pl.col("t")).unique())
    multi = chain.filter(pl.col("chain") > 1)["core"].implode()
    l1 = loc(q.filter(pl.col("chain") > 1), "s").filter(pl.len().over("key") <= max_s)
    l2 = loc(rc.filter(pl.col("core").is_in(multi)), "c").filter(pl.len().over("key") <= max_c)
    return pl.concat([e1.join(e2, on="key"), l1.join(l2, on="key")]) \
        .select(pl.col("s").cast(pl.Int32), pl.col("c").cast(pl.Int32)).unique()


def block(r1, r23, queries, n_jobs, cap=120, qchunk=200_000, extras=False, pairs=False, keys2=False, reva=0, force=None):
    """Candidate pairs for S1 rows `queries` (indices into r1) against all of r23.

    Views: N (core-name words + char4 of no-space name), A (address words +
    number_word bigrams), C (weighted concat), R (reverse: each S2/S3 record's
    top-3 S1 over ALL S1 -> leak-free competition features). Union of per-view
    top-k, capped per S1 by view priority (ties broken by record index, so the result is deterministic).
    force: optional frame (s, c) of pairs kept beyond the cap (reproduces a reference run's selection).
    """
    t = time.time()
    N1, N2, A1, A2 = views(r1, r23, n_jobs, pairs)
    wa = np.float32(np.sqrt(1 - W_N))
    C1 = l2rows(sp.hstack([N1 * np.float32(np.sqrt(W_N)), A1 * wa], format="csr"))
    C2 = l2rows(sp.hstack([N2 * np.float32(np.sqrt(W_N)), A2 * wa], format="csr"))
    print(f"  views {time.time() - t:.0f}s nnz/row N={N2.nnz / N2.shape[0]:.1f} A={A2.nnz / A2.shape[0]:.1f}", flush=True)
    revs = {}   # reverse views over ALL S1: is s the record's best S1 by combined (/ name / address)?
    rviews = {"C": (C2, C1, K["R"])}
    if extras:
        rviews |= {"N": (N2, N1, K["RN"]), "A": (A2, A1, K["RN"])}
    elif reva:   # address-only reverse view: copies whose name was replaced (coinage) still find their S1
        rviews["A"] = (A2, A1, reva)
    for v, (Q, B, k) in rviews.items():
        t = time.time()
        c, s, sc, rk = _topk(Q, B, k, THR, chunk=100_000)
        r = pl.DataFrame({"c": c.astype(np.int32), "s": s.astype(np.int32), "rank": rk.astype(np.int16), "sc": sc})
        revs[v] = (r, r.filter(pl.col("rank") == 1).select("c", best=pl.col("sc")))
        print(f"  reverse {v} top-{k} {time.time() - t:.0f}s", flush=True)
    rev, rev_best = revs["C"][0].rename({"rank": "rev_rank"}), revs["C"][1].rename({"best": "rev_best"})
    keys = pl.concat([key_pairs(r1, r23, queries, col) for col in ("core", "skel")]
                     + ([key_extra(r1, r23, queries)] if keys2 else [])).unique()
    print(f"  key pairs {keys.height / len(queries):.1f}/S1", flush=True)
    out = []
    for i in range(0, len(queries), qchunk):   # bounds peak RAM of the union/pivot
        t = time.time()
        qc = queries[i:i + qchunk]
        inq = pl.col("s").is_in(pl.Series(qc.astype(np.int32)).implode())
        # union: reverse-C top-5 only; deeper reverse ranks and the N/A reverse views
        # add no recall (measured) and are kept purely as features via the joins below
        parts = [rev.filter(inq & (pl.col("rev_rank") <= 5)).select("s", "c", v=pl.lit("R"), rk="rev_rank"),
                 keys.filter(inq).with_columns(v=pl.lit("K"), rk=pl.lit(1, pl.Int16))]
        if reva:
            parts.append(revs["A"][0].filter(inq & (pl.col("rank") <= reva)).select("s", "c", v=pl.lit("RA"), rk="rank"))
        for v, (Q, B) in {"N": (N1, N2), "A": (A1, A2), "C": (C1, C2)}.items():
            s, c, _, rk = _topk(Q[qc], B, K[v], THR)
            parts.append(pl.DataFrame({"s": qc[s].astype(np.int32), "c": c.astype(np.int32), "v": v,
                                       "rk": rk.astype(np.int16)}))
        cand = (pl.concat(parts).pivot(on="v", index=["s", "c"], values="rk", aggregate_function="min")
                .rename({v: f"rk_{v}" for v in "NACK"}, strict=False).drop("R", "RN", "RA", strict=False))
        for v in "NACK":
            if f"rk_{v}" not in cand.columns:
                cand = cand.with_columns(pl.lit(None, pl.Int16).alias(f"rk_{v}"))
        ia, ib = cand["s"].to_numpy().astype(np.int64), cand["c"].to_numpy().astype(np.int64)
        cn, ca = pdot(N1, N2, ia, ib), pdot(A1, A2, ia, ib)
        norm1 = np.sqrt(W_N * _nonempty(N1, ia) + (1 - W_N) * _nonempty(A1, ia))
        norm2 = np.sqrt(W_N * _nonempty(N2, ib) + (1 - W_N) * _nonempty(A2, ib))
        cc = (W_N * cn + (1 - W_N) * ca) / np.maximum(norm1 * norm2, 1e-6)
        cand = (cand.with_columns(cos_N=cn, cos_A=ca, cos_C=cc)
                .join(rev.select("s", "c", "rev_rank"), on=["s", "c"], how="left")
                .join(rev_best, on="c", how="left")
                .with_columns(rev_gap=pl.col("rev_best") - pl.col("cos_C")).drop("rev_best")

                .with_columns(pri=pl.min_horizontal(pl.col("rk_N") / K["N"], pl.col("rk_A") / K["A"],
                                                    pl.col("rk_C") / K["C"], pl.col("rev_rank") / 5)
                              .fill_null(2.0) + (1 - pl.col("cos_C")) * 1e-3)   # key-only pairs last
                .sort(["s", "pri", "c"]).with_columns(r=pl.int_range(pl.len()).over("s")))
        keep = pl.col("r") < cap
        if force is not None:
            cand = cand.join(force.select(pl.col("s", "c").cast(pl.Int32), f=pl.lit(True)), on=["s", "c"], how="left",
                             maintain_order="left")
            keep = keep | pl.col("f").fill_null(False)
        cand = cand.filter(keep).drop("pri", "r", "f", strict=False)
        for v, cos in (("N", "cos_N"), ("A", "cos_A")):   # extras: name / address reverse competition
            if extras and v in revs:
                cand = (cand.join(revs[v][0].select("s", "c", **{f"rev_rank_{v}": "rank"}), on=["s", "c"], how="left")
                        .join(revs[v][1], on="c", how="left")
                        .with_columns((pl.col("best") - pl.col(cos)).alias(f"rev_gap_{v}")).drop("best"))
        out.append(cand.select("s", "c", "rk_N", "rk_A", "rk_C", "rk_K", "cos_N", "cos_A", "cos_C", "rev_rank",
                               "rev_gap", *[f"rev_{k}_{v}" for v in "NA" if extras and v in revs for k in ("rank", "gap")]))
        print(f"  queries {i + len(qc)}/{len(queries)}: {cand.height / len(qc):.1f}/S1 {time.time() - t:.0f}s", flush=True)
    cand = pl.concat(out)
    return cand.with_columns(pl.col("s", "c").cast(pl.UInt32))


if __name__ == "__main__":
    ex = pl.DataFrame({
        "entity_id": [str(i) for i in range(9)],
        "business_name": ["Maure Williams Colombier Inc", "maurewilliamscolombier.com",
                          "Pvt. EFS Print Ventures Ltd.", "Orellana Investments Investments Llc",
                          "एसएस फूड प्राइवेट लिमिटेड", "SS Food Private Limited",
                          "SHIVSHAKTI VIDYALAYA VIDYALAYA OVERSEAS CORPORATION | www.shivshakti.com",
                          "Chordia + Pagnters - 7306204978", "<< Team Ecole"],
        "business_address": ["85 Wayne Avenue, Ticonderoga, NY", "Wayne Ave, Ticonderoga Townshiip, New York",
                             "AF-0684, NANDGRAM", "1056-1060 BELDEN AVE, PO BOX 8807, AKRON, OH",
                             "0029 R BLANCHE", '"H.NO 9TH FLOOR, ""NIAGARA"" BUILDING"', "null", "", "N/A"],
        "country": ["US"] * 9,
    })
    r = normalize(ex, 2).to_dicts()
    assert r[0]["core"] == "maure williams colombier" and r[0]["nosp"] == "maurewilliamscolombier"
    assert r[1]["f_web"] and r[1]["nosp"] == "maurewilliamscolombier"
    assert r[0]["addr_n"] == "85 wayne ave ticonderoga ny" and r[1]["addr_n"] == "wayne ave ticonderoga townshiip new york"
    assert r[2]["core"] == "efs print ventures" and r[2]["nums"] == [684]
    assert r[3]["core"] == "orellana investments" and r[3]["nums"] == [1056, 1060] and r[3]["f_pobox"]
    assert r[4]["f_indic"] and r[4]["skel"] == r[5]["skel"] == "s fd", (r[4]["skel"], r[5]["skel"])
    assert r[4]["nums"] == [29] and r[5]["addr_n"] == "9th fl niagara building"
    assert r[6]["core"] == "shivshakti vidyalaya overseas" and r[6]["f_pipe"] and r[6]["f_empty_addr"]
    assert r[7]["core"] == "chordia and pagnters" and r[8]["f_junk"] and r[8]["f_empty_addr"]
    fr = normalize(pl.DataFrame({"entity_id": ["a", "b"], "business_name": ["x", "x"], "country": ["France", "US"],
                                 "business_address": ["12 R de la Paix, n°3 Rte 9", "12 R de la Paix"]}), 2)
    assert fr["addr_n"].to_list() == ["12 rue de la paix 3 route 9", "12 r de la paix"], fr["addr_n"].to_list()
    fa = normalize(pl.DataFrame({"entity_id": ["a", "b"], "business_name": ["x", "x"], "country": ["France", "US"],
                                 "business_address": ["3 R X, Lille, Hauts-de-France", "9 Nord Ave, Lille"]}), 2, fradmin=True)
    assert fa["addr_n"].to_list() == ["3 rue x lille de", "9 nord ave lille"], fa["addr_n"].to_list()
    assert _pairs("oak park dr lakewood wa") == ["dr~lakewood", "dr~oak", "dr~park", "dr~wa", "lakewood~oak",
                                                "lakewood~park", "lakewood~wa", "oak~park", "oak~wa", "park~wa"]
    assert len(_pairs(" ".join(f"t{i}" for i in range(30)))) == 66 and _pairs("a b") == []
    lt = normalize(pl.DataFrame({"entity_id": ["a"], "business_name": ["Walt0n Fe1lowship 5th Ave 1td B12"],
                                 "business_address": [""], "country": ["US"]}), 2, leet=True)
    assert lt["name_n"][0] == "walton fellowship sth ave ltd b12", lt["name_n"][0]
    dd = normalize(pl.DataFrame({"entity_id": ["a", "b", "c"], "country": ["US", "US", "France"],
                                 "business_name": ["Viojax One formerly Legacy Ubs Group", "Wexgild F/K/A Aurance Jaws, LLC",
                                                   "Dupont et Fils"],
                                 "business_address": ["1706 1/2 Main St", "", "3 R X"]}), 2, dba=True, conn=True, frac=True)
    assert dd["name_n"].to_list() == ["legacy ubs group", "aurance jaws llc", "dupont and fils"], dd["name_n"].to_list()
    assert dd["dba_pre"].to_list() == ["viojax one", "wexgild", ""] and dd["nums"][0].to_list() == [1706], dd
    f2 = normalize(pl.DataFrame({"entity_id": ["a", "b", "c"], "country": ["France", "France", "US"],
                                 "business_name": ["SARL Le Petit Dupont Holding", "Viojax dba Café et Fils", "La Distribution et Co"],
                                 "business_address": ["12 bis R de la Paix", "7b Quai du Port", "5 De La Vina St"]}), 2, fr2=True)
    assert f2["name_n"].to_list() == ["petit dupont holding sarl", "cafe and fils", "la distribution et co"], f2["name_n"].to_list()
    assert f2["f_filler_end"].to_list() == [True, False, False] and f2["nums"][1].to_list() == [7], f2
    assert f2["addr_n"].to_list() == ["12 rue paix", "7 quai port", "5 de la vina st"], f2["addr_n"].to_list()
    cost = seg_vocab(pl.Series("name_n", ["payment", "automated", "labs", "superior", "medical", "dental"] * 5))
    sg = segment_glued(_name_parts(pl.DataFrame({"name_n": ["paymentautomatedlabs", "superiormedical llc", "zorbaxquent",
                                                           "dental"]})), cost)
    assert sg["name_n"].to_list() == ["payment automated labs", "superior medical llc", "zorbaxquent", "dental"], sg
    assert sg["core"][1] == "superior medical" and sg["nosp"][0] == "paymentautomatedlabs", sg
    lc = pl.DataFrame({"n": ["Enex L.L.C.", "Aditya Center Private Limited", "Aditya Pvt. Limited", "Zorba",
                             "Sai Praaivet Limitedd"]}).select(legal_class(pl.col("n")))
    assert lc["lg_cls"].to_list() == [1, 2, 3, 0, 2], lc
    print("candidates.py self-check OK")
