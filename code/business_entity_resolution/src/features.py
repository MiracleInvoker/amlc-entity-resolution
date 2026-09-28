"""Pair features for candidate (S1, S2/S3) pairs. Country-agnostic.

Token IDF, chain/tenant counts are fit on the split's own text (S1∪S2∪S3 of
the country) -- unsupervised, so they adapt to unseen countries.
"""
import numpy as np
import polars as pl
from numba import njit, prange
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler
from rapidfuzz.process import cpdist

FLAGS = ["f_indic", "f_accent", "f_junk", "f_pipe", "f_bracket", "f_hash", "f_empty_addr",
         "f_web", "f_filler_end", "f_pobox"]


def token_csr(r1, r23, col):
    """Sorted unique token ids per row (S1 rows first, then S2∪S3) + smooth IDF."""
    n = r1.height + r23.height
    tok = (pl.concat([r1.select(col), r23.select(col)]).with_row_index("row")
           .select("row", t=pl.col(col).str.split(" ")).explode("t", empty_as_null=True)
           .filter(pl.col("t").is_not_null() & (pl.col("t") != "")).unique(["row", "t"]))
    n1 = r1.height
    vocab = tok.group_by("t").agg(df=pl.len(), df1=(pl.col("row") < n1).sum()).with_row_index("tid")
    idf = (np.log((1 + n) / (1 + vocab["df"].to_numpy())) + 1).astype(np.float32)
    df1 = vocab["df1"].to_numpy()
    # injection: how over-represented a token is in the vendor copies vs the clean
    # reference (generator filler / noise tokens) -- label-free, adapts per country
    inj = (np.log((vocab["df"].to_numpy() - df1 + 1) / (n - n1 + 1)) - np.log((df1 + 1) / (n1 + 1))).astype(np.float32)
    tok = tok.join(vocab.select("t", "tid"), on="t").sort(["row", "tid"])
    cnt = np.bincount(tok["row"].to_numpy(), minlength=n)
    ip = np.zeros(n + 1, np.int64)
    np.cumsum(cnt, out=ip[1:])
    return ip, tok["tid"].to_numpy().astype(np.int32), idf, inj


@njit(parallel=True, cache=True)
def tok_feats(ip, ix, idf, ia, ib):
    """IDF coverage both ways, max IDF of one-sided tokens, # c-only tokens, common IDF."""
    out = np.full((ia.size, 6), np.nan, np.float32)
    for t in prange(ia.size):
        p, pe, q, qe = ip[ia[t]], ip[ia[t] + 1], ip[ib[t]], ip[ib[t] + 1]
        wa = wb = wc = ma = mb = 0.0
        nb = 0
        while p < pe or q < qe:
            if q >= qe or (p < pe and ix[p] < ix[q]):
                w = idf[ix[p]]
                wa += w
                ma = max(ma, w)
                p += 1
            elif p >= pe or ix[q] < ix[p]:
                w = idf[ix[q]]
                wb += w
                mb = max(mb, w)
                nb += 1
                q += 1
            else:
                wc += idf[ix[p]]
                p += 1
                q += 1
        if wa + wc > 0:
            out[t, 0] = wc / (wa + wc)
            out[t, 2] = ma
        if wb + wc > 0:
            out[t, 1] = wc / (wb + wc)
            out[t, 3] = mb
            out[t, 4] = nb
        out[t, 5] = wc
    return out


@njit(parallel=True, cache=True)
def inj_feats(ip, ix, inj, ia, ib):
    """Max injection score of s-only / c-only tokens, sum of positive c-only injection."""
    out = np.full((ia.size, 3), np.nan, np.float32)
    for t in prange(ia.size):
        p, pe, q, qe = ip[ia[t]], ip[ia[t] + 1], ip[ib[t]], ip[ib[t] + 1]
        ms, mc, sc = -1e9, -1e9, 0.0
        while p < pe or q < qe:
            if q >= qe or (p < pe and ix[p] < ix[q]):
                ms = max(ms, inj[ix[p]])
                p += 1
            elif p >= pe or ix[q] < ix[p]:
                mc = max(mc, inj[ix[q]])
                sc += max(inj[ix[q]], 0.0)
                q += 1
            else:
                p += 1
                q += 1
        if ms > -1e9:
            out[t, 0] = ms
        if mc > -1e9:
            out[t, 1] = mc
        out[t, 2] = sc
    return out


@njit(cache=True)
def _digits(x, buf):
    n = 0
    while True:
        buf[n] = x % 10
        n += 1
        x //= 10
        if x == 0:
            break
    return n


@njit(cache=True)
def _digit_lev(a, b):
    """Levenshtein distance between the decimal digit strings of two ints."""
    da, db = np.empty(20, np.int64), np.empty(20, np.int64)
    na, nb = _digits(a, da), _digits(b, db)
    prev = np.arange(nb + 1)
    cur = np.empty(nb + 1, np.int64)
    for i in range(1, na + 1):
        cur[0] = i
        for j in range(1, nb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (da[na - i] != db[nb - j]))
        prev, cur = cur, prev
    return prev[nb], na - nb


@njit(parallel=True, cache=True)
def num_feats(ip, v, first, ia, ib):
    """Set-based house/unit/PIN number agreement.

    n_s, n_c, |∩|, first S1 number found in c, min |x-y| and min |x-y|/max(x,y)
    over unmatched pairs (near-miss numbers = the distractor signature).
    """
    out = np.full((ia.size, 14), np.nan, np.float32)
    for t in prange(ia.size):
        p0, pe, q0, qe = ip[ia[t]], ip[ia[t] + 1], ip[ib[t]], ip[ib[t] + 1]
        out[t, 0] = pe - p0
        out[t, 1] = qe - q0
        inter = 0
        p, q = p0, q0
        while p < pe and q < qe:
            if v[p] == v[q]:
                inter += 1
                p += 1
                q += 1
            elif v[p] < v[q]:
                p += 1
            else:
                q += 1
        out[t, 2] = inter
        f = first[ia[t]]
        if f >= 0 and qe > q0:
            hit = 0.0
            for q in range(q0, qe):
                if v[q] == f:
                    hit = 1.0
            out[t, 3] = hit
        best, rel = 1e18, 1e18
        for p in range(p0, pe):
            for q in range(q0, qe):
                if v[p] != v[q]:
                    d = abs(v[p] - v[q])
                    best = min(best, d)
                    r = d / max(v[p], v[q])
                    rel = min(rel, r)
        if best < 1e18:
            out[t, 4] = best
            out[t, 5] = rel
        best, rel = 1e18, 1e18   # unmatched numbers only (the v1 pair above mixes in matched ones)
        adj, trn = 0.0, 0.0      # distractor arithmetic: neighbour parcel (+-1/2), dropped last digit(s)
        for p in range(p0, pe):
            in_c = False
            for q in range(q0, qe):
                if v[q] == v[p]:
                    in_c = True
            if in_c:
                continue
            for q in range(q0, qe):
                in_s = False
                for p2 in range(p0, pe):
                    if v[p2] == v[q]:
                        in_s = True
                if in_s:
                    continue
                d = abs(v[p] - v[q])
                best = min(best, d)
                if d <= 2:
                    adj = 1.0
                if (v[q] > 0 and (v[p] // 10 == v[q] or v[p] // 100 == v[q])) or \
                        (v[p] > 0 and (v[q] // 10 == v[p] or v[q] // 100 == v[p])):
                    trn = 1.0
                r = d / max(v[p], v[q], 1)
                if r < rel:
                    rel = r
                    lev, dlen = _digit_lev(v[p], v[q])
                    out[t, 10] = lev
                    out[t, 11] = dlen
        if best < 1e18:
            out[t, 6] = best
            out[t, 7] = rel
            out[t, 12] = adj
            out[t, 13] = trn
        fc = first[ib[t]]
        if f >= 0 and fc >= 0:
            out[t, 8] = 1.0 if f == fc else 0.0
            out[t, 9] = abs(f - fc)
    return out


def num_csr(r1, r23):
    nums = pl.concat([r1["nums"], r23["nums"]])
    ip = np.zeros(len(nums) + 1, np.int64)
    np.cumsum(nums.list.len().fill_null(0).to_numpy(), out=ip[1:])
    first = pl.concat([r1["addr_n"], r23["addr_n"]]).str.extract(r"(\d+)").cast(pl.Int64, strict=False)
    return ip, nums.explode(empty_as_null=True).drop_nulls().to_numpy().astype(np.int64), first.fill_null(-1).to_numpy()


@njit(cache=True)
def _minus(ip, v, x, y):
    """Sorted numbers of record x that are not in record y."""
    out = np.empty(ip[x + 1] - ip[x], np.int64)
    n, q = 0, ip[y]
    for p in range(ip[x], ip[x + 1]):
        while q < ip[y + 1] and v[q] < v[p]:
            q += 1
        if q == ip[y + 1] or v[q] != v[p]:
            out[n] = v[p]
            n += 1
    return out[:n]


@njit(cache=True)
def _count_in(a, ip, v, y):
    """How many of the sorted values a occur in record y."""
    n, q = 0, ip[y]
    for x in a:
        while q < ip[y + 1] and v[q] < x:
            q += 1
        if q < ip[y + 1] and v[q] == x:
            n += 1
    return n


@njit(parallel=True, cache=True)
def cons_feats(ip, v, s, c, p, off, thr):
    """Pairs grouped by S1 ([off[g], off[g+1])): does c's number deviation from S1 recur in the
    S1's other likely copies (p >= thr)? S1 is a noisy view too, so true copies share its
    deviations (72% on train), while distractors deviate alone (4%). NaN = c has no deviation."""
    out = np.full((s.size, 3), np.nan, np.float32)
    for g in prange(off.size - 1):
        a, b = off[g], off[g + 1]
        for i in range(a, b):
            dev = _minus(ip, v, c[i], s[i])      # numbers only in c
            miss = _minus(ip, v, s[i], c[i])     # numbers only in S1
            twin, corr, omit = 0.0, 0.0, 0.0
            for j in range(a, b):
                if j == i or p[j] < thr:
                    continue
                if dev.size > 0:
                    dj = _minus(ip, v, c[j], s[j])
                    if dj.size == dev.size and np.all(dj == dev):
                        twin = max(twin, p[j])
                    corr = max(corr, _count_in(dev, ip, v, c[j]) / dev.size)
                if miss.size > 0:   # the other copy lacks S1's number as well -> S1 noise
                    omit = max(omit, (miss.size - _count_in(miss, ip, v, c[j])) / miss.size)
            if dev.size > 0:
                out[i, 0] = twin
                out[i, 1] = corr
            if miss.size > 0:
                out[i, 2] = omit
    return out


CONS = ["cons_twin", "cons_ncorr", "cons_omit"]
CONS_T = [f"cons{k}_{f}" for k in ("n", "a") for f in ("twin", "corr", "omit")]   # name / address tokens


def consensus(r1, r23, s, c, p, thr=0.5, col=None):
    """Row-aligned consensus features for one country's pairs (s, c: row indices into r1 / r23)
    over number sets (col=None) or token-id sets of `col` (core name / address)."""
    ip, v = num_csr(r1, r23)[:2] if col is None else token_csr(r1, r23, col)[:2]
    o = np.lexsort((c, s))
    ss = s[o].astype(np.int64)
    off = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1], True])
    f = cons_feats(ip, v, ss, c[o].astype(np.int64) + r1.height, np.asarray(p, np.float32)[o], off, thr)
    out = np.empty_like(f)
    out[o] = f
    return out


def _informative(r1, r23, col, max_df=0.01):
    """Add `{col}_inf`: the text without tokens in > max_df of the records (French "rue de",
    region and city names, US states...), which inflate unweighted string similarity."""
    both = pl.concat([r1.select(col), r23.select(col)]).with_row_index("row")
    tok = both.select("row", t=pl.col(col).str.split(" ")).explode("t", empty_as_null=True)
    df = tok.unique(["row", "t"]).group_by("t").len("df")
    keep = df.filter(pl.col("df") <= max_df * both.height).select("t")
    inf = (tok.with_row_index("i").join(keep, on="t").sort("i").group_by("row", maintain_order=True)
           .agg(pl.col("t").str.join(" ")))
    out = both.select("row").join(inf, on="row", how="left").sort("row")["t"].fill_null("")
    n1 = r1.height
    return r1.with_columns(out[:n1].alias(f"{col}_inf")), r23.with_columns(out[n1:].alias(f"{col}_inf"))


ADDR2 = ["st_jacc", "st_conflict", "num_eq_st_conflict", "loc_conflict"]


def street_parts(df):
    """--addr2: rare tokens (those kept in addr_n_inf) of the <= 4-token window after the first number = street,
    the other rare tokens = locality; tokens as 4-char prefixes (tolerates late typos), digits dropped.
    No language rules: common words (rue, de, road, city names) are already out of addr_n_inf."""
    def keep(e):
        return e.list.eval(pl.element().filter((pl.element() != "") & ~pl.element().str.contains(r"^\d"))
                           .str.slice(0, 4)).list.unique().list.sort()
    win = pl.col("addr_n").str.extract(r"(?:^|\s)\d\S*\s+(\S+(?:\s+\S+){0,3})", 1).fill_null("").str.split(" ")
    inf = pl.col("addr_n_inf").str.split(" ")
    df = df.with_columns(_w=win.list.set_intersection(inf))
    return df.with_columns(st_w=keep(pl.col("_w")), st_loc=keep(inf.list.set_difference(pl.col("_w")))).drop("_w")


def _legal():
    """Legal-form tokens of the normalized name (inc/llc/pvt/ltd/sarl/...)."""
    from candidates import LEGAL
    return pl.col("name_n").str.split(" ").list.eval(pl.element().filter(pl.element().is_in(list(LEGAL)))).list.unique()


class Featurizer:
    """Holds per-country record tables + token structures; featurizes pair chunks."""

    def __init__(self, r1, r23, extras=False, inf=False, numsig=False, gap2=False, inf2=False, coin=None, addr2=False,
                 legalraw=False):
        self.extras, self.inf, self.numsig, self.gap2, self.inf2, self.addr2 = extras, inf, numsig, gap2, inf2, addr2
        self.legalraw = legalraw
        if legalraw:   # S1 per (core chain, raw legal class): how many branches spell the legal form like this copy
            self.core_cls = r1.group_by("core", "lg_cls").len("n_cls").with_columns(pl.col("n_cls").cast(pl.Float32))
        assert inf or not addr2, "--addr2 needs --inf (addr_n_inf)"
        # coinage share: generator DBA names are made of words that never occur in S1 names
        self.coin = None if coin is None else (
            r23.select(pl.col("core").str.split(" ").list.eval(pl.element().is_in(coin)).list.mean().fill_null(0.0)
                       .cast(pl.Float32)).to_series())
        seq = pl.col("addr_n").str.extract_all(r"\d+").list.join(" ")
        bag = pl.col("addr_n").str.split(" ").list.unique().list.sort().list.join(" ")
        r1 = r1.with_columns(numseq=seq, legal=_legal(), abag=bag)
        r23 = r23.with_columns(numseq=seq, legal=_legal())
        self.r1, self.r23, self.n1 = r1, r23, r1.height
        self.name_tok = token_csr(r1, r23, "core")
        self.addr_tok = token_csr(r1, r23, "addr_n")
        self.nums = num_csr(r1, r23)
        chain = r1.group_by("core").len("chain")
        tenant = r1.group_by("addr_n").len("tenant")
        self.s_amb = r1.select("core", "addr_n").join(chain, on="core", how="left") \
            .join(tenant, on="addr_n", how="left").select("chain", "tenant")
        self.c_chain = r23.select("core").join(chain, on="core", how="left")["chain"].fill_null(0)
        self.s_tenant2 = r1.select("abag").join(r1.group_by("abag").len("t2"), on="abag", how="left")["t2"]
        if inf:   # similarity on informative tokens only (df <= 1% of this split-country's records)
            for col in ("core", "addr_n"):
                self.r1, self.r23 = _informative(self.r1, self.r23, col)
        if addr2:
            self.r1, self.r23 = street_parts(self.r1), street_parts(self.r23)

    def __call__(self, cand: pl.DataFrame) -> pl.DataFrame:
        s = cand["s"].to_numpy().astype(np.int64)
        c = cand["c"].to_numpy().astype(np.int64)
        A = self.r1[s]
        B = self.r23[c]
        out = {"s": cand["s"], "c": cand["c"]}
        for col in ["cos_N", "cos_A", "cos_C", "rk_N", "rk_A", "rk_C", "rk_K", "rev_rank", "rev_gap",
                    "rev_rank_N", "rev_gap_N", "rev_rank_A", "rev_gap_A"]:
            if col in cand.columns:
                out[col] = cand[col].cast(pl.Float32)
        out["gap_C"] = cand.select(pl.col("cos_C").max().over("s") - pl.col("cos_C")).to_series().cast(pl.Float32)
        if self.gap2:   # relative, not absolute, name/address closeness (French fillers inflate cos_N for all)
            for v in "NA":
                out[f"gap_{v}"] = cand.select(pl.col(f"cos_{v}").max().over("s") - pl.col(f"cos_{v}")).to_series().cast(pl.Float32)

        def sim(col_a, col_b, scorer, name, scale=100.0):
            a, b = A[col_a].to_list(), B[col_b].to_list()
            x = cpdist(a, b, scorer=scorer, workers=-1, dtype=np.float32) / scale
            empty = (A[col_a].str.len_chars() == 0).to_numpy() | (B[col_b].str.len_chars() == 0).to_numpy()
            x[empty] = np.nan
            out[name] = x

        sim("name_n", "name_n", fuzz.ratio, "n_ratio")
        sim("name_n", "name_n", fuzz.token_set_ratio, "n_tset")
        sim("core", "core", fuzz.token_sort_ratio, "core_tsort")
        sim("core", "core", fuzz.partial_ratio, "core_partial")
        sim("nosp", "nosp", JaroWinkler.normalized_similarity, "nosp_jw", 1.0)
        sim("nosp", "nosp", fuzz.ratio, "nosp_ratio")
        sim("skel", "skel", fuzz.ratio, "skel_ratio")
        sim("skel", "skel", fuzz.token_set_ratio, "skel_tset")
        sim("addr_n", "addr_n", fuzz.token_set_ratio, "a_tset")
        sim("addr_n", "addr_n", fuzz.partial_ratio, "a_partial")
        sim("street", "street", fuzz.ratio, "street_ratio")
        sim("street", "street", fuzz.token_set_ratio, "street_tset")
        if self.inf:
            sim("core_inf", "core_inf", fuzz.token_set_ratio, "n_tset_inf")
            sim("addr_n_inf", "addr_n_inf", fuzz.token_set_ratio, "a_tset_inf")
            sim("addr_n_inf", "addr_n_inf", fuzz.ratio, "a_ratio_inf")
        if self.inf and self.inf2:   # overlap of the rare (street-level) tokens: 0 overlap = different street
            for col, nm in (("addr_n_inf", "a"), ("core_inf", "n")):
                ts, tc = A[col].str.split(" "), B[col].str.split(" ")
                inter = ts.list.set_intersection(tc).list.len().to_numpy().astype(np.float32)
                uni = ts.list.set_union(tc).list.len().to_numpy().astype(np.float32)
                both = ((A[col].str.len_chars() > 0) & (B[col].str.len_chars() > 0)).to_numpy()
                out[f"{nm}_inf_jacc"] = np.where(both, inter / np.maximum(uni, 1), np.nan).astype(np.float32)
                out[f"{nm}_inf_conflict"] = np.where(both, (inter == 0).astype(np.float32), np.nan).astype(np.float32)
        if self.coin is not None:
            out["c_coin"] = self.coin[c]

        c2 = c + self.n1
        for pre, (ip, ix, idf, inj) in [("nt", self.name_tok), ("at", self.addr_tok)]:
            f = tok_feats(ip, ix, idf, s, c2)
            for i, k in enumerate(["cov_s", "cov_c", "maxidf_s_only", "maxidf_c_only", "n_c_only", "idf_common"]):
                out[f"{pre}_{k}"] = f[:, i]
            f = inj_feats(ip, ix, inj, s, c2)
            for i, k in enumerate(["inj_s_only", "inj_c_only", "inj_c_sum"]):
                out[f"{pre}_{k}"] = f[:, i]
        ip, v, first = self.nums
        f = num_feats(ip, v, first, s, c2)
        names = ["n_s", "n_c", "n_inter", "first_in_c", "min_absdiff", "min_reldiff",
                 "u_absdiff", "u_reldiff", "first_eq", "first_absdiff"]
        if self.extras:
            names += ["u_digit_lev", "u_digit_dlen"]
        for i, k in enumerate(names):
            out[f"num_{k}"] = f[:, i]
        if self.numsig:
            out["num_u_adjacent"], out["num_u_trunc"] = f[:, 12], f[:, 13]
        if self.addr2:   # same house number, different street: street windows share no rare token
            for part, conflict in (("st_w", "st_conflict"), ("st_loc", "loc_conflict")):
                ws, wc = A[part], B[part]
                inter = ws.list.set_intersection(wc).list.len().to_numpy().astype(np.float32)
                both = ((ws.list.len() > 0) & (wc.list.len() > 0)).to_numpy()
                out[conflict] = np.where(both, (inter == 0).astype(np.float32), np.nan).astype(np.float32)
                if part == "st_w":
                    uni = ws.list.set_union(wc).list.len().to_numpy().astype(np.float32)
                    out["st_jacc"] = np.where(both, inter / np.maximum(uni, 1), np.nan).astype(np.float32)
                    out["num_eq_st_conflict"] = np.where(both, ((out["num_first_eq"] == 1) & (inter == 0)).astype(np.float32),
                                                         np.nan).astype(np.float32)
        if self.legalraw:   # raw legal spelling: the copy keeps its own branch's (abbr vs full) class
            cs, cc_ = A["lg_cls"].cast(pl.Int8).to_numpy(), B["lg_cls"].cast(pl.Int8).to_numpy()
            both = ((cs == 1) | (cs == 2)) & ((cc_ == 1) | (cc_ == 2))
            out["lg_cls_s"], out["lg_cls_c"] = cs.astype(np.float32), cc_.astype(np.float32)
            out["lg_cls_flip"] = np.where(both, (cs != cc_).astype(np.float32), np.nan).astype(np.float32)
            k = pl.DataFrame({"core": A["core"], "lg_cls": B["lg_cls"]}).with_row_index("i")
            out["chain_cls_c"] = k.join(self.core_cls, on=["core", "lg_cls"], how="left").sort("i")["n_cls"] \
                .fill_null(0.0).to_numpy().astype(np.float32)
        sim("numseq", "numseq", fuzz.ratio, "numseq_ratio")
        ls, lc = A["legal"], B["legal"]
        both = (ls.list.len() > 0) & (lc.list.len() > 0)
        out["lg_s_only"] = ls.list.set_difference(lc).list.len().cast(pl.Float32)
        out["lg_c_only"] = lc.list.set_difference(ls).list.len().cast(pl.Float32)
        out["lg_conflict"] = (both & (ls.list.set_intersection(lc).list.len() == 0)).cast(pl.UInt8)
        out["lg_equal"] = (both & (out["lg_s_only"] == 0) & (out["lg_c_only"] == 0)).cast(pl.UInt8)
        out["s_tenant2"] = self.s_tenant2[s].cast(pl.Float32)
        for k in FLAGS:
            out[f"c_{k}"] = B[k].cast(pl.UInt8)
        out["s_f_filler_end"] = A["f_filler_end"].cast(pl.UInt8)
        out["c_src3"] = (B["src"] == 3).cast(pl.UInt8)
        out["s_chain"] = self.s_amb["chain"][s].cast(pl.Float32)
        out["s_tenant"] = self.s_amb["tenant"][s].cast(pl.Float32)
        out["c_chain"] = self.c_chain[c].cast(pl.Float32)
        out["len_core_s"] = A["core"].str.len_chars().cast(pl.Float32)
        out["len_core_c"] = B["core"].str.len_chars().cast(pl.Float32)
        return pl.DataFrame(out)


if __name__ == "__main__":
    # consensus: S1 0 = {12}; copies {5,12} x2 share the deviation 5 (twins); {13} deviates alone;
    # S1 1 = {12, 99}; both copies lack 99 -> S1's own noise (omit = 1). Rows given in reverse order.
    r1 = pl.DataFrame({"nums": [[12], [12, 99]], "addr_n": ["", ""]})
    r23 = pl.DataFrame({"nums": [[5, 12], [5, 12], [13], [], [12], [12]], "addr_n": [""] * 6})
    s, c = np.array([0, 0, 0, 0, 1, 1])[::-1], np.arange(6)[::-1]
    f = consensus(r1, r23, s, c, np.array([0.9, 0.9, 0.4, 0.3, 0.8, 0.8])[::-1])[::-1]
    assert np.allclose(f[0, :2], [0.9, 1.0]) and np.isnan(f[0, 2]), f[0]
    assert np.allclose(f[2], [0, 0, 0]) and np.isnan(f[3, 0]) and f[3, 2] == 0, (f[2], f[3])
    assert f[4, 2] == 1 and f[5, 2] == 1 and np.isnan(f[4, 0]), (f[4], f[5])
    sp = street_parts(pl.DataFrame({"addr_n": ["28 rue paul gauguin nantes", "nord 28 r marceau nantes 44", "12 nantes"],
                                    "addr_n_inf": ["gauguin", "marceau 44", ""]}))
    assert sp["st_w"].to_list() == [["gaug"], ["marc"], []] and sp["st_loc"].to_list() == [[], [], []], sp
    print("features.py self-check OK")
