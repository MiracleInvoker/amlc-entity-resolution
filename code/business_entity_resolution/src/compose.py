"""Final output: India/US rows from one predict output dir, France rows from another (matching and candidates).

    python src/compose.py <india_us_out> <france_out> <final_out> <test_source1.tsv>
"""
import sys
from pathlib import Path

import polars as pl


def main():
    iu, fr, out, s1_path = sys.argv[1:5]
    Path(out).mkdir(parents=True, exist_ok=True)
    r = lambda p: pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False).fill_null("")  # noqa: E731
    s1 = pl.read_csv(s1_path, separator="\t", quote_char=None, infer_schema=False, columns=["entity_id", "country"])
    fr_ids = s1.filter(pl.col("country") == "France")["entity_id"].implode()
    for kind, col in [("matching_results", "matched_entity_ids"), ("candidate_pairs", "candidate_entity_ids")]:
        b = r(f"{iu}/{kind}.tsv")
        f = r(f"{fr}/{kind}.tsv").filter(pl.col("source1_entity_id").is_in(fr_ids)).rename({col: "fr"})
        j = b.join(f, on="source1_entity_id", how="left", maintain_order="left")
        assert j.height == s1.height and j["fr"].is_not_null().sum() == len(fr_ids[0]), kind
        j = j.select("source1_entity_id", pl.coalesce("fr", col).alias(col))
        j.write_csv(f"{out}/{kind}.tsv", separator="\t", quote_style="never")
        n = j[col].str.split(",").list.eval(pl.element().filter(pl.element() != "")).list.len()
        print(kind, "per S1:", round(n.mean(), 4))


if __name__ == "__main__":
    main()
