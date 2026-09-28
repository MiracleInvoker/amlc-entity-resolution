#!/usr/bin/env bash
# Rebuilds output/matching_results.tsv and output/candidate_pairs.tsv from the raw test files, using the trained models
# in models/, the cross-encoder scores of the test pairs in models/cross_encoder/ and the candidate pins in
# models/pins/, and compares the result with the submitted files in ../../output.
#
#   cd code/business_entity_resolution && bash src/reproduce.sh /path/to/dataset [work_dir]
#
# /path/to/dataset is the challenge dataset folder (test/test_source1.tsv, ...). Requires uv; about 30 GB of RAM and
# 60 GB of disk.
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: bash src/reproduce.sh /path/to/dataset [work_dir]"; exit 1; }
[ -f src/main.py ] && [ -d models ] || { echo "run from code/business_entity_resolution"; exit 1; }
R=$(pwd); D=$(realpath "$1"); W=$(realpath -m "${2:-work}"); S=$R/models/cross_encoder; PIN=$R/models/pins
M="uv run python src/main.py"
P=$W/p; L=$W/l; P2=$W/p2; P3=$W/p3; L2=$W/l2; L3=$W/l3; F=$W/f; F2=$W/f2; FK=$W/fk; DF=$W/dataset_fr; O=$W/output
mkdir -p "$W" "$O"

models() {   # models <work dir> <folder in models/>: trained models and the Indic-to-Latin token map
  mkdir -p "$1/models" && cp "$R/models/$2"/* "$1/models/" && ln -sfn "$R/models/token_map.parquet" "$1/token_map.parquet"
}
share() {    # share <from> <to>: <to> reads the test features of <from> (not its predictions or cross-encoder features)
  mkdir -p "$2/test"
  for f in "$1"/test/*; do case $(basename "$f") in p.parquet|ce.parquet) ;; *) ln -sfn "$f" "$2/test/";; esac; done
}
step() { echo "[$(date +%H:%M:%S)] $*"; }

step "1/6 test features, P (hand features)"
models $P p
$M prep --split test --leet --webfix --data $D --work $P
$M block --split test --pairs --keys2 --pin $PIN/p --data $D --work $P
$M filter --split test --filter 3e-4 --pin $PIN/p --data $D --work $P
$M feats --split test --inf --data $D --work $P

step "2/6 test features, L (hand features and raw legal-form spelling)"
models $L l3
$M prep --split test --leet --webfix --legalraw --data $D --work $L
$M block --split test --pairs --keys2 --pin $PIN/p --data $D --work $L
$M filter --split test --filter 3e-4 --pin $PIN/p --data $D --work $L
$M feats --split test --inf --legalraw --data $D --work $L

step "3/6 cross-encoder features of the test pairs"
$M ce --data $D --work $P
for x in $P2 $P3; do share $P $x; ln -sfn $P/ce_pairs.parquet $x/ce_pairs.parquet; done
$M ce --ce-scores $S/e5_small_1m.test.npy,$S/bge_reranker.test.npy --data $D --work $P2
$M ce --ce-scores $S/e5_small_3m.test.npy,$S/bge_reranker.test.npy --data $D --work $P3

step "4/6 India and US: four models, averaged"
models $P2 p2; models $P3 p3; share $L $L2; models $L2 l2; share $L $L3; models $L3 l3
PR="predict --stage 2 --rule dp --cand-p1 3e-4 --data $D"
$M $PR --extra-feats $P2/test/ce.parquet --work $P2 --out $W/out-p2
$M $PR --extra-feats $P2/test/ce.parquet --work $L2 --out $W/out-l2
$M $PR --extra-feats $P3/test/ce.parquet --work $L3 --out $W/out-l3
$M $PR --extra-feats $P3/test/ce.parquet --blend $L3,$P2,$L2 --work $P3 --out $W/out-blend

step "5/6 France: France-only rerun, three models averaged, same-address rules"
mkdir -p $DF/test
SRC=$D DST=$DF uv run python - <<'PY'
import os
import sys
sys.path.insert(0, "src")
import polars as pl
from candidates import read_tsv
for k in (1, 2, 3):
    read_tsv(f"{os.environ['SRC']}/test/test_source{k}.tsv").filter(pl.col("country") == "France") \
        .write_csv(f"{os.environ['DST']}/test/test_source{k}.tsv", separator="\t", quote_style="never")
PY
models $F p
$M prep --split test --leet --webfix --fradmin --data $DF --work $F
$M block --split test --pairs --keys2 --pin $PIN/f --data $DF --work $F
$M filter --split test --filter 3e-4 --pin $PIN/f --data $DF --work $F
$M feats --split test --inf --data $DF --work $F
$M predict --stage 2 --rule dp --cand-p1 3e-4 --data $DF --work $F --out $W/out-fp
$M ce --data $D --work $F
$M ce --ce-scores $S/france_e5_small_1m.test.npy,$S/france_bge_reranker.test.npy --data $D --work $F
share $F $F2; models $F2 p2
$M predict --stage 2 --rule dp --cand-p1 3e-4 --extra-feats $F/test/ce.parquet --data $DF --work $F2 --out $W/out-fp2
share $F $FK; models $FK pk
uv run python src/kinds.py $F/test France $W/kinds_fr.parquet
$M predict --stage 2 --rule dp --cand-p1 3e-4 --extra-feats $W/kinds_fr.parquet --blend $F,$F2 \
    --fr-boost 0.98 --fr-boost-mt --fr-boost-add --fr-swap-cap 0.27 --fr-swap-cap-mt --fr-swap-sim 0.8 \
    --data $DF --work $FK --out $W/out-fr

step "6/6 final files"
uv run python src/compose.py $W/out-blend $W/out-fr $O $D/test/test_source1.tsv
(cd $O && sha256sum matching_results.tsv candidate_pairs.tsv)
for f in matching_results.tsv candidate_pairs.tsv; do
  if [ -f "$R/../../output/$f" ]; then
    if cmp -s "$O/$f" "$R/../../output/$f"; then echo "$f: identical to output/$f"; else echo "$f: differs from output/$f"; fi
  fi
done
