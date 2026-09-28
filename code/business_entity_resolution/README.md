# Business Entity Resolution: team MixtureOfExperts (Amazon ML Challenge 2026)

For every Source 1 record, the pipeline returns its matching Source 2 and Source 3 records:

1. normalize all three sources;
2. retrieve candidates with several TF-IDF views, exact keys and a reverse view;
3. prune them with a LightGBM filter;
4. score the pairs with two LightGBM stages. Stage 1 uses string-similarity features and fine-tuned cross-encoder
   scores. Stage 2 adds each record's context: its other candidates, and the other Source 1 records that claim the
   same copy;
5. calibrate the probabilities and select, per Source 1 record, the match set with the highest expected F0.5.

India and the US use the average of four such models. France has no training labels. It is scored with three models
on a France-specific normalization, followed by two same-address rules (see `Documentation_template.md`).

All statistics are computed from the provided train and test files. These include IDF weights, the Indic-to-Latin
token map, token injection scores and the French address components. No external data, APIs or lookups are used.

Models:

- LightGBM (MIT);
- `intfloat/multilingual-e5-small` (MIT, 118M parameters) and `BAAI/bge-reranker-v2-m3` (Apache-2.0, 568M parameters).
  Both are fine-tuned on the training data only.

## Contents

| path | content |
| --- | --- |
| `src/` | the complete source code (see Layout below) |
| `models/p3`, `models/l3`, `models/p2`, `models/l2` | the four India/US LightGBM model families P''', L''', P'', L'' |
| `models/p`, `models/pk` | the P and P+K model families used for France |
| `models/token_map.parquet` | the Indic-to-Latin token map mined from the training data |
| `models/cross_encoder/` | cross-encoder scores of the test pairs (float16, in the order of the pair export) |
| `models/pins/` | candidate pins of the submitted run (see Reproducing the submitted files) |
| `requirements.txt`, `pyproject.toml`, `uv.lock` | CPU environment (pinned) |
| `requirements-gpu.txt` | GPU environment of the cross-encoder step (pinned) |

Each model family folder holds:

- the stage-0 filter folds;
- the stage-1 model;
- the stage-2 folds;
- `stage.pkl`, which holds the feature lists and the calibrators.

## Setup

Python 3.12, managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync      # CPU dependencies pinned in uv.lock (requirements.txt lists the same versions)
uv run python src/model.py && uv run python src/candidates.py      # self-checks
```

- **CPU steps:** use about 28 GB of RAM (we used a 4-core, 30 GB machine) and about 60 GB of disk per work
  directory.
- **Cross-encoder training:** needs a CUDA GPU environment with the versions in `requirements-gpu.txt`: torch 2.10.0
  (CUDA 12.8), transformers 5.0.0 and polars 1.44.2. We used two Tesla T4 GPUs.

## Reproducing the submitted files

The following command rebuilds `output/matching_results.tsv` and `output/candidate_pairs.tsv` from the raw test files:

```bash
cd code/business_entity_resolution
bash src/reproduce.sh /path/to/student_resource/dataset
```

- **What it uses:** the trained models, cross-encoder scores and candidate pins in `models/`. Every other step is
  recomputed from the raw data: normalization, blocking, the stage-0 filter, features, the cross-encoder features,
  prediction of every model, the France run and the final composition.
- **Candidate pins:** blocking caps each Source 1 record at 120 candidates by view priority.
  - When the submitted files were produced, candidates with equal priority were kept in arbitrary order. That order
    decided which tied candidates survived the cap, and it set the within-record ranks used by the stage-0 filter.
  - The code now breaks such ties by record index.
  - `models/pins/` lists the Source 1 records whose submitted candidate list differs from the deterministic one,
    together with their submitted lists. These are about 47,000 records (2.7%) in the main run and 4,000 in the
    France run.
  - `--pin` makes blocking and the stage-0 filter return exactly these lists, so the submitted candidate set is
    rebuilt exactly.
- **Output:** the files are written to `work/output/`. The script prints their SHA-256 and compares them with the
  files in `output/`. The expected checksums are:

  | file | SHA-256 |
  | --- | --- |
  | `matching_results.tsv` | `7486b0f7855106655f4b04e1bb1faf9beb1538e2b0f2f2c24aca0ff3151ab8ae` |
  | `candidate_pairs.tsv` | `9e01bc1c8dc375cbebed635feeb7e0e2597d5eb5fc774986690ca0378aed411d` |

- **Runtime:** about 1 hour 40 minutes on a 4-core machine with 30 GB of RAM (peak memory about 17 GB), CPU only.
- **Verified:** run on a fresh extraction of this package, the script reproduced both files byte for byte.
- **Why the scores are shipped:** fine-tuning a cross-encoder on a GPU is not bit-reproducible. Shipping its scores
  makes the output files byte-identical. The next section retrains everything, including the cross-encoders.

## Training from scratch

The commands run from `code/business_entity_resolution`. Each step skips work whose output already exists; `--force`
redoes it. Plain `python` denotes the GPU environment and `uv run python` the CPU environment.

```bash
D=/path/to/student_resource/dataset       # contains train/ and test/
P=work-p; L=work-l; P2=work-p2; P3=work-p3; L2=work-l2; L3=work-l3; F=work-f; F2=work-f2; FK=work-fk   # work dirs
M="uv run python src/main.py"
link() {   # link <from> <to> <split...>: <to> shares the step-1/2 files of <from> for these splits (not its predictions)
  local src=$(realpath $1) dst=$2; shift 2
  for s in "$@"; do
    mkdir -p $dst/$s
    for f in $src/$s/*; do case $(basename $f) in oof.parquet|p.parquet|ce.parquet) ;; *) ln -sfn $f $dst/$s/;; esac; done
  done
  mkdir -p $dst/models && ln -sfn $(realpath $P)/token_map.parquet $dst/
}

# 1. P: hand features on the filtered candidates. Every training S1 record is a query (the rival-claim features need
#    all of them). prep on the training split mines the token map ($P/token_map.parquet).
$M prep --leet --webfix --data $D --work $P
$M block --split train --sample 1.0 --pairs --keys2 --data $D --work $P
$M filter --split train --filter 3e-4 --data $D --work $P      # trains the stage-0 filter: $P/models/s0_fold*.txt
$M feats --split train --inf --data $D --work $P
$M block --split test --pairs --keys2 --data $D --work $P
$M filter --split test --filter 3e-4 --data $D --work $P
$M feats --split test --inf --data $D --work $P

# 2. L: the same candidates (same stage-0 filter) with the raw legal-form spelling features
mkdir -p $L/models && cp $P/models/s0_fold*.txt $L/models/
$M prep --leet --webfix --legalraw --data $D --work $L
$M block --split train --sample 1.0 --pairs --keys2 --data $D --work $L
$M filter --split train --filter 3e-4 --data $D --work $L
$M feats --split train --inf --legalraw --data $D --work $L
$M block --split test --pairs --keys2 --data $D --work $L
$M filter --split test --filter 3e-4 --data $D --work $L
$M feats --split test --inf --legalraw --data $D --work $L

# 3. Cross-encoder scores (GPU). Export the candidate pairs of both splits, then write the text pairs:
$M ce --data $D --work $P                                  # $P/ce_pairs.parquet and $P/ce_rows.parquet
$M ce --ce-texts T --ce-train-max 1000000 --data $D --work $P
#    T/train_A.parquet and T/train_B.parquet hold 1M training pairs from each half of the artifact pool.
#    Model A (trained on half 0) scores T/part_01..11.parquet (split so that each file fits in memory);
#    model B scores T/part_12.parquet (the half-0 pairs).
#    One run per cross-encoder. src/ce.py arguments: train, chunks dir, out dir, model, epochs, max_len, lr, batch,
#    inference batch.
for run in "T_e5 intfloat/multilingual-e5-small 5e-5 128" "T_bge BAAI/bge-reranker-v2-m3 2e-5 32"; do
  set -- $run
  mkdir -p $1/A $1/B && ln -sfn $PWD/T/* $1/ && touch $1/A/ready $1/B/ready
  for k in 01 02 03 04 05 06 07 08 09 10 11; do ln -sfn $PWD/T/part_$k.parquet $1/A/score_$k.parquet; done
  ln -sfn $PWD/T/part_12.parquet $1/B/score_12.parquet
  CE_SAVE=$1/model_A python src/ce.py $1/train_A.parquet $1/A $1/A/out $2 1 128 $3 $4 512   # fine-tune A, then score
  python src/ce.py $1/train_B.parquet $1/B $1/B/out $2 1 128 $3 $4 512
  for f in $1/A/out/ce_*.npy $1/B/out/ce_*.npy; do n=$(basename $f .npy); cp $f $1/scores_${n#ce_}.npy; done
  $M ce --ce-merge $1 --data $D --work $P                  # $1/ce_merged.npy: one logit per exported pair
done
#    The e5-small variant with 3M training pairs per model is src/ce_full.ipynb. It runs on two GPUs, training A and B
#    side by side. It finds its inputs anywhere under $CE_INPUT: the dataset's train/ and test/ folders,
#    ce_pairs.parquet and ce_rows.parquet. It writes $CE_OUT/ce_scores.npy.
#    Import the scores. Each family has its own work directory that shares the step-1/2 files:
link $P $P2 train test; link $P $P3 train test; link $L $L2 train test; link $L $L3 train test
for W in $P2 $P3 $L2 $L3; do cp $P/models/s0_fold*.txt $W/models/; done
for W in $P2 $P3; do ln -sfn $(realpath $P)/ce_pairs.parquet $(realpath $P)/ce_rows.parquet $W/; done
$M ce --ce-scores T_e5/ce_merged.npy,T_bge/ce_merged.npy --data $D --work $P2       # P'' and L'': e5-small 1M + bge
$M ce --ce-scores $CE_OUT/ce_scores.npy,T_bge/ce_merged.npy --data $D --work $P3    # P''' and L''': e5-small 3M + bge

# 4. Train the four India/US models (5 folds; stage 2 runs on the stage-1 survivors). L'' and L''' read the P imports.
TR="train --w 1.94 --train-frac 1.0 --stage 2 --comp --cons --tcons --lowmem --no-full2 --cand-p1 3e-4 --drop ce_rank,ce2_rank"
$M $TR --extra-feats $P2/train/ce.parquet --data $D --work $P2      # P''
$M $TR --extra-feats $P3/train/ce.parquet --data $D --work $P3      # P'''
$M $TR --extra-feats $P2/train/ce.parquet --data $D --work $L2      # L''
$M $TR --extra-feats $P3/train/ce.parquet --data $D --work $L3      # L'''

# 5. Predict with each model (writes test/p.parquet), then average the calibrated probabilities (India/US rows are used)
PR="predict --stage 2 --rule dp --cand-p1 3e-4 --data $D"
$M $PR --extra-feats $P2/test/ce.parquet --work $P2 --out out-p2
$M $PR --extra-feats $P2/test/ce.parquet --work $L2 --out out-l2
$M $PR --extra-feats $P3/test/ce.parquet --work $L3 --out out-l3
$M $PR --extra-feats $P3/test/ce.parquet --blend $L3,$P2,$L2 --work $P3 --out out-blend

# 6. France. France-only test files:
mkdir -p Dfr/test
D=$D uv run python - <<'PY'
import os, sys
sys.path.insert(0, "src")
import polars as pl
from candidates import read_tsv
for k in (1, 2, 3):
    read_tsv(f"{os.environ['D']}/test/test_source{k}.tsv").filter(pl.col("country") == "France") \
        .write_csv(f"Dfr/test/test_source{k}.tsv", separator="\t", quote_style="never")
PY
#    P's test pipeline on them, with the French region / departement components removed; scorer 1 is P itself
mkdir -p $F/models && ln -sfn $(realpath $P)/token_map.parquet $F/
cp $P/models/s0_fold*.txt $P/models/s1_full.txt $P/models/s2_fold*.txt $P/models/stage.pkl $F/models/
$M prep --split test --leet --webfix --fradmin --data Dfr --work $F
$M block --split test --pairs --keys2 --data Dfr --work $F
$M filter --split test --filter 3e-4 --data Dfr --work $F
$M feats --split test --inf --data Dfr --work $F
$M predict --stage 2 --rule dp --cand-p1 3e-4 --data Dfr --work $F --out out-fp               # scorer 1: P
#    Scorer 2, P'': cross-encoder scores for the French pairs on texts without the admin components, from model A of
#    both cross-encoders of step 3
$M ce --data $D --work $F
$M ce --ce-texts TF --ce-parts 1 --ce-fr-admin --data $D --work $F                           # TF/part_01.parquet
for m in T_e5 T_bge; do
  mkdir -p TF_$m/A && ln -sfn $PWD/TF/part_01.parquet TF_$m/ && touch TF_$m/A/ready
  ln -sfn $PWD/TF/part_01.parquet TF_$m/A/score_01.parquet
  python src/ce.py - TF_$m/A TF_$m/A/out $m/model_A 1 128 2e-5 32 512
  cp TF_$m/A/out/ce_01.npy TF_$m/scores_01.npy && $M ce --ce-merge TF_$m --data $D --work $F
done
$M ce --ce-scores TF_T_e5/ce_merged.npy,TF_T_bge/ce_merged.npy --data $D --work $F         # $F/test/ce.parquet
link $F $F2 test && cp $P2/models/s1_full.txt $P2/models/s2_fold*.txt $P2/models/stage.pkl $F2/models/
$M predict --stage 2 --rule dp --cand-p1 3e-4 --extra-feats $F/test/ce.parquet --data Dfr --work $F2 --out out-fp2
#    Scorer 3, P+K: P retrained on India/US with the name-edit structure features of src/kinds.py
link $P $FK train && link $F $FK test && cp $P/models/s0_fold*.txt $FK/models/
uv run python src/kinds.py $P/train India KI.parquet
uv run python src/kinds.py $P/train US KU.parquet
uv run python -c "import polars as pl; pl.concat([pl.read_parquet('KI.parquet'), pl.read_parquet('KU.parquet')]).write_parquet('K_train.parquet')"
uv run python src/kinds.py $F/test France K_fr.parquet
$M train --w 1.94 --train-frac 0.5 --stage 2 --comp --cons --tcons --lowmem --no-full2 --cand-p1 3e-4 \
    --extra-feats K_train.parquet --data $D --work $FK
#    France output: mean of the three calibrated probabilities, the same-address rules, then the expected-F0.5 decision
$M predict --stage 2 --rule dp --cand-p1 3e-4 --extra-feats K_fr.parquet --blend $F,$F2 \
    --fr-boost 0.98 --fr-boost-mt --fr-boost-add --fr-swap-cap 0.27 --fr-swap-cap-mt --fr-swap-sim 0.8 \
    --data Dfr --work $FK --out out-fr

# 7. Final files: India/US rows from the blend, France rows from the France run
uv run python src/compose.py out-blend out-fr output $D/test/test_source1.tsv
```

### Notes

- **Runtime of step 3:** scoring every candidate pair of train and test is the slowest part of the pipeline.
  `src/ce_full.ipynb` (e5-small with 3M training pairs per model, all pairs scored) takes about 3 hours on two T4
  GPUs. bge-reranker-v2-m3 is about five times larger and correspondingly slower.
- **Reproducibility of retraining:** GPU fine-tuning is not bit-exact, so a retrained pipeline produces equivalent
  results rather than byte-identical files. The byte-identical path is `src/reproduce.sh`.
- **Flags:** `uv run python src/main.py <step> --help` lists every option. Options not used above are alternatives
  that are switched off by default.

## Layout

- `src/candidates.py`: TSV reading, normalization (including the France-only `--fradmin`), the Indic-to-Latin token map
  and blocking.
- `src/features.py`: pair features (rapidfuzz similarities, numba token and number kernels, legal-form spelling).
- `src/model.py`: macro-F0.5 metric, the expected-F0.5 decision (dynamic program), LightGBM helpers.
- `src/main.py`: command line, `prep | block | filter | feats | ce | train | predict | loco`.
- `src/ce.py`: cross-encoder fine-tuning and scoring (one process per GPU).
- `src/ce_full.ipynb`: the two-GPU e5-small run (3M training pairs per model) behind P''' and L'''.
- `src/kinds.py`: name-edit structure features for the France P+K model.
- `src/compose.py`: writes the final files (India/US rows from the blend, France rows from the France run).
- `src/reproduce.sh`: rebuilds the submitted files from the raw test data, the trained models and the shipped
  cross-encoder scores.
