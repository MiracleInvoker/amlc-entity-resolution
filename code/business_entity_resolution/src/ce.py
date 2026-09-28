"""Cross-encoder: fine-tune a multilingual pretrained model on labelled (S1 text, copy text) pairs, then score pair
chunks. One GPU per process; ce_full.ipynb runs one process per GPU.

Usage: python ce.py <train.parquet> <chunks_dir> <out_dir> <model> <epochs> <max_len> <lr> <batch> <batch_infer>
train.parquet: y, a, b (a = S1 "name | address", b = copy text); chunks_dir/score_NNN.parquet: a, b.
Writes out_dir/ce_NNN.npy (float16 logits in chunk row order; existing ones are skipped), then out_dir/done.
train.parquet "-": score only, <model> is a fine-tuned directory. chunks_dir "-": train only.
Env: CE_SAVE=<dir> saves the fine-tuned model (fp16) + tokenizer there; CE_SEED (default 0).
"""
import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

tr_path, chunks, out_dir, MODEL = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
EPOCHS, MAX_LEN, LR, BS, BSI = int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7]), int(sys.argv[8]), int(sys.argv[9])
DEV = "cuda" if torch.cuda.is_available() else "cpu"   # CPU only for smoke tests
AMP = {"device_type": DEV, "dtype": torch.float16 if DEV == "cuda" else torch.bfloat16}
SEED = int(os.environ.get("CE_SEED", "0"))
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
tok = AutoTokenizer.from_pretrained(MODEL)
PAD = tok.pad_token_id
out_dir.mkdir(parents=True, exist_ok=True)


def encode(a, b, chunk=50_000):
    """Pair token ids as one flat int32 array + offsets + lengths (no padding: batches pad to their own max)."""
    flat, lens = [], []
    for i in range(0, len(a), chunk):
        ids = tok(a[i:i + chunk], b[i:i + chunk], truncation="longest_first", max_length=MAX_LEN)["input_ids"]
        lens.append(np.fromiter(map(len, ids), np.int32, len(ids)))
        flat.append(np.fromiter(itertools.chain.from_iterable(ids), np.int32))
    lens = np.concatenate(lens)
    return np.concatenate(flat), np.r_[0, np.cumsum(lens)[:-1]].astype(np.int64), lens


def batch(enc, idx):
    flat, off, lens = enc
    pos = np.arange(int(lens[idx].max()))
    m = pos[None, :] < lens[idx][:, None]
    ids = np.full(m.shape, PAD, np.int64)
    ids[m] = flat[(off[idx][:, None] + pos[None, :])[m]]
    ids = torch.from_numpy(ids).to(DEV, non_blocking=True)
    return ids, (ids != PAD).long()


def batches(lens, bs, shuffle):
    """Length-sorted batches; when training, sort within shuffled chunks of 100 batches and shuffle the batches."""
    if not shuffle:
        o = np.argsort(lens, kind="stable")
        return [o[i:i + bs] for i in range(0, len(o), bs)]
    o, out = rng.permutation(len(lens)), []
    for i in range(0, len(o), bs * 100):
        ch = o[i:i + bs * 100]
        ch = ch[np.argsort(lens[ch], kind="stable")]
        out += [ch[j:j + bs] for j in range(0, len(ch), bs)]
    rng.shuffle(out)
    return out


t0 = time.time()
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=1).to(DEV)
if tr_path == "-":
    EPOCHS, y = 0, np.zeros(0, np.float32)
else:
    tr = pl.read_parquet(tr_path)
    if int(os.environ.get("CE_LIMIT", "0")):   # smoke tests only: first N training pairs
        tr = tr.head(int(os.environ["CE_LIMIT"]))
    E_tr, y = encode(tr["a"].to_list(), tr["b"].to_list()), tr["y"].to_numpy().astype(np.float32)
    del tr
    print(f"tokenized {len(y)} train pairs ({y.mean():.3f} positive), mean tokens {E_tr[2].mean():.0f}; {time.time() - t0:.0f}s",
          flush=True)
model.base_model.embeddings.word_embeddings.weight.requires_grad_(False)   # 250K-token vocab: frozen (speed)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
steps = max(1, EPOCHS * -(-len(y) // BS))
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
scaler, lossf, step = torch.amp.GradScaler(DEV, enabled=DEV == "cuda"), torch.nn.BCEWithLogitsLoss(), 0
model.train()
for ep in range(EPOCHS):
    for b in batches(E_tr[2], BS, True):
        ids, mask = batch(E_tr, b)
        with torch.autocast(**AMP):
            logit = model(input_ids=ids, attention_mask=mask).logits.squeeze(-1)
        loss = lossf(logit.float(), torch.from_numpy(y[b]).to(DEV))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        if step % 1000 == 0:
            print(f"epoch {ep} step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
if EPOCHS:
    del E_tr
model.eval()
if os.environ.get("CE_SAVE"):
    model.half().save_pretrained(os.environ["CE_SAVE"])
    tok.save_pretrained(os.environ["CE_SAVE"])
    print(f"saved {os.environ['CE_SAVE']} {time.time() - t0:.0f}s", flush=True)
if chunks == "-":
    (out_dir / "done").touch()
    sys.exit(0)
chunks = Path(chunks)
while not (chunks / "ready").exists():   # the notebook writes the chunks while the models train
    time.sleep(10)
files = sorted(chunks.glob("score_*.parquet"))
for k, f in enumerate(files):
    dst = out_dir / f"ce_{f.stem[6:]}.npy"
    if dst.exists():
        continue
    sc = pl.read_parquet(f)
    E = encode(sc["a"].to_list(), sc["b"].to_list())
    out = np.empty(sc.height, np.float32)
    with torch.no_grad():
        for b in batches(E[2], BSI, False):
            ids, mask = batch(E, b)
            with torch.autocast(**AMP):
                out[b] = model(input_ids=ids, attention_mask=mask).logits.squeeze(-1).float().cpu().numpy()
    np.save(dst, out.astype(np.float16))
    print(f"scored chunk {k + 1}/{len(files)} ({sc.height} pairs) {time.time() - t0:.0f}s", flush=True)
(out_dir / "done").touch()
print(f"done {time.time() - t0:.0f}s", flush=True)
