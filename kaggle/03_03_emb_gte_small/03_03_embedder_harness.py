"""
Cycle 03 / 03_03 — embedder (C1) ABLATION HARNESS  (TF-IDF -> dense)

What varies (the ONLY knob across 03_03 notebooks): RETRIEVER = the embedder.
  "tfidf"     : sparse baseline (= 03_02 token256/512, already have LB 0.829)
  "gte-small" : thenlper/gte-small      (dim 384, no prefix)
  "e5-base"   : intfloat/e5-base-v2      (dim 768, "query:"/"passage:" prefixes)
  "bge-base"  : BAAI/bge-base-en-v1.5    (dim 768, query instruction prefix)

Everything else FIXED (= the winners confirmed in 03_02, carried forward):
  reader=m2 single, chunk=token256, max_len=512 (反復用; 最終候補のみ 1024),
  top-k=5, 3 epoch, lr 1e-5, eff batch 16, fp16, seed 42, official 80/20 split.
  Reader trained ONLY on official-160; g-ronimo (5389) is eval-only.

Dual val printed to log (no submit needed to read val):
  official val=40 (gold STEM anchor) + g-ronimo big-val=5389 (high-res, off-distribution).
03_03 is ALSO the g-ronimo calibration gate: submit the best embedder to LB and check
whether g-ronimo's ranking matches LB (g-ronimo is 0-for-2 at predicting LB so far).

EXECUTION POLICY (CLAUDE.md §3-bis): runs 100% on Kaggle T4 via push. Local = seconds dry-run.
Author: Claude Code (with kuru-bushi)
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import gc
import glob
import re
import subprocess
import time

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import Dataset
from transformers import (
    AutoModelForMultipleChoice,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

# ============================ CONFIG — THE ONLY LINE THAT DIFFERS ============================
RETRIEVER = "gte-small"   # "tfidf" | "gte-small" | "e5-base" | "bge-base"
# ============================================================================================

# dense embedder specs: dataset path keyword + query/passage formatting (model-specific!)
DENSE_SPECS = {
    "gte-small": dict(key="gte-small", query_prefix="", passage_prefix=""),
    "e5-base":   dict(key="e5-base",   query_prefix="query: ", passage_prefix="passage: "),
    "bge-base":  dict(key="bge-base",  query_prefix="Represent this sentence for searching relevant passages: ",
                      passage_prefix=""),
}

CHUNK_MODE = "token256"   # fixed winner (03_02)
MAX_LEN = 512             # 反復用; 最終候補のみ 1024
OPTIONS = ["A", "B", "C", "D", "E"]
SEED = 42
EPOCHS = 3
LR = 1e-5
TOP_K = 5
RECALL_POOL = 50
WORDS_PER_CHUNK_256 = 200
CONTEXT_MAX_CHARS = int(MAX_LEN * 3.6)   # 512 -> 1843
BATCH_TRAIN, GRAD_ACCUM, BATCH_EVAL = 2, 8, 4
EMB_BATCH = 256          # sentence-transformers encode batch
SMOKE = bool(int(os.environ.get("SMOKE", "0")))


# ----------------------------- input discovery -----------------------------
def _debug_inputs() -> None:
    print(f"=== RETRIEVER={RETRIEVER}  CHUNK_MODE={CHUNK_MODE}  MAX_LEN={MAX_LEN} ===", flush=True)
    try:
        out = subprocess.run(["find", "/kaggle/input", "-maxdepth", "3", "-printf", "%p\n"],
                             capture_output=True, text=True, timeout=15)
        print(out.stdout[:5000], flush=True)
    except Exception as e:
        print(f"  (find failed: {e})", flush=True)


def _find_one(*names: str, root: str = "/kaggle/input") -> str:
    for nm in names:
        hits = glob.glob(f"{root}/**/{nm}", recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(f"none of {names} under {root}")


def _find_gronimo(root: str = "/kaggle/input") -> str:
    hits = glob.glob(f"{root}/**/gronimo_val.csv", recursive=True)
    if hits:
        return hits[0]
    raise FileNotFoundError("gronimo_val.csv not found")


def _find_reader_dir(root: str = "/kaggle/input") -> str:
    """reader = m2 deberta. Match by path keyword so the embedder model isn't picked."""
    for cfg in sorted(glob.glob(f"{root}/**/config.json", recursive=True)):
        d = os.path.dirname(cfg)
        low = d.lower()
        has_w = os.path.exists(f"{d}/pytorch_model.bin") or glob.glob(f"{d}/*.safetensors")
        if has_w and any(k in low for k in ("deberta", "openassistant", "reward")):
            print(f"=== reader dir: {d} ===", flush=True)
            return d
    raise FileNotFoundError("reader (m2 deberta) dir not found under /kaggle/input")


def _find_embedder_dir(key: str, root: str = "/kaggle/input") -> str:
    """Locate the sentence-transformers model dir for the dense embedder by path keyword."""
    cands = []
    for cfg in glob.glob(f"{root}/**/config.json", recursive=True):
        d = os.path.dirname(cfg)
        low = d.lower()
        if key.replace("-", "") in low.replace("-", "") and "deberta" not in low:
            cands.append(d)
    # prefer the dir that also has tokenizer/model files
    for d in sorted(cands, key=len):
        if os.path.exists(f"{d}/pytorch_model.bin") or glob.glob(f"{d}/*.safetensors") \
           or os.path.exists(f"{d}/model.safetensors"):
            print(f"=== embedder dir ({key}): {d} ===", flush=True)
            return d
    if cands:
        print(f"=== embedder dir ({key}, fallback): {cands[0]} ===", flush=True)
        return cands[0]
    raise FileNotFoundError(f"embedder dir for '{key}' not found under /kaggle/input")


def _find_corpus_dir(root: str = "/kaggle/input") -> str:
    for h in glob.glob(f"{root}/**/dataset_info.json", recursive=True):
        d = os.path.dirname(h)
        if glob.glob(f"{d}/*.arrow"):
            return d
    for a in glob.glob(f"{root}/**/*.arrow", recursive=True):
        return os.path.dirname(a)
    raise FileNotFoundError("corpus arrow dir not found")


# ----------------------------- corpus load + re-chunk -----------------------------
def load_corpus(corpus_dir: str) -> pd.DataFrame:
    from datasets import load_from_disk
    print(f"loading corpus from {corpus_dir}", flush=True)
    t = time.time()
    df = load_from_disk(corpus_dir).to_pandas()
    for col in ("title", "section", "text"):
        if col not in df.columns:
            df[col] = ""
    df["search_text"] = (df["title"].fillna("") + ". " + df["section"].fillna("") + ". "
                         + df["text"].fillna(""))
    print(f"  corpus loaded: {len(df):,} paragraphs in {time.time()-t:.1f}s", flush=True)
    return df


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def rechunk_corpus(corpus_df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "paragraph":
        return corpus_df
    t = time.time()
    titles = corpus_df["title"].fillna("").tolist()
    sections = corpus_df["section"].fillna("").tolist()
    texts = corpus_df["text"].fillna("").tolist()
    out_text, out_search = [], []
    for ttl, sec, txt in zip(titles, sections, texts):
        if not txt:
            continue
        prefix = f"{ttl}. {sec}. "
        if mode == "sentence":
            pieces = [s for s in _SENT_SPLIT.split(txt) if s.strip()]
        elif mode == "token256":
            words = txt.split()
            pieces = [" ".join(words[i:i + WORDS_PER_CHUNK_256])
                      for i in range(0, len(words), WORDS_PER_CHUNK_256)] or [txt]
        else:
            raise ValueError(mode)
        for p in pieces:
            out_text.append(p)
            out_search.append(prefix + p)
    out = pd.DataFrame({"text": out_text, "search_text": out_search})
    print(f"  chunk={mode}: {len(corpus_df):,} -> {len(out):,} chunks in {time.time()-t:.1f}s",
          flush=True)
    return out


# ----------------------------- retrieval: TF-IDF -----------------------------
def build_context_tfidf(queries, corpus_df, top_k, pool=RECALL_POOL):
    t = time.time()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=2_000_000)
    corpus_mat = vec.fit_transform(corpus_df["search_text"].tolist())
    print(f"  TF-IDF fit {corpus_mat.shape} in {time.time()-t:.1f}s", flush=True)
    texts = corpus_df["text"].tolist()
    contexts, pool_texts = [], []
    for start in range(0, len(queries), 250):
        q_mat = vec.transform(queries[start:start + 250])
        sims = csr_matrix(q_mat @ corpus_mat.T)
        for i in range(q_mat.shape[0]):
            row = sims.getrow(i)
            if row.nnz == 0:
                contexts.append(""); pool_texts.append([]); continue
            order = row.indices[np.argsort(-row.data)[:pool]]
            cs = [texts[j] for j in order]
            pool_texts.append(cs)
            contexts.append(" ".join(cs[:top_k])[:CONTEXT_MAX_CHARS])
        del q_mat, sims
        gc.collect()
    print(f"  retrieved for {len(contexts)} queries in {time.time()-t:.1f}s", flush=True)
    return contexts, pool_texts


# ----------------------------- retrieval: dense -----------------------------
def _encode(model, texts, prefix, bs):
    if prefix:
        texts = [prefix + t for t in texts]
    return model.encode(texts, batch_size=bs, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False).astype(np.float16)


def build_context_dense(queries, corpus_df, top_k, spec, model_dir, pool=RECALL_POOL):
    from sentence_transformers import SentenceTransformer
    t = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_dir, device=dev)
    texts = corpus_df["text"].tolist()
    passages = corpus_df["search_text"].tolist()
    print(f"  encoding {len(passages):,} passages with {spec['key']} ...", flush=True)
    corpus_emb = _encode(model, passages, spec["passage_prefix"], EMB_BATCH)     # (N,d) fp16
    q_emb = _encode(model, queries, spec["query_prefix"], EMB_BATCH)             # (Q,d) fp16
    print(f"  encoded corpus{corpus_emb.shape} queries{q_emb.shape} in {time.time()-t:.1f}s",
          flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # cosine top-k via batched matmul on GPU (normalized -> dot = cosine)
    corpus_t = torch.from_numpy(corpus_emb).to(dev)                 # (N,d) fp16 on GPU
    contexts, pool_texts = [], []
    QB = 256
    for s in range(0, len(queries), QB):
        qb = torch.from_numpy(q_emb[s:s + QB]).to(dev)             # (b,d)
        sims = qb @ corpus_t.T                                      # (b,N)
        topv, topi = torch.topk(sims, k=pool, dim=1)               # (b,pool)
        topi = topi.cpu().numpy()
        for r in range(topi.shape[0]):
            cs = [texts[j] for j in topi[r]]
            pool_texts.append(cs)
            contexts.append(" ".join(cs[:top_k])[:CONTEXT_MAX_CHARS])
        del qb, sims, topv, topi
    del corpus_t
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  dense retrieved for {len(contexts)} queries in {time.time()-t:.1f}s", flush=True)
    return contexts, pool_texts


def make_query(row: pd.Series) -> str:
    opts = " ".join(str(row[o]) for o in OPTIONS)
    return f"{row['prompt']} {opts}"


# ----------------------------- dataset / model / metrics -----------------------------
class MCQDataset(Dataset):
    def __init__(self, df, tokenizer, max_len, has_label=True):
        self.df = df.reset_index(drop=True); self.tok = tokenizer
        self.max_len = max_len; self.has_label = has_label

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        ctx = str(row.get("context", "") or ""); prompt = str(row["prompt"])
        text_a = f"{ctx} {prompt}" if ctx else prompt
        options = [str(row[o]) for o in OPTIONS]
        enc = self.tok([text_a] * 5, options, truncation="only_first", max_length=self.max_len,
                       padding="max_length", return_tensors="pt")
        item = {k: v for k, v in enc.items()}
        if self.has_label and "answer" in row and pd.notna(row["answer"]):
            item["label"] = torch.tensor(OPTIONS.index(row["answer"]), dtype=torch.long)
        return item


def collate_fn(batch):
    out = {}
    for k in batch[0]:
        out["labels" if k == "label" else k] = torch.stack([b[k] for b in batch])
    return out


def map_at_3(y, probs):
    top3 = np.argsort(-probs, axis=1)[:, :3]
    s = [1.0 / (list(top3[i]).index(t) + 1) if t in top3[i] else 0.0 for i, t in enumerate(y)]
    return float(np.mean(s))


def compute_metrics_fn(eval_pred):
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), -1).numpy()
    return {"map@3": map_at_3(labels.tolist(), probs)}


def _norm(s): return " ".join(str(s).lower().split())


def _supports(chunk, gold, thresh=0.6):
    g = _norm(gold)
    if not g:
        return False
    toks = [w for w in g.split() if len(w) >= 4] or g.split()
    c = _norm(chunk)
    return (sum(1 for w in toks if w in c) / len(toks)) >= thresh


def evaluate_and_analyze(vp, va_df, va_labels, val_pools, tag):
    order = np.argsort(-vp, axis=1)
    ranks = [list(order[i]).index(va_labels[i]) for i in range(len(va_labels))]
    n = len(va_labels)
    m3 = map_at_3(va_labels, vp)
    top1 = float(np.mean([r == 0 for r in ranks])); top3 = float(np.mean([r < 3 for r in ranks]))
    mrr = float(np.mean([1.0 / (r + 1) for r in ranks]))
    per_q = np.array([1.0 / (r + 1) if r < 3 else 0.0 for r in ranks])
    se = float(per_q.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    print(f"\n=== [{tag}] reader (val={n}) MAP@3={m3:.4f}(SE={se:.4f}) Top1={top1:.4f} "
          f"Top3={top3:.4f} MRR={mrr:.4f} ===", flush=True)
    golds = [str(r[r["answer"]]) for _, r in va_df.iterrows()]
    recall = {}
    for k in [1, 5, 10, 20, RECALL_POOL]:
        hits = [int(any(_supports(pt, g) for pt in pool[:k])) for pool, g in zip(val_pools, golds)]
        recall[k] = float(np.mean(hits)) if hits else 0.0
        print(f"  [{tag}] recall@{k:<3}={recall[k]:.4f}", flush=True)
    cls = {"correct": 0, "reader-miss": 0, "rank-miss": 0, "retrieval-miss": 0}
    rows = []
    for j, (idx, r) in enumerate(va_df.iterrows()):
        g = golds[j]; pool = val_pools[j]; correct = (ranks[j] == 0)
        in_ctx = any(_supports(pt, g) for pt in pool[:TOP_K])
        in_pool = any(_supports(pt, g) for pt in pool[:RECALL_POOL])
        c = ("correct" if correct else "reader-miss" if in_ctx
             else "rank-miss" if in_pool else "retrieval-miss")
        cls[c] += 1
        rows.append(dict(id=r.get("id", idx), gold=r["answer"], correct=correct,
                         gold_in_ctx=in_ctx, gold_in_pool=in_pool, gold_rank=ranks[j] + 1, cls=c))
    print(f"  [{tag}] 4-class: {cls}", flush=True)
    pd.DataFrame(rows).to_csv(f"/kaggle/working/analysis_{tag}.csv", index=False)
    return dict(tag=tag, n=n, map3=m3, se=se, top1=top1, top3=top3, mrr=mrr, recall=recall, cls=cls)


class EpochTimer(TrainerCallback):
    def on_epoch_end(self, args, state, control, **kw):
        print(f"[epoch {state.epoch:.2f}] {time.strftime('%H:%M:%S')}", flush=True)


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_training_args(out):
    common = dict(output_dir=out, num_train_epochs=EPOCHS, per_device_train_batch_size=BATCH_TRAIN,
                  per_device_eval_batch_size=BATCH_EVAL, gradient_accumulation_steps=GRAD_ACCUM,
                  warmup_ratio=0.01, learning_rate=LR, weight_decay=0.01,
                  fp16=torch.cuda.is_available(), save_strategy="no", logging_steps=5,
                  lr_scheduler_type="cosine", report_to="none", seed=SEED,
                  gradient_checkpointing=True)
    try:
        return TrainingArguments(eval_strategy="epoch", **common)
    except TypeError:
        return TrainingArguments(evaluation_strategy="epoch", **common)


def train_and_predict(reader_dir, tr_df, eval_dfs, tag):
    print(f"\n========== [{tag}] reader {reader_dir} ==========", flush=True)
    tok = AutoTokenizer.from_pretrained(reader_dir)
    model = AutoModelForMultipleChoice.from_pretrained(reader_dir).float()
    trainer = Trainer(model=model, args=make_training_args(f"/kaggle/working/tmp_{tag}"),
                      train_dataset=MCQDataset(tr_df, tok, MAX_LEN, True),
                      eval_dataset=MCQDataset(eval_dfs["official"], tok, MAX_LEN, True),
                      data_collator=collate_fn, compute_metrics=compute_metrics_fn,
                      callbacks=[EpochTimer()])
    trainer.train()
    out = {}
    for name, df in eval_dfs.items():
        ds = MCQDataset(df, tok, MAX_LEN, "answer" in df.columns)
        out[name] = torch.softmax(torch.tensor(trainer.predict(ds).predictions), -1).numpy()
        print(f"  predicted [{name}] n={len(df)}", flush=True)
    del trainer, model, tok
    gc.collect(); torch.cuda.empty_cache()
    return out


# ----------------------------- main -----------------------------
def main():
    set_seed(SEED)
    t0 = time.time()
    _debug_inputs()
    reader_dir = _find_reader_dir()
    corpus_dir = _find_corpus_dir()
    train = pd.read_csv(_find_one("train.csv"))
    test = pd.read_csv(_find_one("test.csv"))
    gronimo = pd.read_csv(_find_gronimo())
    print(f"train {train.shape} test {test.shape} gronimo {gronimo.shape}", flush=True)
    if SMOKE:
        train, test, gronimo = train.head(8).copy(), test.head(5).copy(), gronimo.head(6).copy()

    corpus_df = load_corpus(corpus_dir)
    if SMOKE:
        corpus_df = corpus_df.head(20_000).copy()
    corpus_df = rechunk_corpus(corpus_df, CHUNK_MODE)

    n_tr, n_te = len(train), len(test)
    queries = ([make_query(r) for _, r in train.iterrows()]
               + [make_query(r) for _, r in test.iterrows()]
               + [make_query(r) for _, r in gronimo.iterrows()])

    if RETRIEVER == "tfidf":
        all_ctx, all_pools = build_context_tfidf(queries, corpus_df, TOP_K)
    else:
        spec = DENSE_SPECS[RETRIEVER]
        emb_dir = _find_embedder_dir(spec["key"])
        all_ctx, all_pools = build_context_dense(queries, corpus_df, TOP_K, spec, emb_dir)

    train = train.assign(context=all_ctx[:n_tr])
    test = test.assign(context=all_ctx[n_tr:n_tr + n_te])
    gronimo = gronimo.assign(context=all_ctx[n_tr + n_te:])
    train_pools = all_pools[:n_tr]
    gronimo_pools = all_pools[n_tr + n_te:]
    del corpus_df
    gc.collect()

    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(train))
    n_val = max(1, len(train) // 5)
    va_df = train.iloc[perm[:n_val]]; tr_df = train.iloc[perm[n_val:]]
    va_labels = [OPTIONS.index(a) for a in va_df["answer"].tolist()]
    val_pools = [train_pools[p] for p in perm[:n_val]]
    gr_labels = [OPTIONS.index(a) for a in gronimo["answer"].tolist()]
    print(f"split: train={len(tr_df)} official_val={len(va_df)} gronimo={len(gronimo)}", flush=True)

    probs = train_and_predict(reader_dir, tr_df,
                              {"official": va_df, "gronimo": gronimo, "test": test}, "m2")
    print(f"\n=== 03_03 embedder ablation (RETRIEVER={RETRIEVER}) ===", flush=True)
    m_off = evaluate_and_analyze(probs["official"], va_df, va_labels, val_pools, "official")
    m_gr = evaluate_and_analyze(probs["gronimo"], gronimo, gr_labels, gronimo_pools, "gronimo")
    print(f"\n>>> SUMMARY RETRIEVER={RETRIEVER}  official MAP@3={m_off['map3']:.4f}(SE{m_off['se']:.4f})"
          f"  gronimo MAP@3={m_gr['map3']:.4f}(SE{m_gr['se']:.4f})", flush=True)

    top3 = np.argsort(-probs["test"], axis=1)[:, :3]
    sub = pd.DataFrame({"id": test["id"],
                        "prediction": [" ".join(OPTIONS[i] for i in row) for row in top3]})
    sub.to_csv("/kaggle/working/submission.csv", index=False)
    print(f"saved submission.csv {sub.shape}; total wall {(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
