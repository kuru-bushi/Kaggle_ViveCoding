"""
Cycle 03 — Kaggle Submission Notebook — chunk-size ABLATION (B1)

Single-variable ablation: ONLY the corpus chunk granularity changes across the
three Cycle-03 notebooks (03_chunk_sentence / 03_chunk_token256 / 03_chunk_paragraph).
Everything else is held fixed so the LB/val delta is attributable to chunk size alone.

FIXED across all three:
  - reader   : 1 model = OpenAssistant/reward-model-deberta-v3-large-v2 (Cycle-01 best single)
  - retriever: TF-IDF (1-2gram, max_features=2,000,000) on corpus search_text
  - top-k    : 5 chunks/question ; context trimmed to 1800 chars
  - reader   : max_len 512 (train+infer), 3 epochs, lr 1e-5, bs2 x accum8, fp16, seed 42
  - split    : fixed 80/20, SEED=42, val=40 (same as Cycle 01/02 -> directly comparable)

VARIED (this file): CHUNK_MODE — re-segment each corpus paragraph BEFORE TF-IDF:
  - "sentence"  : split paragraph into sentences (each sentence = 1 chunk)   <- smallest
  - "token256"  : ~256-token windows (~200 words, no overlap)                 <- medium
  - "paragraph" : paragraph as-is (= Cycle-02 f1/g1 behavior)                 <- largest

Note (intentional, not a confound): smaller chunks => each retrieved unit is shorter,
so top-5 carries less raw text. That length change IS part of the chunk-size effect.

Corpus: mbanaei/all-paraphs-parsed-expanded (2.1M paragraphs, cols title/section/text).
Output: /kaggle/working/submission.csv  (m2-single top-3 per row)

CRITICAL (knowledge/search/04 principle 4): context injected into BOTH train and test.

Author: Claude Code (with kuru-bushi)
"""
from __future__ import annotations

import os

# Single GPU only (DataParallel duplicates memory -> OOM). Set BEFORE torch import.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["N_MODELS_EXPECTED"] = "1"   # m2 alone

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

# ===================== THE ONLY KNOB THAT DIFFERS BETWEEN THE 3 NOTEBOOKS =====================
CHUNK_MODE = "paragraph"   # one of: "sentence" | "token256" | "paragraph"
# =============================================================================================

OPTIONS = ["A", "B", "C", "D", "E"]
MAX_LEN_TRAIN = 512
MAX_LEN_INFER = 512
SEED = 42
EPOCHS = 3
LR = 1e-5
BATCH_TRAIN = 2
BATCH_EVAL = 4
GRAD_ACCUM = 8            # effective batch = 16
TOP_K = 5                # chunks used as reader context (FIXED across modes)
RECALL_POOL = 50         # chunks retrieved for recall@k diagnostics (>= TOP_K)
CONTEXT_MAX_CHARS = 1800
WORDS_PER_CHUNK_256 = 200  # ~256 BPE tokens for English prose
SMOKE = bool(int(os.environ.get("SMOKE", "0")))


# ----------------------------- input discovery -----------------------------
def _debug_inputs() -> None:
    print(f"=== CHUNK_MODE = {CHUNK_MODE} ===", flush=True)
    print("=== /kaggle/input/ tree (depth 3) ===", flush=True)
    try:
        out = subprocess.run(
            ["find", "/kaggle/input", "-maxdepth", "3", "-printf", "%p (%s bytes)\n"],
            capture_output=True, text=True, timeout=15,
        )
        print(out.stdout[:5000], flush=True)
    except Exception as e:
        print(f"  (find failed: {e})", flush=True)


def _find_one(*names: str, root: str = "/kaggle/input") -> str:
    for nm in names:
        hits = glob.glob(f"{root}/**/{nm}", recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(f"none of {names} under {root}")


def _find_all_model_dirs(root: str = "/kaggle/input") -> list[str]:
    n_expected = int(os.environ.get("N_MODELS_EXPECTED", "1"))
    dirs = []
    for cfg in sorted(glob.glob(f"{root}/**/config.json", recursive=True)):
        d = os.path.dirname(cfg)
        if os.path.exists(f"{d}/pytorch_model.bin") or glob.glob(f"{d}/*.safetensors"):
            if d not in dirs:
                dirs.append(d)
    print(f"=== model dirs discovered ({len(dirs)}), expected {n_expected} ===", flush=True)
    for d in dirs:
        print(f"  {d}", flush=True)
    assert len(dirs) == n_expected, (
        f"expected exactly {n_expected} model dirs, found {len(dirs)}: {dirs}. "
        "Check kernel-metadata.json dataset_sources."
    )
    return dirs


def _find_corpus_dir(root: str = "/kaggle/input") -> str:
    hits = glob.glob(f"{root}/**/dataset_info.json", recursive=True)
    for h in hits:
        d = os.path.dirname(h)
        if glob.glob(f"{d}/*.arrow"):
            return d
    for a in glob.glob(f"{root}/**/*.arrow", recursive=True):
        return os.path.dirname(a)
    raise FileNotFoundError("corpus arrow dir not found under /kaggle/input")


# ----------------------------- corpus load + re-chunk -----------------------------
def load_corpus(corpus_dir: str) -> pd.DataFrame:
    from datasets import load_from_disk

    print(f"loading corpus from {corpus_dir}", flush=True)
    t = time.time()
    ds = load_from_disk(corpus_dir)
    df = ds.to_pandas()
    for col in ("title", "section", "text"):
        if col not in df.columns:
            df[col] = ""
    df["search_text"] = (
        df["title"].fillna("") + ". " + df["section"].fillna("") + ". " + df["text"].fillna("")
    )
    print(f"  corpus loaded: {len(df):,} paragraphs in {time.time()-t:.1f}s", flush=True)
    return df


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def rechunk_corpus(corpus_df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Re-segment each paragraph into the target chunk granularity (B1 ablation knob).

    Returns a DataFrame with `text` (the chunk) and `search_text` (title+section+chunk).
    paragraph mode = identity (search_text already built by load_corpus).
    """
    if mode == "paragraph":
        print(f"  chunk mode=paragraph: corpus kept as-is, {len(corpus_df):,} chunks", flush=True)
        return corpus_df

    t = time.time()
    titles = corpus_df["title"].fillna("").tolist()
    sections = corpus_df["section"].fillna("").tolist()
    texts = corpus_df["text"].fillna("").tolist()
    out_text: list[str] = []
    out_search: list[str] = []
    for ttl, sec, txt in zip(titles, sections, texts):
        if not txt:
            continue
        prefix = f"{ttl}. {sec}. "
        if mode == "sentence":
            pieces = [s for s in _SENT_SPLIT.split(txt) if s.strip()]
        elif mode == "token256":
            words = txt.split()
            pieces = [
                " ".join(words[i : i + WORDS_PER_CHUNK_256])
                for i in range(0, len(words), WORDS_PER_CHUNK_256)
            ] or [txt]
        else:
            raise ValueError(f"unknown CHUNK_MODE: {mode}")
        for p in pieces:
            out_text.append(p)
            out_search.append(prefix + p)
    out = pd.DataFrame({"text": out_text, "search_text": out_search})
    print(f"  chunk mode={mode}: {len(corpus_df):,} paragraphs -> {len(out):,} chunks "
          f"in {time.time()-t:.1f}s", flush=True)
    return out


# ----------------------------- retrieval -----------------------------
def build_context(queries: list[str], corpus_df: pd.DataFrame, top_k: int,
                  pool: int = RECALL_POOL):
    """TF-IDF retrieve. Returns (contexts, pool_texts):
      contexts[i]   = top-`top_k` chunk texts concatenated (trimmed) -> reader context
      pool_texts[i] = up to `pool` retrieved chunk strings (kept for recall@k diagnostics)
    """
    t = time.time()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=2_000_000)
    corpus_mat = vec.fit_transform(corpus_df["search_text"].tolist())  # (N, V)
    print(f"  TF-IDF fit on {corpus_mat.shape[0]:,} docs, vocab={corpus_mat.shape[1]:,}"
          f" in {time.time()-t:.1f}s", flush=True)

    q_mat = vec.transform(queries)               # (Q, V)
    sims = csr_matrix(q_mat @ corpus_mat.T)       # (Q, N) sparse
    texts = corpus_df["text"].tolist()

    contexts: list[str] = []
    pool_texts: list[list[str]] = []
    for i in range(q_mat.shape[0]):
        row = sims.getrow(i)
        if row.nnz == 0:
            contexts.append("")
            pool_texts.append([])
            continue
        order = row.indices[np.argsort(-row.data)[:pool]]
        chunk_strs = [texts[j] for j in order]
        pool_texts.append(chunk_strs)
        contexts.append(" ".join(chunk_strs[:top_k])[:CONTEXT_MAX_CHARS])
    print(f"  retrieved top-{pool} (ctx=top-{top_k}) for {len(contexts)} queries "
          f"in {time.time()-t:.1f}s", flush=True)
    return contexts, pool_texts


def make_query(row: pd.Series) -> str:
    opts = " ".join(str(row[o]) for o in OPTIONS)
    return f"{row['prompt']} {opts}"


# ----------------------------- dataset / model -----------------------------
class MCQDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int, has_label: bool = True):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.has_label = has_label

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        ctx = str(row.get("context", "") or "")
        prompt = str(row["prompt"])
        text_a = f"{ctx} {prompt}" if ctx else prompt
        options = [str(row[o]) for o in OPTIONS]
        enc = self.tokenizer(
            [text_a] * 5,
            options,
            truncation="only_first",
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v for k, v in enc.items()}
        if self.has_label and "answer" in row and pd.notna(row["answer"]):
            item["label"] = torch.tensor(OPTIONS.index(row["answer"]), dtype=torch.long)
        return item


def collate_fn(batch: list[dict]) -> dict:
    out: dict = {}
    for k in batch[0]:
        if k == "label":
            out["labels"] = torch.stack([b["label"] for b in batch])
        else:
            out[k] = torch.stack([b[k] for b in batch])
    return out


def map_at_3(y_true_idx: list[int], probs: np.ndarray) -> float:
    top3 = np.argsort(-probs, axis=1)[:, :3]
    s = []
    for i, t in enumerate(y_true_idx):
        if t in top3[i]:
            s.append(1.0 / (list(top3[i]).index(t) + 1))
        else:
            s.append(0.0)
    return float(np.mean(s))


def compute_metrics_fn(eval_pred) -> dict:
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    return {"map@3": map_at_3(labels.tolist(), probs)}


# ----------------------------- evaluation metrics + error analysis -----------------------------
def _norm(s) -> str:
    return " ".join(str(s).lower().split())


def _supports(chunk: str, gold: str, thresh: float = 0.6) -> bool:
    """Proxy for 'this chunk contains the gold evidence': >= thresh of the gold option's
    content tokens (len>=4) appear in the chunk. Approximation (no true gold-passage labels);
    valid for RELATIVE comparison across chunk modes, not as an absolute recall."""
    g = _norm(gold)
    if not g:
        return False
    toks = [w for w in g.split() if len(w) >= 4] or g.split()
    c = _norm(chunk)
    hit = sum(1 for w in toks if w in c)
    return (hit / len(toks)) >= thresh


def evaluate_and_analyze(vp: np.ndarray, va_df: pd.DataFrame, va_labels: list[int],
                         val_pools: list[list[str]]) -> dict:
    """Compute all val metrics computable with labels + per-question 4-class error analysis.
    Writes /kaggle/working/analysis_{CHUNK_MODE}.csv. Returns a metrics dict (also printed)."""
    order = np.argsort(-vp, axis=1)
    ranks = [list(order[i]).index(va_labels[i]) for i in range(len(va_labels))]

    # --- reader / E2E metrics (5-option prediction vs gold) ---
    m3 = map_at_3(va_labels, vp)
    top1 = float(np.mean([r == 0 for r in ranks]))
    top3 = float(np.mean([r < 3 for r in ranks]))
    mrr = float(np.mean([1.0 / (r + 1) for r in ranks]))
    print(f"\n=== reader metrics (val={len(va_labels)}, labeled hold-out) ===", flush=True)
    print(f"  MAP@3={m3:.4f}  Top1Acc={top1:.4f}  Top3Hit={top3:.4f}  MRR={mrr:.4f}", flush=True)

    # --- retrieval recall@k (proxy) ---
    golds = [str(r[r["answer"]]) for _, r in va_df.iterrows()]
    print("=== retrieval recall@k (proxy: gold content-token coverage>=0.6 in some chunk) ===",
          flush=True)
    recall = {}
    for k in [1, 5, 10, 20, RECALL_POOL]:
        hits = [int(any(_supports(pt, g) for pt in pool[:k]))
                for pool, g in zip(val_pools, golds)]
        recall[k] = float(np.mean(hits)) if hits else 0.0
        print(f"  recall@{k:<3} = {recall[k]:.4f}", flush=True)

    # --- error 4-class + per-question CSV ---
    cls_count = {"correct": 0, "reader-miss": 0, "rank-miss": 0, "retrieval-miss": 0}
    rows = []
    for j, (idx, r) in enumerate(va_df.iterrows()):
        g = golds[j]
        pool = val_pools[j]
        correct = (ranks[j] == 0)
        in_ctx = any(_supports(pt, g) for pt in pool[:TOP_K])
        in_pool = any(_supports(pt, g) for pt in pool[:RECALL_POOL])
        cls = ("correct" if correct else "reader-miss" if in_ctx
               else "rank-miss" if in_pool else "retrieval-miss")
        cls_count[cls] += 1
        rows.append(dict(
            id=r.get("id", idx), gold=r["answer"], gold_text=g[:60],
            pred_top3=" ".join(OPTIONS[i] for i in order[j][:3]),
            correct=correct, gold_in_ctx=in_ctx, gold_in_pool=in_pool,
            gold_rank=ranks[j] + 1, cls=cls,
        ))
    print("=== error 4-class (val) — correct / reader-miss(根拠ありで誤答) / "
          "rank-miss(pool内だがtop-k外) / retrieval-miss(poolにも無し) ===", flush=True)
    for c, n in cls_count.items():
        print(f"  {c:<14}: {n}", flush=True)
    path = f"/kaggle/working/analysis_{CHUNK_MODE}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"saved {path} ({len(rows)} rows)", flush=True)
    return dict(map3=m3, top1=top1, top3=top3, mrr=mrr, recall=recall, cls=cls_count)


class EpochTimerCallback(TrainerCallback):
    def __init__(self):
        self.t0 = None
        self.te = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.t0 = time.time()
        print(f"[train] begin {time.strftime('%H:%M:%S')}", flush=True)

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.te = time.time()

    def on_epoch_end(self, args, state, control, **kwargs):
        if self.t0 is None or self.te is None:
            return
        now = time.time()
        epoch = state.epoch or 0.0
        print(f"[epoch {epoch:5.2f}] epoch={now-self.te:6.1f}s total={(now-self.t0)/60:5.1f}min",
              flush=True)


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_training_args(output_dir: str) -> TrainingArguments:
    common = dict(
        output_dir=output_dir,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_TRAIN,
        per_device_eval_batch_size=BATCH_EVAL,
        gradient_accumulation_steps=GRAD_ACCUM,
        warmup_ratio=0.01,
        learning_rate=LR,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        save_strategy="no",
        load_best_model_at_end=False,
        logging_steps=5,
        lr_scheduler_type="cosine",
        report_to="none",
        seed=SEED,
        gradient_checkpointing=True,
    )
    try:
        return TrainingArguments(eval_strategy="epoch", **common)
    except TypeError:
        return TrainingArguments(evaluation_strategy="epoch", **common)


def train_and_predict(model_dir, tr_df, va_df, test_df, tag):
    print(f"\n========== [{tag}] {model_dir} ==========", flush=True)
    t = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForMultipleChoice.from_pretrained(model_dir).float()
    print(f"  loaded {sum(p.numel() for p in model.parameters())/1e6:.0f}M params "
          f"in {time.time()-t:.1f}s", flush=True)

    train_ds = MCQDataset(tr_df, tokenizer, MAX_LEN_TRAIN, True)
    val_ds = MCQDataset(va_df, tokenizer, MAX_LEN_TRAIN, True)
    test_ds = MCQDataset(test_df, tokenizer, MAX_LEN_INFER, False)

    trainer = Trainer(
        model=model,
        args=make_training_args(f"/kaggle/working/tmp_{tag}"),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate_fn,
        compute_metrics=compute_metrics_fn,
        callbacks=[EpochTimerCallback()],
    )
    trainer.train()

    val_probs = torch.softmax(torch.tensor(trainer.predict(val_ds).predictions), -1).numpy()
    test_probs = torch.softmax(torch.tensor(trainer.predict(test_ds).predictions), -1).numpy()

    del trainer, model, tokenizer, train_ds, val_ds, test_ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return val_probs, test_probs


# ----------------------------- main -----------------------------
def main() -> None:
    set_seed(SEED)
    t_start = time.time()

    _debug_inputs()
    model_dirs = _find_all_model_dirs()
    corpus_dir = _find_corpus_dir()
    train = pd.read_csv(_find_one("train.csv"))
    test = pd.read_csv(_find_one("test.csv"))
    print(f"train: {train.shape}  test: {test.shape}", flush=True)

    if SMOKE:
        train = train.head(8).copy()
        test = test.head(5).copy()
        print(f"[SMOKE] truncated -> train {train.shape} test {test.shape}", flush=True)

    # --- corpus -> re-chunk (B1 knob) -> retrieval context for BOTH train and test ---
    corpus_df = load_corpus(corpus_dir)
    if SMOKE:
        corpus_df = corpus_df.head(20_000).copy()
        print(f"[SMOKE] corpus truncated -> {len(corpus_df)}", flush=True)
    corpus_df = rechunk_corpus(corpus_df, CHUNK_MODE)

    all_queries = [make_query(r) for _, r in train.iterrows()] + \
                  [make_query(r) for _, r in test.iterrows()]
    all_ctx, all_pools = build_context(all_queries, corpus_df, TOP_K)
    train = train.assign(context=all_ctx[: len(train)])
    test = test.assign(context=all_ctx[len(train):])
    train_pools = all_pools[: len(train)]   # for recall@k / error analysis (val has labels)
    print(f"example train context[0][:200]: {train['context'].iloc[0][:200]!r}", flush=True)
    del corpus_df
    gc.collect()

    # --- fixed 80/20 split (same as Cycle 01/02) ---
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(train))
    n_val = max(1, len(train) // 5)
    va_df = train.iloc[perm[:n_val]]
    tr_df = train.iloc[perm[n_val:]]
    va_labels = [OPTIONS.index(a) for a in va_df["answer"].tolist()]
    val_pools = [train_pools[p] for p in perm[:n_val]]   # align with va_df / vp order
    print(f"split: train={len(tr_df)} val={len(va_df)}", flush=True)

    # --- single reader = m2 ---
    vp, tp = train_and_predict(model_dirs[0], tr_df, va_df, test, "m2")
    print(f"\n=== Cycle 03 chunk ablation (CHUNK_MODE={CHUNK_MODE}) ===", flush=True)
    print(f"  m2 (single) val MAP@3 = {map_at_3(va_labels, vp):.4f}  <-- submitted", flush=True)

    # --- all computable metrics + error 4-class analysis (val only; test labels are hidden) ---
    evaluate_and_analyze(vp, va_df, va_labels, val_pools)

    top3 = np.argsort(-tp, axis=1)[:, :3]
    preds = [" ".join(OPTIONS[i] for i in row) for row in top3]
    sub = pd.DataFrame({"id": test["id"], "prediction": preds})
    sub.to_csv("/kaggle/working/submission.csv", index=False)
    print(f"\nsaved submission.csv {sub.shape}\n{sub.head(3).to_string()}", flush=True)
    print(f"\n==== CHUNK_MODE={CHUNK_MODE}  total wall: {(time.time()-t_start)/60:.1f}min ====",
          flush=True)


if __name__ == "__main__":
    main()
