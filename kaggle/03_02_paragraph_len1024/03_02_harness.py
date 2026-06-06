"""
Cycle 03 / 03_02 — MEASUREMENT-FOUNDATION + (max_len & chunk re-compare) HARNESS

Why this notebook exists (read report/03/03_02_*.md + knowledge/03/cycle03_2 first):
  03_01 showed val=40 cannot resolve the effects we care about (SE ~±0.027-0.04 from
  the REAL per-question std ~0.17-0.27, NOT the 0.4 the old plan assumed). So 03_02
  upgrades the *measuring instrument* and, on that instrument, runs the first real
  parameter work — all packed into one cycle (user directive 2026-06-01):

    (infra) dual validation:
       - official val=40  : gold STEM distribution anchor (noisy, but the right question)
       - g-ronimo big-val : ~5.4k general-Wikipedia MCQ, SE ~±0.003 -> tight relative ranking
         (topic-shifted vs STEM, so used for RANKING; official-40 + LB arbitrate transfer)
    (param 1) max_len / context budget (E2): 512 vs 1024  (CONTEXT_MAX_CHARS scales with it)
    (param 2) chunk re-compare (B1 close-out): token256 vs paragraph AT the raised budget
              -> separates "paragraph low because of chunk size" from "...because of truncation"

THE 3 NOTEBOOKS (only the CONFIG block below differs; everything else identical):
    03_02_token256_len512   : CHUNK_MODE=token256 , MAX_LEN=512   (re-confirm 03_01 baseline)
    03_02_token256_len1024  : CHUNK_MODE=token256 , MAX_LEN=1024  (max_len effect = this - len512)
    03_02_paragraph_len1024 : CHUNK_MODE=paragraph, MAX_LEN=1024  (chunk effect@1024 = token256_len1024 - this)

FIXED across all three: reader=m2 single (OpenAssistant/reward-model-deberta-v3-large-v2),
  TF-IDF (1-2gram, max_features=2e6), top-k=5, 3 epochs, lr 1e-5, effective batch 16,
  fp16, gradient checkpointing, seed 42, official 80/20 split (val=40, SEED=42).
  Reader is trained ONLY on official-160 (g-ronimo is eval-only; keeps Cycle-03 reader fixed).

EXECUTION POLICY (CLAUDE.md §3-bis): training/inference run 100% on Kaggle T4 via push.
  No local GPU training. Local = seconds-long dry-run only (imports / a few retrieve rows /
  output-column check). Configure results to come out of the Kaggle Notebook, not locally.

Corpus: mbanaei/all-paraphs-parsed-expanded (2.1M paragraphs). g-ronimo val:
  kunihiro1997/llm-sci-exam-gronimo-bigval (5389 rows, official-overlap removed).
Output: /kaggle/working/submission.csv (m2-single top-3) + analysis_official.csv + analysis_gronimo.csv

Author: Claude Code (with kuru-bushi)
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["N_MODELS_EXPECTED"] = "1"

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

# ============================ CONFIG — THE ONLY LINES THAT DIFFER ============================
CHUNK_MODE = "paragraph"   # one of: "sentence" | "token256" | "paragraph"
MAX_LEN = 1024             # reader train+infer max_length (E2 knob): 512 | 1024
# ============================================================================================

OPTIONS = ["A", "B", "C", "D", "E"]
SEED = 42
EPOCHS = 3
LR = 1e-5
TOP_K = 5
RECALL_POOL = 50
WORDS_PER_CHUNK_256 = 200

# context char budget scales with max_len so a bigger budget is actually USED (closes 03_01 confound)
CONTEXT_MAX_CHARS = int(MAX_LEN * 3.6)        # 512->~1843 (~old 1800), 1024->~3686
# micro-batch shrinks at 1024 to avoid OOM; effective batch held at 16 (no optimization confound)
if MAX_LEN >= 1024:
    BATCH_TRAIN, GRAD_ACCUM, BATCH_EVAL = 1, 16, 2
else:
    BATCH_TRAIN, GRAD_ACCUM, BATCH_EVAL = 2, 8, 4

SMOKE = bool(int(os.environ.get("SMOKE", "0")))


# ----------------------------- input discovery -----------------------------
def _debug_inputs() -> None:
    print(f"=== CHUNK_MODE={CHUNK_MODE}  MAX_LEN={MAX_LEN}  CONTEXT_MAX_CHARS={CONTEXT_MAX_CHARS} "
          f"BATCH_TRAIN={BATCH_TRAIN} GRAD_ACCUM={GRAD_ACCUM} ===", flush=True)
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


def _find_gronimo(root: str = "/kaggle/input") -> str:
    for nm in ("gronimo_val.csv",):
        hits = glob.glob(f"{root}/**/{nm}", recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError("gronimo_val.csv not found — add dataset kunihiro1997/llm-sci-exam-gronimo-bigval")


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
        f"expected exactly {n_expected} model dirs, found {len(dirs)}: {dirs}."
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
    t = time.time()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=2_000_000)
    corpus_mat = vec.fit_transform(corpus_df["search_text"].tolist())
    print(f"  TF-IDF fit on {corpus_mat.shape[0]:,} docs, vocab={corpus_mat.shape[1]:,}"
          f" in {time.time()-t:.1f}s", flush=True)

    texts = corpus_df["text"].tolist()
    contexts: list[str] = []
    pool_texts: list[list[str]] = []
    # transform queries in SMALL batches to bound memory: the (b x 2.35M) sparse
    # similarity product is the RAM spike. 03_01 ran 400 queries at once OK; with
    # g-ronimo (+5.4k queries) a 2000 batch OOM-killed the worker -> use 250 + free each batch.
    BATCH_Q = 250
    for start in range(0, len(queries), BATCH_Q):
        q_mat = vec.transform(queries[start : start + BATCH_Q])
        sims = csr_matrix(q_mat @ corpus_mat.T)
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
        del q_mat, sims
        gc.collect()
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
    g = _norm(gold)
    if not g:
        return False
    toks = [w for w in g.split() if len(w) >= 4] or g.split()
    c = _norm(chunk)
    hit = sum(1 for w in toks if w in c)
    return (hit / len(toks)) >= thresh


def evaluate_and_analyze(vp: np.ndarray, va_df: pd.DataFrame, va_labels: list[int],
                         val_pools: list[list[str]], tag: str) -> dict:
    """All label-computable val metrics + per-question 4-class error analysis for split `tag`.
    Writes /kaggle/working/analysis_{tag}.csv. tag in {official, gronimo}."""
    order = np.argsort(-vp, axis=1)
    ranks = [list(order[i]).index(va_labels[i]) for i in range(len(va_labels))]
    n = len(va_labels)

    m3 = map_at_3(va_labels, vp)
    top1 = float(np.mean([r == 0 for r in ranks]))
    top3 = float(np.mean([r < 3 for r in ranks]))
    mrr = float(np.mean([1.0 / (r + 1) for r in ranks]))
    # per-question MAP@3 std -> SE (so report can quote the true noise, not an assumed std)
    per_q = np.array([1.0 / (r + 1) if r < 3 else 0.0 for r in ranks])
    se = float(per_q.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    print(f"\n=== [{tag}] reader metrics (val={n}) ===", flush=True)
    print(f"  MAP@3={m3:.4f} (SE={se:.4f})  Top1={top1:.4f}  Top3={top3:.4f}  MRR={mrr:.4f}",
          flush=True)

    golds = [str(r[r["answer"]]) for _, r in va_df.iterrows()]
    recall = {}
    print(f"=== [{tag}] retrieval recall@k (proxy: gold content-token coverage>=0.6) ===",
          flush=True)
    for k in [1, 5, 10, 20, RECALL_POOL]:
        hits = [int(any(_supports(pt, g) for pt in pool[:k]))
                for pool, g in zip(val_pools, golds)]
        recall[k] = float(np.mean(hits)) if hits else 0.0
        print(f"  recall@{k:<3} = {recall[k]:.4f}", flush=True)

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
    print(f"=== [{tag}] error 4-class ===", flush=True)
    for c, cnt in cls_count.items():
        print(f"  {c:<14}: {cnt}", flush=True)
    path = f"/kaggle/working/analysis_{tag}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"saved {path} ({len(rows)} rows)", flush=True)
    return dict(tag=tag, n=n, map3=m3, se=se, top1=top1, top3=top3, mrr=mrr,
                recall=recall, cls=cls_count)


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


def train_and_predict(model_dir, tr_df, eval_dfs: dict, tag: str) -> dict:
    """Train on tr_df once; predict (softmax probs) for every df in eval_dfs.
    eval_dfs: {name -> df}. Returns {name -> probs}."""
    print(f"\n========== [{tag}] {model_dir} ==========", flush=True)
    t = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForMultipleChoice.from_pretrained(model_dir).float()
    print(f"  loaded {sum(p.numel() for p in model.parameters())/1e6:.0f}M params "
          f"in {time.time()-t:.1f}s", flush=True)

    train_ds = MCQDataset(tr_df, tokenizer, MAX_LEN, True)
    trainer = Trainer(
        model=model,
        args=make_training_args(f"/kaggle/working/tmp_{tag}"),
        train_dataset=train_ds,
        eval_dataset=MCQDataset(eval_dfs["official"], tokenizer, MAX_LEN, True),
        data_collator=collate_fn,
        compute_metrics=compute_metrics_fn,
        callbacks=[EpochTimerCallback()],
    )
    trainer.train()

    out = {}
    for name, df in eval_dfs.items():
        ds = MCQDataset(df, tokenizer, MAX_LEN, "answer" in df.columns)
        out[name] = torch.softmax(torch.tensor(trainer.predict(ds).predictions), -1).numpy()
        print(f"  predicted [{name}] n={len(df)}", flush=True)

    del trainer, model, tokenizer, train_ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


# ----------------------------- main -----------------------------
def main() -> None:
    set_seed(SEED)
    t_start = time.time()

    _debug_inputs()
    model_dirs = _find_all_model_dirs()
    corpus_dir = _find_corpus_dir()
    train = pd.read_csv(_find_one("train.csv"))
    test = pd.read_csv(_find_one("test.csv"))
    gronimo = pd.read_csv(_find_gronimo())
    print(f"train: {train.shape}  test: {test.shape}  gronimo: {gronimo.shape}", flush=True)

    if SMOKE:
        train = train.head(8).copy()
        test = test.head(5).copy()
        gronimo = gronimo.head(6).copy()
        print(f"[SMOKE] truncated", flush=True)

    corpus_df = load_corpus(corpus_dir)
    if SMOKE:
        corpus_df = corpus_df.head(20_000).copy()
    corpus_df = rechunk_corpus(corpus_df, CHUNK_MODE)

    # retrieve context for train + test + gronimo in one TF-IDF fit
    n_tr, n_te, n_gr = len(train), len(test), len(gronimo)
    all_queries = ([make_query(r) for _, r in train.iterrows()]
                   + [make_query(r) for _, r in test.iterrows()]
                   + [make_query(r) for _, r in gronimo.iterrows()])
    all_ctx, all_pools = build_context(all_queries, corpus_df, TOP_K)
    train = train.assign(context=all_ctx[:n_tr])
    test = test.assign(context=all_ctx[n_tr:n_tr + n_te])
    gronimo = gronimo.assign(context=all_ctx[n_tr + n_te:])
    train_pools = all_pools[:n_tr]
    gronimo_pools = all_pools[n_tr + n_te:]
    print(f"example train ctx[0][:160]: {train['context'].iloc[0][:160]!r}", flush=True)
    del corpus_df
    gc.collect()

    # official 80/20 split (SEED=42) -> tr=160, official val=40 (gold anchor)
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(train))
    n_val = max(1, len(train) // 5)
    va_df = train.iloc[perm[:n_val]]
    tr_df = train.iloc[perm[n_val:]]
    va_labels = [OPTIONS.index(a) for a in va_df["answer"].tolist()]
    val_pools = [train_pools[p] for p in perm[:n_val]]
    gr_labels = [OPTIONS.index(a) for a in gronimo["answer"].tolist()]
    print(f"split: train={len(tr_df)} official_val={len(va_df)} gronimo_val={len(gronimo)}",
          flush=True)

    # train once (official-160), predict official-val + gronimo-val + competition test
    probs = train_and_predict(
        model_dirs[0], tr_df,
        {"official": va_df, "gronimo": gronimo, "test": test}, "m2",
    )

    print(f"\n=== 03_02 harness (CHUNK_MODE={CHUNK_MODE}, MAX_LEN={MAX_LEN}) ===", flush=True)
    m_off = evaluate_and_analyze(probs["official"], va_df, va_labels, val_pools, "official")
    m_gr = evaluate_and_analyze(probs["gronimo"], gronimo, gr_labels, gronimo_pools, "gronimo")
    print(f"\n>>> SUMMARY  official MAP@3={m_off['map3']:.4f}(SE{m_off['se']:.4f})  "
          f"gronimo MAP@3={m_gr['map3']:.4f}(SE{m_gr['se']:.4f})  "
          f"[CHUNK={CHUNK_MODE} MAX_LEN={MAX_LEN}]", flush=True)

    top3 = np.argsort(-probs["test"], axis=1)[:, :3]
    preds = [" ".join(OPTIONS[i] for i in row) for row in top3]
    sub = pd.DataFrame({"id": test["id"], "prediction": preds})
    sub.to_csv("/kaggle/working/submission.csv", index=False)
    print(f"\nsaved submission.csv {sub.shape}\n{sub.head(3).to_string()}", flush=True)
    print(f"\n==== CHUNK={CHUNK_MODE} MAX_LEN={MAX_LEN} total wall: "
          f"{(time.time()-t_start)/60:.1f}min ====", flush=True)


if __name__ == "__main__":
    main()
