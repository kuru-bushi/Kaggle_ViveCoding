"""
Cycle 02 — Kaggle Submission Notebook — RAG (TF-IDF retrieval) + 3-DeBERTa ensemble

This is the FIRST Cycle-02 submission. It adds retrieval context to the exact
Cycle-01 ensemble (m1/m2/m3, mean+max blending) and serves THREE of our planned
files from ONE notebook:
  - 案② f1  : m1/m2/m3 with context, mean+max ensemble        (submission.csv)
  - 案③ g1  : m2-with-context alone (read from the printed log / per-model probs)

Pipeline (days 7th-place "MB 270K + TF-IDF" method, on the same corpus):
  corpus = mbanaei/all-paraphs-parsed-expanded  (270K STEM paragraphs, cols: title/section/text)
    -> TF-IDF vectorizer fit on corpus `text`
    -> query = prompt + 5 options ; retrieve top-k paragraphs
    -> context = top-k `text` concatenated
  reader (x3 DeBERTa-v3-large, fine-tuned fresh on train.csv WITH context):
    input text_a = "{context} {prompt}", text_b = option   (5 parallel -> MCQ logits)
  ensemble = mean + max of softmax probs over the 3 models (days 7th-place construction)

CRITICAL design point (knowledge/search/04 principle 4 — train/test consistency):
  Context is injected into BOTH training and inference rows. Retrieving context only
  at inference would leave the models unable to use it -> ~0 gain. This is the make-or-break.

Ablation vs Cycle 01:
  closed-book ensemble already submitted = ref 53157358 (Public 0.684144).
  retrieval Δ = (this LB) - 0.684144 . No closed-book control re-run needed.

Design choices for minimum execution time (kaggle/README.md Submit-code convention):
- Pre-uploaded datasets, no in-notebook download (internet OFF)
- No checkpointing (single-shot; scoring is a fresh re-run)
- fp16, single GPU, sequential train+free between models to fit T4 16GB

Inputs (mounted by Kaggle):
- /kaggle/input/kaggle-llm-science-exam/{train.csv,test.csv}
- /kaggle/input/all-paraphs-parsed-expanded/  (HF-datasets arrow shards)
- three DeBERTa weight datasets (m1/m2/m3)
Output:
- /kaggle/working/submission.csv

Author: Claude Code (with kuru-bushi)
"""
from __future__ import annotations

import os

# Single GPU only (DataParallel duplicates memory -> OOM). Set BEFORE torch import.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
# 案③ g1: m2-with-context alone -> expect exactly 1 mounted model dir.
os.environ["N_MODELS_EXPECTED"] = "1"

import gc
import glob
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

OPTIONS = ["A", "B", "C", "D", "E"]
# Context makes inputs longer -> bump lengths vs Cycle 01 (256/384). T4 fits 512 @ batch=2.
MAX_LEN_TRAIN = 512
MAX_LEN_INFER = 512
SEED = 42
EPOCHS = 3
LR = 1e-5
BATCH_TRAIN = 2
BATCH_EVAL = 4
GRAD_ACCUM = 8          # effective batch = 16
TOP_K = 5               # paragraphs retrieved per question (days used top-5)
CONTEXT_MAX_CHARS = 1800  # trim concatenated context so prompt isn't truncated away
SMOKE = bool(int(os.environ.get("SMOKE", "0")))  # local 5-row wiring test


# ----------------------------- input discovery -----------------------------
def _debug_inputs() -> None:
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
    """Find every dir with config.json AND a weights file.

    Expect EXACTLY N_MODELS_EXPECTED (default 3 for the ensemble; set to 1 for the
    m2-only 案③ g1 variant). Fail loud on mismatch: a one-shot submission can't be undone.
    """
    n_expected = int(os.environ.get("N_MODELS_EXPECTED", "3"))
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
    """Locate the all-paraphs-parsed-expanded arrow dataset dir."""
    hits = glob.glob(f"{root}/**/dataset_info.json", recursive=True)
    for h in hits:
        d = os.path.dirname(h)
        if glob.glob(f"{d}/*.arrow"):
            return d
    # fallback: any dir holding arrow shards
    for a in glob.glob(f"{root}/**/*.arrow", recursive=True):
        return os.path.dirname(a)
    raise FileNotFoundError("corpus arrow dir not found under /kaggle/input")


# ----------------------------- retrieval -----------------------------
def load_corpus(corpus_dir: str) -> pd.DataFrame:
    """Load the HF-datasets arrow shards -> DataFrame with a `text` column."""
    from datasets import load_from_disk

    print(f"loading corpus from {corpus_dir}", flush=True)
    t = time.time()
    ds = load_from_disk(corpus_dir)
    df = ds.to_pandas()
    # Build a searchable field: title + section + text gives sparse retrieval more handles.
    for col in ("title", "section", "text"):
        if col not in df.columns:
            df[col] = ""
    df["search_text"] = (
        df["title"].fillna("") + ". " + df["section"].fillna("") + ". " + df["text"].fillna("")
    )
    print(f"  corpus loaded: {len(df):,} paragraphs in {time.time()-t:.1f}s", flush=True)
    return df


def build_context(
    queries: list[str], corpus_df: pd.DataFrame, top_k: int
) -> list[str]:
    """TF-IDF fit on corpus, retrieve top-k paragraphs per query, return concatenated context."""
    t = time.time()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=2_000_000)
    corpus_mat = vec.fit_transform(corpus_df["search_text"].tolist())  # (N, V)
    print(f"  TF-IDF fit on {corpus_mat.shape[0]:,} docs, vocab={corpus_mat.shape[1]:,}"
          f" in {time.time()-t:.1f}s", flush=True)

    q_mat = vec.transform(queries)                       # (Q, V)
    sims = q_mat @ corpus_mat.T                           # (Q, N) sparse
    sims = csr_matrix(sims)
    texts = corpus_df["text"].tolist()

    contexts: list[str] = []
    for i in range(q_mat.shape[0]):
        row = sims.getrow(i)
        if row.nnz == 0:
            contexts.append("")
            continue
        idx = row.indices
        dat = row.data
        top = idx[np.argsort(-dat)[:top_k]]
        ctx = " ".join(texts[j] for j in top)
        contexts.append(ctx[:CONTEXT_MAX_CHARS])
    print(f"  retrieved top-{top_k} for {len(contexts)} queries in {time.time()-t:.1f}s",
          flush=True)
    return contexts


def make_query(row: pd.Series) -> str:
    opts = " ".join(str(row[o]) for o in OPTIONS)
    return f"{row['prompt']} {opts}"


# ----------------------------- dataset / model -----------------------------
class MCQDataset(Dataset):
    """text_a = context + prompt ; text_b = option. 5 parallel -> MCQ."""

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
            truncation="only_first",   # keep the option, trim context/prompt side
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
        gradient_checkpointing=True,   # 512 len needs it on 16GB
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

    # --- retrieval: build context for BOTH train and test (train/test consistency) ---
    corpus_df = load_corpus(corpus_dir)
    if SMOKE:
        corpus_df = corpus_df.head(20_000).copy()  # tiny corpus just to exercise wiring
        print(f"[SMOKE] corpus truncated -> {len(corpus_df)}", flush=True)

    all_queries = [make_query(r) for _, r in train.iterrows()] + \
                  [make_query(r) for _, r in test.iterrows()]
    all_ctx = build_context(all_queries, corpus_df, TOP_K)
    train = train.assign(context=all_ctx[: len(train)])
    test = test.assign(context=all_ctx[len(train):])
    print(f"example train context[0][:200]: {train['context'].iloc[0][:200]!r}", flush=True)
    del corpus_df
    gc.collect()

    # --- fixed 80/20 split shared across models ---
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(train))
    n_val = max(1, len(train) // 5)
    va_df = train.iloc[perm[:n_val]]
    tr_df = train.iloc[perm[n_val:]]
    va_labels = [OPTIONS.index(a) for a in va_df["answer"].tolist()]
    print(f"split: train={len(tr_df)} val={len(va_df)}", flush=True)

    val_stack, test_stack = [], []
    for k, mdir in enumerate(model_dirs, 1):
        vp, tp = train_and_predict(mdir, tr_df, va_df, test, f"m{k}")
        val_stack.append(vp)
        test_stack.append(tp)
        print(f"  [m{k}] val MAP@3 (with context) = {map_at_3(va_labels, vp):.4f}", flush=True)

    val_stack = np.stack(val_stack, 0)
    test_stack = np.stack(test_stack, 0)

    def mean_plus_max(s):
        return s.mean(0) + s.max(0)

    print("\n=== validation MAP@3 (Cycle 02, with TF-IDF context) ===", flush=True)
    for k in range(val_stack.shape[0]):
        print(f"  m{k+1} alone          : {map_at_3(va_labels, val_stack[k]):.4f}", flush=True)
    print(f"  ensemble (mean)     : {map_at_3(va_labels, val_stack.mean(0)):.4f}", flush=True)
    print(f"  ensemble (mean+max) : {map_at_3(va_labels, mean_plus_max(val_stack)):.4f}  <-- submitted",
          flush=True)
    print("  (案③ g1 reference = the strongest single 'mX alone' above, m2 = OpenAssistant)",
          flush=True)

    test_score = mean_plus_max(test_stack)
    top3 = np.argsort(-test_score, axis=1)[:, :3]
    preds = [" ".join(OPTIONS[i] for i in row) for row in top3]
    sub = pd.DataFrame({"id": test["id"], "prediction": preds})
    sub.to_csv("/kaggle/working/submission.csv", index=False)
    print(f"\nsaved submission.csv {sub.shape}\n{sub.head(3).to_string()}", flush=True)
    print(f"\n==== total wall: {(time.time()-t_start)/60:.1f}min ====", flush=True)


if __name__ == "__main__":
    main()
