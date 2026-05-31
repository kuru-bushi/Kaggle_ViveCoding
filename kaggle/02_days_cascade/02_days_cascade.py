"""
Cycle 02 案① — days 7th-place 4-STAGE CASCADE, faithful replica with LLM->DeBERTa swap

Faithfully reproduces the days 7th-place ensemble FIGURE (1st/2nd/3rd/4th stage cascade
with max-prob gates 0.95 / 0.9 / 0.7), but per user instruction (2026-05-31) the three
4th-stage LLMs are REPLACED by our Cycle-01 DeBERTa models m1/m2/m3. Result: an
all-DeBERTa cascade — no LLM training needed, fits Kaggle T4.

The article's 11 slots come from MODEL x CONTEXT. We have 3 trained DeBERTa (m1/m2/m3)
and 1 retrieval (TF-IDF on 270K). To populate 11 slots we use the article's own TTA
device: retrieve top-20 paragraphs, then slice into 4 views (the article sliced retrieval
ranking into 4 TTA slices). Each (model, view) pair is one slot.

  view A = ranks[0:5]
  view B = rank[0] + ranks[5:10]
  view C = rank[0] + ranks[10:15]
  view D = rank[0] + ranks[15:20]

11 slots (weights copied from the article's final-submission table; LLM rows -> m1/m2/m3):
  #   model  view  stage  weight     article row it mirrors
  1   m1     A     1st    1.0        DeBERTa v1 @ Wikipedia
  2   m1     B     2nd    1.0        DeBERTa v1 @ MB270K-TFIDF
  3   m1     A     3rd    0.5        DeBERTa v2 @ Wikipedia
  4   m1     C     3rd    0.5        DeBERTa v2 @ MB270K-ST
  5   m3     A     3rd    0.5        DeBERTa 1024 @ Wikipedia
  6   m3     C     3rd    0.5        DeBERTa 1024 @ MB270K-ST
  7   m3     D     3rd    0.5        DeBERTa v3 @ Cohere
  8   m3     B     3rd    0.5        DeBERTa v3 @ MB270K-TFIDF
  9   m1     A     4th    1.25       Mistral-RM @ Wikipedia        <- LLM swap
  10  m2     B     4th    1.5        Mistral-RM @ MB270K-TFIDF     <- LLM swap (m2 strongest -> top weight)
  11  m3     A     4th    1.25       OpenOrca-13B @ Wikipedia      <- LLM swap

Cascade (article-faithful): for each question, accumulate slots stage by stage as a
weighted (mean+max) blend. After 1st stage, questions whose current max prob > 0.95 are
FINALIZED (their later-stage slots are not added). 2nd gate 0.9, 3rd gate 0.7, 4th = rest.
With all models cheap (DeBERTa), the gate is faithful to the figure though not needed for
the 9h limit — we keep it to reproduce the construction exactly.

Training: m1/m2/m3 each fine-tuned ONCE on train.csv with view-A context (TTA only varies
at inference). No LLM training.

Inputs (mounted): kaggle-llm-science-exam, all-paraphs-parsed-expanded, m1/m2/m3 weights.
Output: /kaggle/working/submission.csv

Author: Claude Code (with kuru-bushi)
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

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
MAX_LEN_TRAIN = 512
MAX_LEN_INFER = 512
SEED = 42
EPOCHS = 3
LR = 1e-5
BATCH_TRAIN = 2
BATCH_EVAL = 4
GRAD_ACCUM = 8
RETRIEVE_N = 20            # top-20 then sliced into 4 TTA views
CONTEXT_MAX_CHARS = 1800
GATES = {"1st": 0.95, "2nd": 0.90, "3rd": 0.70}  # article-faithful cascade gates
SMOKE = bool(int(os.environ.get("SMOKE", "0")))

# (model_key, view, stage, weight) — model_key indexes the discovered m1/m2/m3 by role.
# We map discovered dirs to roles by matching known substrings (see _role_of_dir).
SLOTS = [
    ("m1", "A", "1st", 1.0),
    ("m1", "B", "2nd", 1.0),
    ("m1", "A", "3rd", 0.5),
    ("m1", "C", "3rd", 0.5),
    ("m3", "A", "3rd", 0.5),
    ("m3", "C", "3rd", 0.5),
    ("m3", "D", "3rd", 0.5),
    ("m3", "B", "3rd", 0.5),
    ("m1", "A", "4th", 1.25),
    ("m2", "B", "4th", 1.5),
    ("m3", "A", "4th", 1.25),
]
VIEWS = {
    "A": lambda r: r[0:5],
    "B": lambda r: [r[0]] + r[5:10],
    "C": lambda r: [r[0]] + r[10:15],
    "D": lambda r: [r[0]] + r[15:20],
}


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


def _role_of_dir(d: str) -> str | None:
    """Map a weight dir to m1/m2/m3 by known dataset substrings."""
    low = d.lower()
    if "openassist" in low or "reward" in low:
        return "m2"
    if "squad" in low:
        return "m3"
    if "deberta-v3-large-hf" in low or "radek" in low or "microsoft" in low:
        return "m1"
    return None


def _find_model_dirs_by_role(root: str = "/kaggle/input") -> dict[str, str]:
    roles: dict[str, str] = {}
    for cfg in sorted(glob.glob(f"{root}/**/config.json", recursive=True)):
        d = os.path.dirname(cfg)
        if not (os.path.exists(f"{d}/pytorch_model.bin") or glob.glob(f"{d}/*.safetensors")):
            continue
        r = _role_of_dir(d)
        if r and r not in roles:
            roles[r] = d
    print(f"=== model roles discovered: { {k: v for k, v in roles.items()} } ===", flush=True)
    if not SMOKE:
        assert set(roles) == {"m1", "m2", "m3"}, (
            f"expected m1/m2/m3, got {roles}. Check kernel-metadata dataset_sources / _role_of_dir."
        )
    return roles


def _find_corpus_dir(root: str = "/kaggle/input") -> str:
    for h in glob.glob(f"{root}/**/dataset_info.json", recursive=True):
        d = os.path.dirname(h)
        if glob.glob(f"{d}/*.arrow"):
            return d
    for a in glob.glob(f"{root}/**/*.arrow", recursive=True):
        return os.path.dirname(a)
    raise FileNotFoundError("corpus arrow dir not found")


# ----------------------------- retrieval -----------------------------
def load_corpus(corpus_dir: str) -> pd.DataFrame:
    from datasets import load_from_disk
    print(f"loading corpus from {corpus_dir}", flush=True)
    t = time.time()
    df = load_from_disk(corpus_dir).to_pandas()
    for col in ("title", "section", "text"):
        if col not in df.columns:
            df[col] = ""
    df["search_text"] = df["title"].fillna("") + ". " + df["section"].fillna("") + ". " + df["text"].fillna("")
    print(f"  corpus loaded: {len(df):,} paragraphs in {time.time()-t:.1f}s", flush=True)
    return df


def retrieve_ranklists(queries, corpus_df, top_n):
    """Return, per query, the list of top_n retrieved paragraph TEXTS (rank-ordered)."""
    t = time.time()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=2_000_000)
    corpus_mat = vec.fit_transform(corpus_df["search_text"].tolist())
    print(f"  TF-IDF fit {corpus_mat.shape} in {time.time()-t:.1f}s", flush=True)
    q_mat = vec.transform(queries)
    sims = csr_matrix(q_mat @ corpus_mat.T)
    texts = corpus_df["text"].tolist()
    ranklists = []
    for i in range(q_mat.shape[0]):
        row = sims.getrow(i)
        if row.nnz == 0:
            ranklists.append([])
            continue
        top = row.indices[np.argsort(-row.data)[:top_n]]
        ranklists.append([texts[j] for j in top])
    print(f"  retrieved top-{top_n} for {len(ranklists)} queries in {time.time()-t:.1f}s", flush=True)
    return ranklists


def view_context(ranklist: list[str], view: str) -> str:
    if not ranklist:
        return ""
    idx = VIEWS[view](list(range(len(ranklist))))
    ctx = " ".join(ranklist[j] for j in idx if j < len(ranklist))
    return ctx[:CONTEXT_MAX_CHARS]


def make_query(row: pd.Series) -> str:
    return f"{row['prompt']} " + " ".join(str(row[o]) for o in OPTIONS)


# ----------------------------- dataset / model -----------------------------
class MCQDataset(Dataset):
    def __init__(self, df, tokenizer, max_len, contexts, has_label=True):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.contexts = contexts  # list[str] aligned to df rows
        self.has_label = has_label

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        ctx = str(self.contexts[idx] or "")
        prompt = str(row["prompt"])
        text_a = f"{ctx} {prompt}" if ctx else prompt
        options = [str(row[o]) for o in OPTIONS]
        enc = self.tokenizer(
            [text_a] * 5, options,
            truncation="only_first", max_length=self.max_len,
            padding="max_length", return_tensors="pt",
        )
        item = {k: v for k, v in enc.items()}
        if self.has_label and "answer" in row and pd.notna(row["answer"]):
            item["label"] = torch.tensor(OPTIONS.index(row["answer"]), dtype=torch.long)
        return item


def collate_fn(batch):
    out = {}
    for k in batch[0]:
        out["labels" if k == "label" else k] = torch.stack(
            [b["label" if k == "label" else k] for b in batch]
        )
    return out


def map_at_3(y_true_idx, probs):
    top3 = np.argsort(-probs, axis=1)[:, :3]
    s = []
    for i, t in enumerate(y_true_idx):
        s.append(1.0 / (list(top3[i]).index(t) + 1) if t in top3[i] else 0.0)
    return float(np.mean(s))


def compute_metrics_fn(eval_pred):
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    return {"map@3": map_at_3(labels.tolist(), probs)}


class EpochTimerCallback(TrainerCallback):
    def on_train_begin(self, args, state, control, **k):
        self.t0 = time.time(); print(f"[train] begin {time.strftime('%H:%M:%S')}", flush=True)
    def on_epoch_end(self, args, state, control, **k):
        print(f"[epoch {state.epoch:.2f}] total={(time.time()-self.t0)/60:.1f}min", flush=True)


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_training_args(output_dir):
    common = dict(
        output_dir=output_dir, num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_TRAIN, per_device_eval_batch_size=BATCH_EVAL,
        gradient_accumulation_steps=GRAD_ACCUM, warmup_ratio=0.01, learning_rate=LR,
        weight_decay=0.01, fp16=torch.cuda.is_available(), save_strategy="no",
        load_best_model_at_end=False, logging_steps=20, lr_scheduler_type="cosine",
        report_to="none", seed=SEED, gradient_checkpointing=True,
    )
    try:
        return TrainingArguments(eval_strategy="no", **common)
    except TypeError:
        return TrainingArguments(evaluation_strategy="no", **common)


def train_model(model_dir, tr_df, tr_ctx, tag):
    print(f"\n===== train [{tag}] {model_dir} =====", flush=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForMultipleChoice.from_pretrained(model_dir).float()
    ds = MCQDataset(tr_df, tok, MAX_LEN_TRAIN, tr_ctx, has_label=True)
    trainer = Trainer(
        model=model, args=make_training_args(f"/kaggle/working/tmp_{tag}"),
        train_dataset=ds, data_collator=collate_fn, callbacks=[EpochTimerCallback()],
    )
    trainer.train()
    return trainer, tok


def predict_probs(trainer, tok, df, contexts):
    ds = MCQDataset(df, tok, MAX_LEN_INFER, contexts, has_label=False)
    raw = trainer.predict(ds).predictions
    return torch.softmax(torch.tensor(raw), dim=-1).numpy()


# ----------------------------- cascade aggregation -----------------------------
def cascade_blend(slot_probs, slot_meta, n_rows):
    """Article-faithful 4-stage cascade.

    slot_probs[k]: (n_rows, 5) softmax for slot k. slot_meta[k]=(model,view,stage,weight).

    Two distinct quantities (this separation is the v3 bugfix):
      - GATE: decided on the RAW per-stage softmax confidence (max prob of the stage's
        own predictions, averaged over that stage's slots), matching the article which
        finalizes "questions with max probability > threshold". NOT on the weighted blend.
      - SCORE: the final ranking uses the accumulated weighted (mean + max), as before.

    For each row, accumulate slots stage by stage. After each gated stage, rows whose
    RAW stage confidence exceeds the gate are FINALIZED (later-stage slots skipped).
    Returns (final_scores (n_rows,5), finalized_stage per row).
    """
    order = ["1st", "2nd", "3rd", "4th"]
    by_stage = {s: [k for k, m in enumerate(slot_meta) if m[2] == s] for s in order}

    wsum = np.zeros((n_rows, 5))   # accumulated weighted sum (for mean)
    wmax = np.zeros((n_rows, 5))   # accumulated weighted max
    wtot = np.zeros((n_rows, 1))   # accumulated weight (for mean denom)
    final_score = np.zeros((n_rows, 5))
    finalized = np.zeros(n_rows, dtype=bool)
    final_stage = np.full(n_rows, "4th", dtype=object)

    for s in order:
        # raw (unweighted) softmax averaged over this stage's slots -> gate confidence
        stage_raw = np.mean([slot_probs[k] for k in by_stage[s]], axis=0)  # (n_rows,5)
        for k in by_stage[s]:
            w = slot_meta[k][3]
            p = slot_probs[k] * w
            upd = ~finalized
            wsum[upd] += p[upd]
            wmax[upd] = np.maximum(wmax[upd], p[upd])
            wtot[upd] += w
        mean = np.divide(wsum, np.maximum(wtot, 1e-9))
        blend = mean + wmax
        newly = (~finalized)
        final_score[newly] = blend[newly]
        final_stage[newly] = s
        if s in GATES:
            conf = stage_raw.max(axis=1)          # RAW softmax max, article-faithful gate
            to_final = newly & (conf > GATES[s])
            finalized[to_final] = True
    return final_score, final_stage


# ----------------------------- main -----------------------------
def main():
    set_seed(SEED)
    t0 = time.time()
    _debug_inputs()
    roles = _find_model_dirs_by_role()
    corpus_dir = _find_corpus_dir()
    train = pd.read_csv(_find_one("train.csv"))
    test = pd.read_csv(_find_one("test.csv"))
    print(f"train {train.shape} test {test.shape}", flush=True)

    if SMOKE:
        train = train.head(8).copy(); test = test.head(5).copy()
        for r in ("m1", "m2", "m3"):
            roles.setdefault(r, next(iter(roles.values())))
        print("[SMOKE] truncated", flush=True)

    corpus_df = load_corpus(corpus_dir)
    if SMOKE:
        corpus_df = corpus_df.head(20000).copy()

    queries = [make_query(r) for _, r in train.iterrows()] + \
              [make_query(r) for _, r in test.iterrows()]
    ranks = retrieve_ranklists(queries, corpus_df, RETRIEVE_N)
    tr_ranks = ranks[: len(train)]
    te_ranks = ranks[len(train):]
    del corpus_df; gc.collect()

    # fixed 80/20 split for a val signal
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(train))
    n_val = max(1, len(train) // 5)
    va_idx, tr_idx = perm[:n_val], perm[n_val:]
    va_labels = [OPTIONS.index(a) for a in train.iloc[va_idx]["answer"].tolist()]

    # train context = view A (TTA varies only at inference)
    tr_ctx_A = [view_context(tr_ranks[i], "A") for i in tr_idx]
    tr_df = train.iloc[tr_idx]

    # Which views each role must predict (union over its slots) — avoids redundant forward passes.
    role_views: dict[str, set] = {"m1": set(), "m2": set(), "m3": set()}
    for (role, view, stage, w) in SLOTS:
        role_views[role].add(view)

    va_df = train.iloc[va_idx]
    # Per (role,view) cached probs; filled one model at a time so only ONE DeBERTa is on GPU.
    val_pred: dict[tuple, np.ndarray] = {}
    test_pred: dict[tuple, np.ndarray] = {}
    for role in ("m1", "m2", "m3"):
        trainer, tok = train_model(roles[role], tr_df, tr_ctx_A, role)
        for view in sorted(role_views[role]):
            va_ctx = [view_context(tr_ranks[i], view) for i in va_idx]
            te_ctx = [view_context(te_ranks[i], view) for i in range(len(test))]
            val_pred[(role, view)] = predict_probs(trainer, tok, va_df, va_ctx)
            test_pred[(role, view)] = predict_probs(trainer, tok, test, te_ctx)
            print(f"  [{role}/{view}] predicted val+test", flush=True)
        # free this model before training the next (fixes OOM: never hold 3 DeBERTa at once)
        del trainer, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # assemble per-slot probability lists from the cache
    val_slots = [val_pred[(role, view)] for (role, view, stage, w) in SLOTS]
    test_slots = [test_pred[(role, view)] for (role, view, stage, w) in SLOTS]

    # --- per-(role,view) val MAP@3 (full diagnostic) ---
    print("\n=== per-(role,view) val MAP@3 ===", flush=True)
    for (role, view) in sorted(val_pred.keys()):
        print(f"  {role}/{view}: {map_at_3(va_labels, val_pred[(role, view)]):.4f}", flush=True)
    print("=== per-slot val MAP@3 (with weight) ===", flush=True)
    for k, (role, view, stage, w) in enumerate(SLOTS):
        print(f"  slot{k+1:>2} {role}/{view} {stage} w={w}: "
              f"{map_at_3(va_labels, val_slots[k]):.4f}", flush=True)

    # --- validation (measure cascade vs flat) ---
    val_score, val_stage = cascade_blend(val_slots, SLOTS, len(va_idx))
    print("\n=== validation MAP@3 ===", flush=True)
    print(f"  cascade (4-stage, gates {GATES})  : {map_at_3(va_labels, val_score):.4f}", flush=True)
    flat = sum(val_slots[k] * SLOTS[k][3] for k in range(len(SLOTS)))
    print(f"  flat weighted sum (no cascade)    : {map_at_3(va_labels, flat):.4f}", flush=True)
    uniq, cnt = np.unique(val_stage, return_counts=True)
    print(f"  finalized-stage distribution: {dict(zip(uniq.tolist(), cnt.tolist()))}", flush=True)

    # --- test (test_slots already assembled above from per-model cache) ---
    test_score, test_stage = cascade_blend(test_slots, SLOTS, len(test))
    top3 = np.argsort(-test_score, axis=1)[:, :3]
    preds = [" ".join(OPTIONS[i] for i in row) for row in top3]
    sub = pd.DataFrame({"id": test["id"], "prediction": preds})
    sub.to_csv("/kaggle/working/submission.csv", index=False)
    uniq, cnt = np.unique(test_stage, return_counts=True)
    print(f"\ntest finalized-stage distribution: {dict(zip(uniq.tolist(), cnt.tolist()))}", flush=True)
    print(f"saved submission.csv {sub.shape}\n{sub.head(3).to_string()}", flush=True)
    print(f"\n==== total wall: {(time.time()-t0)/60:.1f}min ====", flush=True)


if __name__ == "__main__":
    main()
