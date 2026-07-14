"""
Cycle 04 / 04_ENS v2 — Augmented m2 submit (DA1 の LB 検証)

v1→v2 変更: 学習 max_len=512 / 推論 max_len=1024 に分離。
  v1 は学習も max_len=1024 で wall=711分→720分上限に迫り submit 不可。
  03_04b(現ベスト)も学習=512/推論=1024 なので同一パターン。
  推定 wall: retrieval~40min + training~300min + inference~3min ≈ 350min。

目的: DA1 で確認した cdeotte 拡張学習(official160+cdeotte5000)を本番パイプラインで
  test 200問に適用し submission.csv を生成。LB で DA1 の +0.098(adj) が転移するか検証。

パイプライン: TF-IDF top-50 → bge-reranker(q=prompt) → top-5 → m2 reader(augmented)。

学習構成: official train 160問 + cdeotte 5000問 (adjudicator 2000問は除外)。
  2ep, lr=1e-5, batch1*grad_accum16=eff16, fp16, cosine, seed42。
  DA1(3ep/512)で epoch2 で既に収束(eval_loss 0.156)のため 2ep で十分。

Author: Claude Code (with kuru-bushi)
"""
from __future__ import annotations

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import gc, glob, subprocess, time
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import Dataset
from transformers import (AutoModelForMultipleChoice, AutoModelForSequenceClassification,
                          AutoTokenizer, Trainer, TrainerCallback, TrainingArguments)

RERANK_POOL = 50
RERANK_QUERY_MODE = "prompt"
CHUNK_MODE = "token256"
TRAIN_MAX_LEN = 512
INFER_MAX_LEN = 1024
OPTIONS = ["A", "B", "C", "D", "E"]
SEED = 42; EPOCHS = 2; LR = 1e-5; TOP_K = 5; RECALL_POOL = 50
WORDS_PER_CHUNK_256 = 200
CONTEXT_MAX_CHARS = int(INFER_MAX_LEN * 3.6)
BATCH_TRAIN, GRAD_ACCUM, BATCH_EVAL = 1, 16, 2
RERANK_BATCH = 128; RERANK_MAXLEN = 512
CDEOTTE_ADJUDICATOR_N = 2000
CDEOTTE_TRAIN_N = 5000
SMOKE = bool(int(os.environ.get("SMOKE", "0")))
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."


def _norm_prompt(s):
    return " ".join(str(s).lower().split())


def _find_cdeotte(root="/kaggle/input"):
    hits = glob.glob(f"{root}/**/all_12_with_context2.csv", recursive=True)
    if hits:
        return hits[0]
    cands = [c for c in glob.glob(f"{root}/**/*with_context*.csv", recursive=True)
             if os.path.isfile(c)]
    if cands:
        return max(cands, key=os.path.getsize)
    raise FileNotFoundError("cdeotte all_12_with_context2.csv")


def load_cdeotte_train(official_df):
    """cdeotte-60k から adjudicator(seed42-2000)を除外し、残りから5000問を training に。"""
    path = _find_cdeotte()
    df = pd.read_csv(path, usecols=lambda c: c in {"prompt", "A", "B", "C", "D", "E", "answer"})
    print(f"  cdeotte raw {df.shape} from {path}", flush=True)
    df = df[df["answer"].isin(OPTIONS)].copy()
    off_set = set(_norm_prompt(p) for p in official_df["prompt"])
    df = df[~df["prompt"].map(_norm_prompt).isin(off_set)].copy()
    df = df.dropna(subset=["prompt", "A", "B", "C", "D", "E", "answer"])
    print(f"  cdeotte after dedup-vs-official + clean: {len(df):,}", flush=True)

    rng = np.random.RandomState(SEED)
    adj_idx = set(df.sample(n=min(CDEOTTE_ADJUDICATOR_N, len(df)), random_state=SEED).index)
    remaining = df[~df.index.isin(adj_idx)]
    if len(remaining) > CDEOTTE_TRAIN_N:
        train_extra = remaining.sample(n=CDEOTTE_TRAIN_N, random_state=SEED + 1)
    else:
        train_extra = remaining
    print(f"  cdeotte train_extra={len(train_extra)} (adjudicator {len(adj_idx)} excluded)", flush=True)
    return train_extra.reset_index(drop=True)


def _debug_inputs():
    print(f"=== 04_ENS v2 AUGMENTED SUBMIT POOL={RERANK_POOL} CHUNK={CHUNK_MODE} TRAIN_LEN={TRAIN_MAX_LEN} INFER_LEN={INFER_MAX_LEN} ===", flush=True)
    try:
        out = subprocess.run(["find", "/kaggle/input", "-maxdepth", "3", "-printf", "%p\n"],
                             capture_output=True, text=True, timeout=15)
        print(out.stdout[:3500], flush=True)
    except Exception as e:
        print(f"(find failed: {e})", flush=True)


def _find_one(*names, root="/kaggle/input"):
    for nm in names:
        hits = glob.glob(f"{root}/**/{nm}", recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(str(names))


def _find_reader_dir(root="/kaggle/input"):
    for cfg in sorted(glob.glob(f"{root}/**/config.json", recursive=True)):
        d = os.path.dirname(cfg); low = d.lower()
        has_w = os.path.exists(f"{d}/pytorch_model.bin") or glob.glob(f"{d}/*.safetensors")
        if has_w and any(k in low for k in ("deberta", "openassistant", "reward")):
            print(f"=== reader dir: {d} ===", flush=True)
            return d
    raise FileNotFoundError("reader (m2) dir")


def _find_reranker_dir(root="/kaggle/input"):
    cands = []
    for cfg in glob.glob(f"{root}/**/config.json", recursive=True):
        d = os.path.dirname(cfg); low = d.lower()
        if "reranker" in low and "/.git" not in low:
            if os.path.exists(f"{d}/pytorch_model.bin") or glob.glob(f"{d}/*.safetensors") or os.path.exists(f"{d}/model.safetensors"):
                cands.append(d)
    if not cands:
        raise FileNotFoundError("reranker dir")
    d = sorted(cands, key=len)[0]; print(f"=== reranker dir: {d} ===", flush=True); return d


def _find_corpus_dir(root="/kaggle/input"):
    for h in glob.glob(f"{root}/**/dataset_info.json", recursive=True):
        d = os.path.dirname(h)
        if glob.glob(f"{d}/*.arrow"):
            return d
    for a in glob.glob(f"{root}/**/*.arrow", recursive=True):
        return os.path.dirname(a)
    raise FileNotFoundError("corpus arrow dir")


def load_corpus(corpus_dir):
    from datasets import load_from_disk
    t = time.time()
    df = load_from_disk(corpus_dir).to_pandas()
    for c in ("title", "section", "text"):
        if c not in df.columns:
            df[c] = ""
    df["search_text"] = df["title"].fillna("") + ". " + df["section"].fillna("") + ". " + df["text"].fillna("")
    print(f"  corpus {len(df):,} in {time.time()-t:.1f}s", flush=True)
    return df


def rechunk_corpus(df, mode):
    if mode == "paragraph":
        return df
    t = time.time()
    T, S, X = df["title"].fillna("").tolist(), df["section"].fillna("").tolist(), df["text"].fillna("").tolist()
    ot, os_ = [], []
    for ttl, sec, txt in zip(T, S, X):
        if not txt:
            continue
        pre = f"{ttl}. {sec}. "
        words = txt.split()
        pieces = [" ".join(words[i:i+WORDS_PER_CHUNK_256]) for i in range(0, len(words), WORDS_PER_CHUNK_256)] or [txt]
        for p in pieces:
            ot.append(p); os_.append(pre + p)
    print(f"  chunk={mode}: -> {len(ot):,} in {time.time()-t:.1f}s", flush=True)
    return pd.DataFrame({"text": ot, "search_text": os_})


def make_query(row):
    return f"{row['prompt']} " + " ".join(str(row[o]) for o in OPTIONS)


def tfidf_pool(queries, corpus_df, pool):
    t = time.time()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=2_000_000)
    cmat = vec.fit_transform(corpus_df["search_text"].tolist())
    print(f"  TF-IDF fit {cmat.shape} in {time.time()-t:.1f}s", flush=True)
    texts = corpus_df["text"].tolist(); pools = []
    for s in range(0, len(queries), 250):
        qm = vec.transform(queries[s:s+250]); sims = csr_matrix(qm @ cmat.T)
        for i in range(qm.shape[0]):
            row = sims.getrow(i)
            if row.nnz == 0:
                pools.append([]); continue
            order = row.indices[np.argsort(-row.data)[:pool]]
            pools.append([texts[j] for j in order])
        del qm, sims; gc.collect()
    print(f"  TF-IDF pooled top-{pool} for {len(pools)} q in {time.time()-t:.1f}s", flush=True)
    return pools


def rerank_pools(queries, pools, model_dir):
    t = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_dir)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_dir).eval().to(dev)
    if dev == "cuda":
        mdl = mdl.half()
    qs, ps, owner = [], [], []
    for qi, (q, cand) in enumerate(zip(queries, pools)):
        for c in cand:
            qs.append(q); ps.append(c); owner.append(qi)
    scores = np.zeros(len(qs), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(qs), RERANK_BATCH):
            enc = tok(qs[s:s+RERANK_BATCH], ps[s:s+RERANK_BATCH], padding=True, truncation=True,
                      max_length=RERANK_MAXLEN, return_tensors="pt").to(dev)
            logit = mdl(**enc).logits.view(-1).float().cpu().numpy()
            scores[s:s+len(logit)] = logit
    out = [[] for _ in pools]; buf = {}
    for idx, qi in enumerate(owner):
        buf.setdefault(qi, []).append((scores[idx], ps[idx]))
    for qi in range(len(pools)):
        ranked = sorted(buf.get(qi, []), key=lambda x: -x[0]); out[qi] = [c for _, c in ranked]
    del mdl, tok; gc.collect(); torch.cuda.empty_cache()
    print(f"  reranked {len(qs)} pairs in {time.time()-t:.1f}s", flush=True)
    return out


def pools_to_context(pools, top_k, max_chars):
    return [" ".join(p[:top_k])[:max_chars] if p else "" for p in pools]


class MCQDataset(Dataset):
    def __init__(self, df, tok, max_len, has_label=True):
        self.df = df.reset_index(drop=True); self.tok = tok; self.max_len = max_len; self.has_label = has_label
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]; ctx = str(row.get("context", "") or ""); prompt = str(row["prompt"])
        ta = f"{ctx} {prompt}" if ctx else prompt
        enc = self.tok([ta]*5, [str(row[o]) for o in OPTIONS], truncation="only_first",
                       max_length=self.max_len, padding="max_length", return_tensors="pt")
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
    return float(np.mean([1.0/(list(top3[i]).index(t)+1) if t in top3[i] else 0.0 for i, t in enumerate(y)]))


def compute_metrics_fn(ep):
    logits, labels = ep
    return {"map@3": map_at_3(labels.tolist(), torch.softmax(torch.tensor(logits), -1).numpy())}


class EpochTimer(TrainerCallback):
    def on_epoch_end(self, a, s, c, **k): print(f"[epoch {s.epoch:.2f}] {time.strftime('%H:%M:%S')}", flush=True)


def set_seed(seed):
    import random; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def make_args(out, epochs, lr, max_len_for_batch, has_eval=True):
    batch_eval = max(1, 2 if max_len_for_batch <= 512 else 1)
    common = dict(output_dir=out, num_train_epochs=epochs, per_device_train_batch_size=BATCH_TRAIN,
                  per_device_eval_batch_size=batch_eval, gradient_accumulation_steps=GRAD_ACCUM,
                  warmup_ratio=0.01, learning_rate=lr, weight_decay=0.01, fp16=torch.cuda.is_available(),
                  save_strategy="no", logging_steps=5, lr_scheduler_type="cosine", report_to="none",
                  seed=SEED, gradient_checkpointing=True)
    if has_eval:
        try:
            return TrainingArguments(eval_strategy="epoch", **common)
        except TypeError:
            return TrainingArguments(evaluation_strategy="epoch", **common)
    else:
        try:
            return TrainingArguments(eval_strategy="no", **common)
        except TypeError:
            return TrainingArguments(evaluation_strategy="no", **common)


def main():
    set_seed(SEED); t0 = time.time(); _debug_inputs()
    reader_dir = _find_reader_dir(); corpus_dir = _find_corpus_dir(); rerank_dir = _find_reranker_dir()

    official = pd.read_csv(_find_one("train.csv"))
    test_df = pd.read_csv(_find_one("test.csv"))
    sample_sub = pd.read_csv(_find_one("sample_submission.csv"))
    print(f"official {official.shape} test {test_df.shape}", flush=True)

    cdeotte_train = load_cdeotte_train(official)
    if SMOKE:
        official = official.head(8).copy()
        cdeotte_train = cdeotte_train.head(20).copy()
        test_df = test_df.head(5).copy()
        sample_sub = sample_sub.head(5).copy()

    corpus_df = load_corpus(corpus_dir)
    if SMOKE: corpus_df = corpus_df.head(20000).copy()
    corpus_df = rechunk_corpus(corpus_df, CHUNK_MODE)

    # All queries in one pass: official(200) + cdeotte(5000) + test(200)
    all_data = pd.concat([official, cdeotte_train, test_df], ignore_index=True)
    queries = [make_query(r) for _, r in all_data.iterrows()]
    prompts = [str(r["prompt"]) for _, r in all_data.iterrows()]
    pools = tfidf_pool(queries, corpus_df, max(RERANK_POOL, RECALL_POOL))
    del corpus_df; gc.collect()
    rq = prompts if RERANK_QUERY_MODE == "prompt" else queries
    pools = rerank_pools(rq, pools, rerank_dir)

    n_off = len(official); n_cde = len(cdeotte_train); n_test = len(test_df)

    # Training context at TRAIN_MAX_LEN (shorter → faster training)
    train_ctx_chars = int(TRAIN_MAX_LEN * 3.6)
    train_contexts = pools_to_context(pools, TOP_K, train_ctx_chars)
    official_train = official.assign(context=train_contexts[:n_off])
    cdeotte_train = cdeotte_train.assign(context=train_contexts[n_off:n_off+n_cde])

    # Inference context at INFER_MAX_LEN (longer → better prediction)
    infer_ctx_chars = int(INFER_MAX_LEN * 3.6)
    test_contexts = pools_to_context(pools[n_off+n_cde:], TOP_K, infer_ctx_chars)
    test_df = test_df.assign(context=test_contexts)
    # Official val also at INFER_MAX_LEN for fair comparison
    off_val_contexts = pools_to_context(pools[:n_off], TOP_K, infer_ctx_chars)

    del pools; gc.collect()

    # train split: official 160 + cdeotte 5000 (全部 training に使う)
    rng = np.random.RandomState(SEED); perm = rng.permutation(len(official_train))
    n_val = max(1, len(official_train) // 5)
    off_val_idx = perm[:n_val]; off_train_idx = perm[n_val:]

    off_val_train = official_train.iloc[off_val_idx]
    off_train = official_train.iloc[off_train_idx]
    aug_train = pd.concat([off_train, cdeotte_train], ignore_index=True)
    print(f"\nTRAINING: official={len(off_train)} + cdeotte={len(cdeotte_train)} = {len(aug_train)}", flush=True)
    print(f"EVAL: official_val={len(off_val_idx)} TEST: {len(test_df)}", flush=True)
    print(f"TRAIN_MAX_LEN={TRAIN_MAX_LEN}, INFER_MAX_LEN={INFER_MAX_LEN}", flush=True)

    # Train augmented model at TRAIN_MAX_LEN=512
    print("\n" + "="*60, flush=True)
    print(f"TRAINING AUGMENTED m2 (train={len(aug_train)}, max_len={TRAIN_MAX_LEN})", flush=True)
    print("="*60, flush=True)
    tok = AutoTokenizer.from_pretrained(reader_dir)
    model = AutoModelForMultipleChoice.from_pretrained(reader_dir).float()
    trainer = Trainer(model=model, args=make_args(f"{OUT_DIR}/tmp_augmented", EPOCHS, LR, TRAIN_MAX_LEN, has_eval=True),
                      train_dataset=MCQDataset(aug_train, tok, TRAIN_MAX_LEN, True),
                      eval_dataset=MCQDataset(off_val_train, tok, TRAIN_MAX_LEN, True),
                      data_collator=collate_fn, compute_metrics=compute_metrics_fn, callbacks=[EpochTimer()])
    trainer.train()
    t_train = time.time()
    print(f"  training done in {int((t_train-t0)/60)}min", flush=True)

    # Predict on official val at INFER_MAX_LEN=1024
    off_val_infer = official.iloc[off_val_idx].assign(context=[off_val_contexts[i] for i in off_val_idx])
    off_val_labels = [OPTIONS.index(a) for a in off_val_infer["answer"].tolist()]
    val_preds = torch.softmax(torch.tensor(trainer.predict(MCQDataset(off_val_infer, tok, INFER_MAX_LEN, True)).predictions), -1).numpy()
    val_map3 = map_at_3(off_val_labels, val_preds)
    print(f"\n>>> OFFICIAL VAL MAP@3 = {val_map3:.4f} (n={len(off_val_infer)}, infer_len={INFER_MAX_LEN})", flush=True)

    # Predict on test at INFER_MAX_LEN=1024
    print(f"\nPredicting on test ({len(test_df)} questions, max_len={INFER_MAX_LEN})...", flush=True)
    test_ds = MCQDataset(test_df, tok, INFER_MAX_LEN, False)
    test_preds = torch.softmax(torch.tensor(trainer.predict(test_ds).predictions), -1).numpy()
    del trainer, model, tok; gc.collect(); torch.cuda.empty_cache()

    # Generate submission
    top3 = np.argsort(-test_preds, axis=1)[:, :3]
    preds_str = [" ".join(OPTIONS[j] for j in top3[i]) for i in range(len(top3))]
    sub = sample_sub.copy()
    sub["prediction"] = preds_str
    sub_path = f"{OUT_DIR}/submission.csv"
    sub.to_csv(sub_path, index=False)
    print(f"\n>>> submission.csv saved: {sub_path} ({len(sub)} rows)", flush=True)
    print(sub.head(10).to_string(), flush=True)

    print(f"\n{'='*60}", flush=True)
    print(f"DONE. wall={int((time.time()-t0)/60)}min. official_val MAP@3={val_map3:.4f}", flush=True)
    print(f"  config: augmented(off{len(off_train)}+cde{len(cdeotte_train)}) train_len={TRAIN_MAX_LEN} infer_len={INFER_MAX_LEN} reranker=q_prompt top_k={TOP_K}", flush=True)
    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()
