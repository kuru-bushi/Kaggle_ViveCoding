"""
Cycle 04 / 04_DA2 — データ量 ablation（1k/2k/5k cdeotte 問数を比較）

目的: DA1 で cdeotte 5000問が adj +0.098 / LB +0.016(Pub) を達成。しかし Private は
  +0.001 と小さく、5000問が最適か不明。学習データ量を 1000/2000/5000 で振り、
  最適データ量を特定する。

設計:
  - retrieval(TF-IDF + reranker)は全条件で共有（1回だけ実行）
  - baseline(official 160)→ 1000問 → 2000問 → 5000問 の4条件を順次学習
  - 評価: official val(飽和), adjudicator(seed42-2000, 相対ランキング用)
  - 全条件 max_len=512（DA1/ENS v2 と同一学習条件）
  - submit なし（診断のみ）

リーク防止: adjudicator(seed42-2000)は全条件の training から完全除外。
分布バイアス注意: cdeotte で学習→cdeotte adjudicator で評価のため home-advantage あり。
  結果は相対比較のみに使い、最終判断は LB。

時間見積: retrieval ~40min + baseline ~10min + 1k ~30min + 2k ~60min + 5k ~170min = ~310min

EXECUTION: Kaggle T4 ~5-6h。submit なし。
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
MAX_LEN = 512
OPTIONS = ["A", "B", "C", "D", "E"]
SEED = 42; EPOCHS = 3; LR = 1e-5; TOP_K = 5; RECALL_POOL = 50
WORDS_PER_CHUNK_256 = 200
CONTEXT_MAX_CHARS = int(MAX_LEN * 3.6)
BATCH_TRAIN, GRAD_ACCUM, BATCH_EVAL = 2, 8, 4
RERANK_BATCH = 128; RERANK_MAXLEN = 512
CDEOTTE_ADJUDICATOR_N = 2000
CDEOTTE_MAX_TRAIN = 5000
DATA_SIZES = [1000, 2000, 5000]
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


def load_cdeotte_splits(official_df):
    """cdeotte-60k を adjudicator(seed42-2000) と training pool(残り ~5000) に分割。"""
    path = _find_cdeotte()
    df = pd.read_csv(path, usecols=lambda c: c in {"prompt", "A", "B", "C", "D", "E", "answer"})
    print(f"  cdeotte raw {df.shape} from {path}", flush=True)
    df = df[df["answer"].isin(OPTIONS)].copy()
    off_set = set(_norm_prompt(p) for p in official_df["prompt"])
    df = df[~df["prompt"].map(_norm_prompt).isin(off_set)].copy()
    df = df.dropna(subset=["prompt", "A", "B", "C", "D", "E", "answer"])
    print(f"  cdeotte after dedup-vs-official + clean: {len(df):,}", flush=True)

    adj = df.sample(n=min(CDEOTTE_ADJUDICATOR_N, len(df)), random_state=SEED)
    adj_idx = set(adj.index)
    remaining = df[~df.index.isin(adj_idx)]
    if len(remaining) > CDEOTTE_MAX_TRAIN:
        train_pool = remaining.sample(n=CDEOTTE_MAX_TRAIN, random_state=SEED + 1)
    else:
        train_pool = remaining
    print(f"  split: adjudicator={len(adj)} train_pool={len(train_pool)} (overlap=0)", flush=True)
    return adj.reset_index(drop=True), train_pool.reset_index(drop=True)


def _debug_inputs():
    print(f"=== 04_DA2 DATA AUGMENT ABLATION SIZES={DATA_SIZES} MAX_LEN={MAX_LEN} (NO SUBMIT) ===", flush=True)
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


def pools_to_context(pools, top_k):
    return [" ".join(p[:top_k])[:CONTEXT_MAX_CHARS] if p else "" for p in pools]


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


def _norm(s): return " ".join(str(s).lower().split())


def _supports(chunk, gold, thresh=0.6):
    g = _norm(gold)
    if not g:
        return False
    toks = [w for w in g.split() if len(w) >= 4] or g.split()
    c = _norm(chunk)
    return (sum(1 for w in toks if w in c) / len(toks)) >= thresh


def diagnose(vp, va_df, va_labels, val_pools, tag):
    order = np.argsort(-vp, axis=1)
    ranks = [list(order[i]).index(va_labels[i]) for i in range(len(va_labels))]
    psort = np.sort(vp, axis=1)
    top1p = psort[:, -1]; top2p = psort[:, -2]; margin = top1p - top2p
    n = len(va_labels); m3 = map_at_3(va_labels, vp)
    print(f"\n=== [{tag}] reader MAP@3={m3:.4f} n={n} ===", flush=True)
    golds = [str(r[r["answer"]]) for _, r in va_df.iterrows()]
    rows = []
    for j, (idx, r) in enumerate(va_df.iterrows()):
        g = golds[j]; pool = val_pools[j]; correct = (ranks[j] == 0)
        in_top5 = any(_supports(pt, g) for pt in pool[:TOP_K])
        in_pool = any(_supports(pt, g) for pt in pool[:RECALL_POOL])
        cls = ("correct" if correct else "reader-miss" if in_top5 else "rank-miss" if in_pool else "retrieval-miss")
        rows.append(dict(tag=tag, id=r.get("id", idx), correct=int(correct), gold_reader_rank=ranks[j]+1,
                         gold_in_top5=int(in_top5), gold_in_top50=int(in_pool),
                         top1_prob=round(float(top1p[j]), 4), margin=round(float(margin[j]), 4), cls=cls,
                         **{f"p_{l}": round(float(vp[j][k]), 4) for k, l in enumerate(OPTIONS)}))
    df = pd.DataFrame(rows); df.to_csv(f"{OUT_DIR}/diag_{tag}.csv", index=False)
    full = {c: int((df.cls == c).sum()) for c in ["correct", "reader-miss", "rank-miss", "retrieval-miss"]}
    print(f"  [{tag}] failure modes: {full}", flush=True)
    return df


class EpochTimer(TrainerCallback):
    def on_epoch_end(self, a, s, c, **k): print(f"[epoch {s.epoch:.2f}] {time.strftime('%H:%M:%S')}", flush=True)


def set_seed(seed):
    import random; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def make_args(out, epochs, lr):
    common = dict(output_dir=out, num_train_epochs=epochs, per_device_train_batch_size=BATCH_TRAIN,
                  per_device_eval_batch_size=BATCH_EVAL, gradient_accumulation_steps=GRAD_ACCUM,
                  warmup_ratio=0.01, learning_rate=lr, weight_decay=0.01, fp16=torch.cuda.is_available(),
                  save_strategy="no", logging_steps=5, lr_scheduler_type="cosine", report_to="none",
                  seed=SEED, gradient_checkpointing=True)
    try:
        return TrainingArguments(eval_strategy="epoch", **common)
    except TypeError:
        return TrainingArguments(evaluation_strategy="epoch", **common)


def train_and_predict(reader_dir, tr_df, eval_dfs, tag, epochs=EPOCHS, lr=LR):
    print(f"\n===== [{tag}] reader {reader_dir} train={len(tr_df)} ep={epochs} lr={lr} =====", flush=True)
    tok = AutoTokenizer.from_pretrained(reader_dir)
    model = AutoModelForMultipleChoice.from_pretrained(reader_dir).float()
    eval_key = list(eval_dfs.keys())[0]
    trainer = Trainer(model=model, args=make_args(f"/kaggle/working/tmp_{tag}", epochs, lr),
                      train_dataset=MCQDataset(tr_df, tok, MAX_LEN, True),
                      eval_dataset=MCQDataset(eval_dfs[eval_key], tok, MAX_LEN, True),
                      data_collator=collate_fn, compute_metrics=compute_metrics_fn, callbacks=[EpochTimer()])
    trainer.train()
    out = {}
    for name, df in eval_dfs.items():
        ds = MCQDataset(df, tok, MAX_LEN, "answer" in df.columns)
        out[name] = torch.softmax(torch.tensor(trainer.predict(ds).predictions), -1).numpy()
        print(f"  predicted [{name}] n={len(df)}", flush=True)
    del trainer, model, tok; gc.collect(); torch.cuda.empty_cache()
    return out


def main():
    set_seed(SEED); t0 = time.time(); _debug_inputs()
    reader_dir = _find_reader_dir(); corpus_dir = _find_corpus_dir(); rerank_dir = _find_reranker_dir()
    official = pd.read_csv(_find_one("train.csv"))

    cdeotte_adj, cdeotte_train_pool = load_cdeotte_splits(official)
    print(f"official {official.shape} cdeotte_adj {cdeotte_adj.shape} cdeotte_train_pool {cdeotte_train_pool.shape}", flush=True)
    if SMOKE:
        official = official.head(8).copy()
        cdeotte_adj = cdeotte_adj.head(40).copy()
        cdeotte_train_pool = cdeotte_train_pool.head(80).copy()

    corpus_df = load_corpus(corpus_dir)
    if SMOKE: corpus_df = corpus_df.head(20000).copy()
    corpus_df = rechunk_corpus(corpus_df, CHUNK_MODE)

    all_eval = pd.concat([official, cdeotte_adj, cdeotte_train_pool], ignore_index=True)
    queries = [make_query(r) for _, r in all_eval.iterrows()]
    prompts = [str(r["prompt"]) for _, r in all_eval.iterrows()]
    pools = tfidf_pool(queries, corpus_df, max(RERANK_POOL, RECALL_POOL))
    del corpus_df; gc.collect()
    rq = prompts if RERANK_QUERY_MODE == "prompt" else queries
    pools = rerank_pools(rq, pools, rerank_dir)
    contexts = pools_to_context(pools, TOP_K)

    n_off = len(official); n_adj = len(cdeotte_adj); n_ctr = len(cdeotte_train_pool)
    official = official.assign(context=contexts[:n_off])
    cdeotte_adj = cdeotte_adj.assign(context=contexts[n_off:n_off+n_adj])
    cdeotte_train_pool = cdeotte_train_pool.assign(context=contexts[n_off+n_adj:])
    off_pools = pools[:n_off]; adj_pools = pools[n_off:n_off+n_adj]

    rng = np.random.RandomState(SEED); perm = rng.permutation(len(official)); n_val = max(1, len(official)//5)
    off_val = official.iloc[perm[:n_val]]; off_train = official.iloc[perm[n_val:]]
    off_val_labels = [OPTIONS.index(a) for a in off_val["answer"].tolist()]
    adj_labels = [OPTIONS.index(a) for a in cdeotte_adj["answer"].tolist()]

    results = []

    print("\n" + "="*60, flush=True)
    print("CONDITION 0: BASELINE (official 160 only)", flush=True)
    print("="*60, flush=True)
    probs = train_and_predict(reader_dir, off_train,
                              {"official": off_val, "adjudicator": cdeotte_adj},
                              "baseline_off160")
    m3_off = map_at_3(off_val_labels, probs["official"])
    m3_adj = map_at_3(adj_labels, probs["adjudicator"])
    diagnose(probs["adjudicator"], cdeotte_adj, adj_labels, adj_pools, "baseline_adj")
    results.append({"condition": "baseline(160)", "n_train": len(off_train),
                     "off_map3": m3_off, "adj_map3": m3_adj})
    print(f"  BASELINE: official={m3_off:.4f} adj={m3_adj:.4f}", flush=True)

    for size in DATA_SIZES:
        actual_size = min(size, len(cdeotte_train_pool))
        subset = cdeotte_train_pool.head(actual_size).copy()
        tag = f"aug_{actual_size}"

        print("\n" + "="*60, flush=True)
        print(f"CONDITION: AUGMENTED n={actual_size} (official {len(off_train)} + cdeotte {actual_size})", flush=True)
        print("="*60, flush=True)
        aug_train = pd.concat([off_train, subset], ignore_index=True)
        probs = train_and_predict(reader_dir, aug_train,
                                  {"official": off_val, "adjudicator": cdeotte_adj},
                                  tag)
        m3_off = map_at_3(off_val_labels, probs["official"])
        m3_adj = map_at_3(adj_labels, probs["adjudicator"])
        diagnose(probs["adjudicator"], cdeotte_adj, adj_labels, adj_pools, f"{tag}_adj")
        results.append({"condition": f"aug({actual_size})", "n_train": len(aug_train),
                         "off_map3": m3_off, "adj_map3": m3_adj})
        print(f"  AUG({actual_size}): official={m3_off:.4f} adj={m3_adj:.4f}", flush=True)

    print("\n" + "="*60, flush=True)
    print("ABLATION SUMMARY", flush=True)
    print("="*60, flush=True)
    print(f"{'condition':<20} {'n_train':>8} {'off MAP@3':>10} {'adj MAP@3':>10} {'adj delta':>10}", flush=True)
    base_adj = results[0]["adj_map3"]
    for r in results:
        delta = r["adj_map3"] - base_adj
        print(f"  {r['condition']:<18} {r['n_train']:>8} {r['off_map3']:>10.4f} {r['adj_map3']:>10.4f} {delta:>+10.4f}", flush=True)

    print(f"\nNOTE: adj delta includes distribution home-advantage bias.", flush=True)
    print(f"      Use relative ranking only. Best condition needs LB confirmation.", flush=True)
    print(f"\nNO SUBMIT (ablation only). total wall {(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
