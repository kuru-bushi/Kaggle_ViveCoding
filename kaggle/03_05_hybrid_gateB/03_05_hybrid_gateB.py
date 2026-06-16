"""
Cycle 03 / 03_05 — hybrid (C3) : GATE-B (= washout test + submission artifact, 1 push)

設計（advisor 2026-06-15）: ゲートA は第1段 recall@5 で w=0.5 が PASS。だが現ベスト 03_04b は
  top-50 pool を bge-reranker で top-5 に絞るので、**融合の r@5 改善が reranker 後に washout
  （相殺）するか**は経験的に確かめないと分からない（recall@50 が同じでも pool の中身は
  query ごとに違うので washout は保証されない）。

→ 1 run で次を全部やる:
  ① sparse top-50 と hybrid(w=0.5) top-50 の **両 arm を bge-reranker(query=prompt) で rerank**
  ② **rerank 後 recall@5** を公式200 + g-ronimo で arm 別に算出 = ゲート判定
       hybrid post-rerank r@5 > sparse → 融合は reranker 後も生きる（submit する価値あり）
       hybrid post-rerank r@5 ≈ sparse → washout（03_05 は submit 0 本→03_07 へ）
  ③ hybrid arm の rerank 後 top-5 を context に reader(m2)@max_len1024 を学習し submission.csv 生成
  ④ gte-small の corpus 埋め込みを /kaggle/working に保存（再エンコード回避・最終 run で再利用）

  → 提出判断は「ログの post-rerank r@5 で hybrid>sparse」かどうかで行う。push は無料・submit は判定後。

FIXED (03_04b を継承): reranker=bge-reranker-v2-m3(query=prompt), pool=50, top-k=5, reader=m2,
  chunk=token256, max_len=1024, embedder(dense)=gte-small, RRF k=60, w_dense=0.5（ゲートA勝者）。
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

# ============================ CONFIG ============================
W_DENSE = 0.5            # ゲートA勝者（融合重み）
RRF_K = 60
POOL_FUSE = 100         # 融合の頭出し候補数（各 retriever）
RERANK_POOL = 50        # rerank に渡す pool（03_04b と同じ）
RERANK_QUERY_MODE = "prompt"
CHUNK_MODE = "token256"
MAX_LEN = 1024          # 最終候補（03_04b と同じ）
OPTIONS = ["A", "B", "C", "D", "E"]
SEED = 42; EPOCHS = 3; LR = 1e-5; TOP_K = 5; RECALL_POOL = 50
WORDS_PER_CHUNK_256 = 200
CONTEXT_MAX_CHARS = int(MAX_LEN * 3.6)
BATCH_TRAIN, GRAD_ACCUM, BATCH_EVAL = 2, 8, 4
RERANK_BATCH = 128; RERANK_MAXLEN = 512; EMB_BATCH = 256
DENSE_KEY = "gte-small"; DENSE_QPREFIX = ""; DENSE_PPREFIX = ""
SAVE_EMB = True
SMOKE = bool(int(os.environ.get("SMOKE", "0")))


def _debug_inputs():
    print(f"=== GATE-B hybrid w={W_DENSE} RRF_K={RRF_K} POOL_FUSE={POOL_FUSE} MAX_LEN={MAX_LEN} ===", flush=True)
    try:
        out = subprocess.run(["find", "/kaggle/input", "-maxdepth", "3", "-printf", "%p\n"],
                             capture_output=True, text=True, timeout=15)
        print(out.stdout[:4000], flush=True)
    except Exception as e:
        print(f"  (find failed: {e})", flush=True)


def _find_one(*names, root="/kaggle/input"):
    for nm in names:
        hits = glob.glob(f"{root}/**/{nm}", recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(str(names))


def _find_gronimo(root="/kaggle/input"):
    hits = glob.glob(f"{root}/**/gronimo_val.csv", recursive=True)
    if hits:
        return hits[0]
    raise FileNotFoundError("gronimo_val.csv")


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
            has_w = os.path.exists(f"{d}/pytorch_model.bin") or glob.glob(f"{d}/*.safetensors") \
                    or os.path.exists(f"{d}/model.safetensors")
            if has_w:
                cands.append(d)
    if not cands:
        raise FileNotFoundError("reranker dir")
    d = sorted(cands, key=len)[0]
    print(f"=== reranker dir: {d} ===", flush=True)
    return d


def _find_embedder_dir(key, root="/kaggle/input"):
    cands = []
    for cfg in glob.glob(f"{root}/**/config.json", recursive=True):
        d = os.path.dirname(cfg); low = d.lower()
        if key.replace("-", "") in low.replace("-", "") and "deberta" not in low:
            cands.append(d)
    for d in sorted(cands, key=len):
        if os.path.exists(f"{d}/pytorch_model.bin") or glob.glob(f"{d}/*.safetensors") \
           or os.path.exists(f"{d}/model.safetensors"):
            print(f"=== embedder dir ({key}): {d} ===", flush=True)
            return d
    if cands:
        return cands[0]
    raise FileNotFoundError(f"embedder dir '{key}'")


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


# ---------- retrieval -> index rank lists ----------
def tfidf_ranklists(queries, corpus_df, pool):
    t = time.time()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=2_000_000)
    cmat = vec.fit_transform(corpus_df["search_text"].tolist())
    print(f"  TF-IDF fit {cmat.shape} in {time.time()-t:.1f}s", flush=True)
    out = []
    for s in range(0, len(queries), 250):
        qm = vec.transform(queries[s:s+250]); sims = csr_matrix(qm @ cmat.T)
        for i in range(qm.shape[0]):
            row = sims.getrow(i)
            if row.nnz == 0:
                out.append(np.array([], dtype=np.int64)); continue
            out.append(row.indices[np.argsort(-row.data)[:pool]].astype(np.int64))
        del qm, sims; gc.collect()
    print(f"  TF-IDF ranklists {len(out)} q in {time.time()-t:.1f}s", flush=True)
    return out


def _encode(model, texts, prefix, bs):
    if prefix:
        texts = [prefix + t for t in texts]
    return model.encode(texts, batch_size=bs, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False).astype(np.float16)


def dense_ranklists(queries, corpus_df, pool, model_dir):
    from sentence_transformers import SentenceTransformer
    t = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_dir, device=dev)
    passages = corpus_df["search_text"].tolist()
    print(f"  encoding {len(passages):,} passages ({DENSE_KEY}) ...", flush=True)
    corpus_emb = _encode(model, passages, DENSE_PPREFIX, EMB_BATCH)
    q_emb = _encode(model, queries, DENSE_QPREFIX, EMB_BATCH)
    print(f"  encoded corpus{corpus_emb.shape} q{q_emb.shape} in {time.time()-t:.1f}s", flush=True)
    if SAVE_EMB and not SMOKE:
        try:
            np.save("/kaggle/working/gte_corpus_emb.npy", corpus_emb)
            print(f"  saved gte_corpus_emb.npy {corpus_emb.shape}", flush=True)
        except Exception as e:
            print(f"  (emb save failed: {e})", flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()
    corpus_t = torch.from_numpy(corpus_emb).to(dev)
    out = []
    for s in range(0, len(queries), 256):
        qb = torch.from_numpy(q_emb[s:s+256]).to(dev)
        sims = qb @ corpus_t.T
        _, topi = torch.topk(sims, k=pool, dim=1)
        topi = topi.cpu().numpy().astype(np.int64)
        for r in range(topi.shape[0]):
            out.append(topi[r])
        del qb, sims, topi
    del corpus_t, corpus_emb; gc.collect(); torch.cuda.empty_cache()
    print(f"  dense ranklists {len(out)} q in {time.time()-t:.1f}s", flush=True)
    return out


def rrf_fuse(sp_lists, dn_lists, w_dense, k, topn):
    fused = []
    for sp, dn in zip(sp_lists, dn_lists):
        score = {}
        if w_dense < 1.0:
            for rank, idx in enumerate(sp):
                score[idx] = score.get(idx, 0.0) + (1.0 - w_dense) / (k + rank + 1)
        if w_dense > 0.0:
            for rank, idx in enumerate(dn):
                score[idx] = score.get(idx, 0.0) + w_dense / (k + rank + 1)
        fused.append(sorted(score.keys(), key=lambda x: -score[x])[:topn])
    return fused


def idx_to_texts(idx_lists, texts, pool):
    return [[texts[j] for j in fl[:pool]] for fl in idx_lists]


def rerank_pools(queries, pools, model_dir):
    t = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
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
        ranked = sorted(buf.get(qi, []), key=lambda x: -x[0])
        out[qi] = [c for _, c in ranked]
    del mdl, tok; gc.collect(); torch.cuda.empty_cache()
    print(f"  reranked {len(qs)} pairs in {time.time()-t:.1f}s", flush=True)
    return out


def pools_to_context(pools, top_k):
    return [" ".join(p[:top_k])[:CONTEXT_MAX_CHARS] if p else "" for p in pools]


# ---------- recall proxy ----------
def _norm(s): return " ".join(str(s).lower().split())


def _supports(chunk, gold, thresh=0.6):
    g = _norm(gold)
    if not g:
        return False
    toks = [w for w in g.split() if len(w) >= 4] or g.split()
    c = _norm(chunk)
    return (sum(1 for w in toks if w in c) / len(toks)) >= thresh


def recall_at_k(pools, golds, k):
    hits = [int(any(_supports(pt, g) for pt in pool[:k])) for pool, g in zip(pools, golds)]
    return float(np.mean(hits)) if hits else 0.0


# ---------- reader ----------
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


def evaluate_reader(vp, va_labels, tag):
    order = np.argsort(-vp, axis=1)
    ranks = [list(order[i]).index(va_labels[i]) for i in range(len(va_labels))]
    n = len(va_labels); m3 = map_at_3(va_labels, vp)
    per_q = np.array([1.0/(r+1) if r < 3 else 0.0 for r in ranks])
    se = float(per_q.std(ddof=1)/np.sqrt(n)) if n > 1 else float("nan")
    print(f"  [{tag}] reader MAP@3={m3:.4f}(SE={se:.4f}) n={n}", flush=True)
    return m3, se


class EpochTimer(TrainerCallback):
    def on_epoch_end(self, a, s, c, **k): print(f"[epoch {s.epoch:.2f}] {time.strftime('%H:%M:%S')}", flush=True)


def set_seed(seed):
    import random; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def make_args(out):
    common = dict(output_dir=out, num_train_epochs=EPOCHS, per_device_train_batch_size=BATCH_TRAIN,
                  per_device_eval_batch_size=BATCH_EVAL, gradient_accumulation_steps=GRAD_ACCUM,
                  warmup_ratio=0.01, learning_rate=LR, weight_decay=0.01, fp16=torch.cuda.is_available(),
                  save_strategy="no", logging_steps=5, lr_scheduler_type="cosine", report_to="none",
                  seed=SEED, gradient_checkpointing=True)
    try:
        return TrainingArguments(eval_strategy="epoch", **common)
    except TypeError:
        return TrainingArguments(evaluation_strategy="epoch", **common)


def train_and_predict(reader_dir, tr_df, eval_dfs, tag):
    print(f"\n===== [{tag}] reader {reader_dir} =====", flush=True)
    tok = AutoTokenizer.from_pretrained(reader_dir)
    model = AutoModelForMultipleChoice.from_pretrained(reader_dir).float()
    trainer = Trainer(model=model, args=make_args(f"/kaggle/working/tmp_{tag}"),
                      train_dataset=MCQDataset(tr_df, tok, MAX_LEN, True),
                      eval_dataset=MCQDataset(eval_dfs["official"], tok, MAX_LEN, True),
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
    reader_dir = _find_reader_dir(); corpus_dir = _find_corpus_dir()
    rerank_dir = _find_reranker_dir(); emb_dir = _find_embedder_dir(DENSE_KEY)
    train = pd.read_csv(_find_one("train.csv")); test = pd.read_csv(_find_one("test.csv"))
    gronimo = pd.read_csv(_find_gronimo())
    print(f"train {train.shape} test {test.shape} gronimo {gronimo.shape}", flush=True)
    if SMOKE:
        train, test, gronimo = train.head(8).copy(), test.head(5).copy(), gronimo.head(6).copy()

    corpus_df = load_corpus(corpus_dir)
    if SMOKE: corpus_df = corpus_df.head(20000).copy()
    corpus_df = rechunk_corpus(corpus_df, CHUNK_MODE)
    texts = corpus_df["text"].tolist()

    n_tr, n_te = len(train), len(test)
    queries = ([make_query(r) for _, r in train.iterrows()] + [make_query(r) for _, r in test.iterrows()]
               + [make_query(r) for _, r in gronimo.iterrows()])
    prompts = ([str(r["prompt"]) for _, r in train.iterrows()] + [str(r["prompt"]) for _, r in test.iterrows()]
               + [str(r["prompt"]) for _, r in gronimo.iterrows()])

    sp_lists = tfidf_ranklists(queries, corpus_df, POOL_FUSE)
    dn_lists = dense_ranklists(queries, corpus_df, POOL_FUSE, emb_dir)
    del corpus_df; gc.collect()

    # arm pools (texts) for rerank
    sparse_pools = idx_to_texts(sp_lists, texts, RERANK_POOL)               # = 03_04b の sparse arm
    hybrid_idx = rrf_fuse(sp_lists, dn_lists, W_DENSE, RRF_K, RERANK_POOL)  # w=0.5 融合
    hybrid_pools = idx_to_texts(hybrid_idx, texts, RERANK_POOL)
    del sp_lists, dn_lists; gc.collect()

    rq = prompts if RERANK_QUERY_MODE == "prompt" else queries
    print(f"\n--- rerank sparse arm ---", flush=True)
    sparse_rr = rerank_pools(rq, sparse_pools, rerank_dir)
    print(f"--- rerank hybrid arm ---", flush=True)
    hybrid_rr = rerank_pools(rq, hybrid_pools, rerank_dir)

    # ===== GATE: post-rerank recall@5 (official 200 + gronimo) sparse vs hybrid =====
    off_gold = [str(r[r["answer"]]) for _, r in train.iterrows()]
    gr_gold = [str(r[r["answer"]]) for _, r in gronimo.iterrows()]
    sp_off, sp_gr = sparse_rr[:n_tr], sparse_rr[n_tr+n_te:]
    hy_off, hy_gr = hybrid_rr[:n_tr], hybrid_rr[n_tr+n_te:]
    print(f"\n=== 03_05 GATE-B: POST-RERANK recall@5 (sparse arm = 03_04b baseline) ===", flush=True)
    g = {}
    for arm, off, grp in [("sparse", sp_off, sp_gr), ("hybrid", hy_off, hy_gr)]:
        r_off5 = recall_at_k(off, off_gold, 5); r_off1 = recall_at_k(off, off_gold, 1)
        r_gr5 = recall_at_k(grp, gr_gold, 5)
        g[arm] = (r_off5, r_off1, r_gr5)
        print(f"  [{arm:>6}] off200 r@5={r_off5:.4f} r@1={r_off1:.4f} | gron r@5={r_gr5:.4f}", flush=True)
    d_off5 = g["hybrid"][0] - g["sparse"][0]; d_gr5 = g["hybrid"][2] - g["sparse"][2]
    verdict = "PASS (hybrid>sparse → submit する価値あり)" if (d_off5 > 0 or d_gr5 > 0) \
              else "WASHOUT (hybrid≈sparse → 03_05 は submit せず 03_07 へ)"
    print(f"\n>>> GATE-B VERDICT: off200 Δr@5={d_off5:+.4f}  gron Δr@5={d_gr5:+.4f}  => {verdict}", flush=True)

    # ===== submission: hybrid arm reader @1024 =====
    contexts = pools_to_context(hybrid_rr, TOP_K)
    train = train.assign(context=contexts[:n_tr]); test = test.assign(context=contexts[n_tr:n_tr+n_te])
    gronimo = gronimo.assign(context=contexts[n_tr+n_te:])
    rng = np.random.RandomState(SEED); perm = rng.permutation(len(train)); n_val = max(1, len(train)//5)
    va_df = train.iloc[perm[:n_val]]; tr_df = train.iloc[perm[n_val:]]
    va_labels = [OPTIONS.index(a) for a in va_df["answer"].tolist()]
    gr_labels = [OPTIONS.index(a) for a in gronimo["answer"].tolist()]
    print(f"\nsplit: train={len(tr_df)} official_val={len(va_df)} gronimo={len(gronimo)}", flush=True)
    probs = train_and_predict(reader_dir, tr_df, {"official": va_df, "gronimo": gronimo, "test": test}, "m2")
    print(f"\n=== 03_05 hybrid(w={W_DENSE}) reader MAP@3 ===", flush=True)
    m_off, se_off = evaluate_reader(probs["official"], va_labels, "official40")
    m_gr, se_gr = evaluate_reader(probs["gronimo"], gr_labels, "gronimo")
    print(f">>> SUMMARY hybrid w={W_DENSE}: official40 MAP@3={m_off:.4f}(SE{se_off:.4f}) "
          f"gronimo MAP@3={m_gr:.4f}(SE{se_gr:.4f}) [vs 03_04b official 0.875-ish / LB 0.871]", flush=True)

    top3 = np.argsort(-probs["test"], axis=1)[:, :3]
    pd.DataFrame({"id": test["id"], "prediction": [" ".join(OPTIONS[i] for i in r) for r in top3]}
                 ).to_csv("/kaggle/working/submission.csv", index=False)
    print(f"saved submission.csv; total wall {(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
