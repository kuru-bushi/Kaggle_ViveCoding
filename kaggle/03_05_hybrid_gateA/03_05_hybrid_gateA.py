"""
Cycle 03 / 03_05 — hybrid (C3) ABLATION : GATE-A (recall only, NO reader)

目的（ゲートA, [[knowledge/03/cycle03_7_hybrid_corpus_plan]] §0）:
  第1段 retrieval だけを「TF-IDF単独 → TF-IDF+gte-small の RRF 融合」に替え、
  **融合が recall@50/@5 を TF-IDF単独より上げるか**だけを測る（reader を回さない＝安い）。
  これが上がらなければ hybrid は死＝以降の submit を 0 本でスキップする（reranker は
  pool に正解がある前提なので、recall が上がらなければ下流も上がらない）。

何を1回で測るか: 融合重み w_dense ∈ {0.0, 0.25, 0.5, 0.75, 1.0} を**1 run で全て**。
  検索（TF-IDF fit + dense encode）は1回だけ実行し、ランク融合は post-retrieval（再エンコード不要）。
  w=0.0 ≡ TF-IDF単独（recall@5 anchor 0.825 / recall@50 0.90, 公式40）。w=1.0 ≡ gte-small単独。

設定基準・考察の型（[[feedback-param-basis-and-consideration]] / 計画書 §2.5）:
  - RRF定数 k=60: RRF 原論文(Cormack+ 2009)/ cycle03_2 §C3「RRF(k=60)は weight 不要で堅牢」より既定。【要出典確認: 論文の実在・k=60 の出所は一次ソース未確認】
  - 融合重み 5水準: dense/sparse 相補仮説（knowledge/search/04 原則2 / 2nd・4th place hybrid 採用）。【要出典確認】
  - embedder=gte-small: Lizhecheng02 で gte-small 0.851>bge 0.822（自前知見）。【要出典確認】
  予測: もし中間 w が両端（単独）を recall で上回れば「本タスクも sparse/dense 相補的＝文献どおり」。
       どの w も単独超えなしなら「03_03 で dense≤sparse だった通り、本タスクは語彙一致が支配的で相補性なし」と言える。

FIXED: corpus=all-paraphs(token256), 第1段 query=prompt+5択（03_03/03_04 と同じ）, pool=100。
EXECUTION (CLAUDE.md §3-bis): Kaggle T4 / internet OFF。reader 無しなので 03_03 より速い見込み。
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

# ============================ CONFIG ============================
W_DENSE_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]   # 0=sparse単独 / 1=dense単独
RRF_K = 60                                    # RRF 定数（既定60）
POOL = 100                                    # 各 retriever の候補数（融合の頭出し）
TOPN = 50                                     # 融合後に残す件数（recall@50 まで見る）
CHUNK_MODE = "token256"
OPTIONS = ["A", "B", "C", "D", "E"]
WORDS_PER_CHUNK_256 = 200
EMB_BATCH = 256
DENSE_KEY = "gte-small"
DENSE_QUERY_PREFIX = ""
DENSE_PASSAGE_PREFIX = ""
SMOKE = bool(int(os.environ.get("SMOKE", "0")))


# ----------------------------- input discovery -----------------------------
def _debug_inputs():
    print(f"=== GATE-A hybrid  W_GRID={W_DENSE_GRID}  RRF_K={RRF_K} POOL={POOL} ===", flush=True)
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


# ----------------------------- corpus -----------------------------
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


# ----------------------------- retrieval -> RANK LISTS (chunk indices) -----------------------------
def tfidf_ranklists(queries, corpus_df, pool):
    """Per-query ordered np.array of chunk indices (best first), up to `pool`."""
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
    print(f"  TF-IDF ranklists for {len(out)} q in {time.time()-t:.1f}s", flush=True)
    return out


def _encode(model, texts, prefix, bs):
    if prefix:
        texts = [prefix + t for t in texts]
    return model.encode(texts, batch_size=bs, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False).astype(np.float16)


def dense_ranklists(queries, corpus_df, pool, model_dir):
    """Per-query ordered np.array of chunk indices via gte-small cosine top-`pool`."""
    from sentence_transformers import SentenceTransformer
    t = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_dir, device=dev)
    passages = corpus_df["search_text"].tolist()
    print(f"  encoding {len(passages):,} passages ({DENSE_KEY}) ...", flush=True)
    corpus_emb = _encode(model, passages, DENSE_PASSAGE_PREFIX, EMB_BATCH)
    q_emb = _encode(model, queries, DENSE_QUERY_PREFIX, EMB_BATCH)
    print(f"  encoded corpus{corpus_emb.shape} q{q_emb.shape} in {time.time()-t:.1f}s", flush=True)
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
    del corpus_t; gc.collect(); torch.cuda.empty_cache()
    print(f"  dense ranklists for {len(out)} q in {time.time()-t:.1f}s", flush=True)
    return out


def rrf_fuse(sp_lists, dn_lists, w_dense, k, topn):
    """Weighted RRF over chunk-index rank lists -> per-query fused top-`topn` indices."""
    fused = []
    for sp, dn in zip(sp_lists, dn_lists):
        score = {}
        if w_dense < 1.0:
            for rank, idx in enumerate(sp):
                score[idx] = score.get(idx, 0.0) + (1.0 - w_dense) / (k + rank + 1)
        if w_dense > 0.0:
            for rank, idx in enumerate(dn):
                score[idx] = score.get(idx, 0.0) + w_dense / (k + rank + 1)
        ordered = sorted(score.keys(), key=lambda x: -score[x])[:topn]
        fused.append(ordered)
    return fused


# ----------------------------- recall proxy (lexical support) -----------------------------
def _norm(s): return " ".join(str(s).lower().split())


def _supports(chunk, gold, thresh=0.6):
    g = _norm(gold)
    if not g:
        return False
    toks = [w for w in g.split() if len(w) >= 4] or g.split()
    c = _norm(chunk)
    return (sum(1 for w in toks if w in c) / len(toks)) >= thresh


def recall_at(fused_idx_lists, texts, golds, ks=(5, 50)):
    out = {}
    for k in ks:
        hits = [int(any(_supports(texts[j], g) for j in fl[:k])) for fl, g in zip(fused_idx_lists, golds)]
        out[k] = float(np.mean(hits)) if hits else 0.0
    return out


def main():
    t0 = time.time(); _debug_inputs()
    corpus_dir = _find_corpus_dir(); emb_dir = _find_embedder_dir(DENSE_KEY)
    train = pd.read_csv(_find_one("train.csv"))
    gronimo = pd.read_csv(_find_gronimo())
    print(f"train {train.shape} gronimo {gronimo.shape}", flush=True)
    if SMOKE:
        train, gronimo = train.head(8).copy(), gronimo.head(20).copy()

    corpus_df = load_corpus(corpus_dir)
    if SMOKE:
        corpus_df = corpus_df.head(20000).copy()
    corpus_df = rechunk_corpus(corpus_df, CHUNK_MODE)
    texts = corpus_df["text"].tolist()

    # gold answer text per query (recall は gold のある official train + gronimo のみ)
    off_gold = [str(r[r["answer"]]) for _, r in train.iterrows()]
    gr_gold = [str(r[r["answer"]]) for _, r in gronimo.iterrows()]
    n_off = len(train)
    queries = ([make_query(r) for _, r in train.iterrows()]
               + [make_query(r) for _, r in gronimo.iterrows()])

    sp_lists = tfidf_ranklists(queries, corpus_df, POOL)
    dn_lists = dense_ranklists(queries, corpus_df, POOL, emb_dir)
    del corpus_df; gc.collect()

    # official val=40 split (seed42, 既存 harness と同じ) を anchor 比較用に併記
    rng = np.random.RandomState(42); perm = rng.permutation(n_off); n_val = max(1, n_off // 5)
    val_idx = perm[:n_val]

    print(f"\n=== 03_05 GATE-A recall (proxy=lexical support, thresh0.6) ===", flush=True)
    print(f"{'w_dense':>8} | {'off40 r@5':>9} {'off40 r@50':>10} | {'offALL r@5':>10} {'offALL r@50':>11} | "
          f"{'gron r@5':>8} {'gron r@50':>9}", flush=True)
    results = []
    for w in W_DENSE_GRID:
        fused = rrf_fuse(sp_lists, dn_lists, w, RRF_K, TOPN)
        off_fused = fused[:n_off]; gr_fused = fused[n_off:]
        r_off_all = recall_at(off_fused, texts, off_gold)
        r_off_40 = recall_at([off_fused[i] for i in val_idx], texts, [off_gold[i] for i in val_idx])
        r_gr = recall_at(gr_fused, texts, gr_gold)
        results.append(dict(w=w, off40=r_off_40, offAll=r_off_all, gron=r_gr))
        print(f"{w:>8.2f} | {r_off_40[5]:>9.4f} {r_off_40[50]:>10.4f} | "
              f"{r_off_all[5]:>10.4f} {r_off_all[50]:>11.4f} | {r_gr[5]:>8.4f} {r_gr[50]:>9.4f}", flush=True)

    base = results[0]  # w=0.0 = TF-IDF単独
    print(f"\n>>> GATE-A VERDICT (anchor: w=0 sparse単独 off40 r@5={base['off40'][5]:.4f} r@50={base['off40'][50]:.4f})", flush=True)
    best5 = max(results, key=lambda r: r["off40"][5]); best50 = max(results, key=lambda r: r["off40"][50])
    lift5 = best5["off40"][5] - base["off40"][5]; lift50 = best50["off40"][50] - base["off40"][50]
    print(f"  best off40 r@5 = w={best5['w']} ({best5['off40'][5]:.4f}, Δ{lift5:+.4f})", flush=True)
    print(f"  best off40 r@50= w={best50['w']} ({best50['off40'][50]:.4f}, Δ{lift50:+.4f})", flush=True)
    verdict = "PASS (融合が sparse 単独を上回る→ゲートB へ)" if (lift5 > 0 or lift50 > 0) \
              else "FAIL (融合は sparse 単独を超えず→03_05 submit スキップ)"
    print(f"  VERDICT: {verdict}", flush=True)
    print(f"\ntotal wall {(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
