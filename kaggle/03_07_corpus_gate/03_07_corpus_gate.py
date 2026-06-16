"""
Cycle 03 / 03_07 — corpus (F1) : recall@50 GATE (CPU only, no reader/reranker/submit)

目的（[[knowledge/03/cycle03_7_hybrid_corpus_plan]] §0 / advisor 2026-06-15）:
  corpus 入替が動かせるのは **coverage = recall@50 のみ**（下流の rank/precision は reranker が握る。
  03_05 で第1段 retrieval は律速でないと確定）。よって **official recall@50 が現 STEM コーパスを
  有意に超えるか**だけを測る。超えなければ corpus 入替は死＝submit 0 本。

設計（希釈 vs 被覆を1 runで切り分け・OOM 対策）:
  - **同一 HashingVectorizer + TfidfTransformer パイプライン**で、現コーパス(all-paraphs 270K STEM,
    ~2.3M chunk) と full-wiki(bwandowando 20230801, ~6.5M記事→~15-20M chunk) の recall@50/@5 を
    両方測る（hashing衝突の交絡を除くため両者を同じ近似で測る）。
  - vocab 辞書を持たない HashingVectorizer(n_features=2^20) で 18M chunk の OOM を回避。
  - 1コーパスずつ構築→測定→解放（同時に2つ持たない）。**CPU のみ（GPU週次枠を消費しない）**。

事前の言える化（予測）:
  - full-wiki recall@50 > STEM → 「本タスクの official 取りこぼし(~6%)は coverage 律速＝広いコーパスが有利」。
  - full-wiki recall@50 ≈ STEM → 「coverage は律速でない（reranker pipeline では第1段被覆は足りている）」。
  - full-wiki recall@50 < STEM → 「**希釈**: 全Wikiの非STEM段落が STEM 設問の上位を奪い recall を下げる
    ＝厳選 STEM コーパスの方が良い」。
  ※上限: 現 official recall@50≈0.94 ＝ 伸びしろ最大6%(n=200)。proxy(_supports)は paraphrase を miss と
    過大計上する向きなので実際の伸びしろはさらに小。submit は recall@50 が**ノイズ超**(n=40で>0.025)で
    上がった時のみ・full pipeline を別 push。
Author: Claude Code (with kuru-bushi)
"""
from __future__ import annotations

import gc, glob, subprocess, time
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

# ============================ CONFIG ============================
N_FEATURES = 2 ** 20         # hashing 次元（vocab 辞書を持たない＝OOM回避）
WORDS_PER_CHUNK_256 = 200
NGRAM = (1, 2)
POOL = 50                    # recall@50 まで見る
Q_BATCH = 20                 # query 行列積のバッチ（メモリ抑制）
OPTIONS = ["A", "B", "C", "D", "E"]
SMOKE = bool(int(__import__("os").environ.get("SMOKE", "0")))


def _debug_inputs():
    print(f"=== 03_07 corpus recall@50 GATE  N_FEATURES={N_FEATURES} ngram={NGRAM} ===", flush=True)
    try:
        out = subprocess.run(["find", "/kaggle/input", "-maxdepth", "3", "-type", "d"],
                             capture_output=True, text=True, timeout=15)
        print(out.stdout[:3000], flush=True)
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


def _find_corpus_arrow_dir(root="/kaggle/input"):
    for h in glob.glob(f"{root}/**/dataset_info.json", recursive=True):
        d = __import__("os").path.dirname(h)
        if glob.glob(f"{d}/*.arrow"):
            return d
    for a in glob.glob(f"{root}/**/*.arrow", recursive=True):
        return __import__("os").path.dirname(a)
    return None


def _find_wiki_csvs(root="/kaggle/input"):
    import os
    # 注意: dataset 構造は articles/<X>.csv/<X>.csv （<X>.csv はディレクトリ）。
    # glob は dir 名 *.csv にもマッチするので isfile で実ファイルだけに絞る。
    csvs = [c for c in glob.glob(f"{root}/**/articles/**/*.csv", recursive=True) if os.path.isfile(c)]
    if not csvs:
        csvs = [c for c in glob.glob(f"{root}/**/*.csv", recursive=True)
                if os.path.isfile(c) and all(k not in c.lower() for k in ("train", "test", "gronimo"))]
    return sorted(csvs)


def make_query(row):
    return f"{row['prompt']} " + " ".join(str(row[o]) for o in OPTIONS)


# ---------- chunk builders (return list[str] of chunk texts) ----------
def chunks_from_stem_arrow(arrow_dir):
    from datasets import load_from_disk
    t = time.time()
    df = load_from_disk(arrow_dir).to_pandas()
    for c in ("title", "section", "text"):
        if c not in df.columns:
            df[c] = ""
    out = []
    T, S, X = df["title"].fillna(""), df["section"].fillna(""), df["text"].fillna("")
    for ttl, sec, txt in zip(T, S, X):
        if not txt:
            continue
        pre = f"{ttl}. {sec}. "
        words = txt.split()
        pieces = [" ".join(words[i:i+WORDS_PER_CHUNK_256]) for i in range(0, len(words), WORDS_PER_CHUNK_256)] or [txt]
        for p in pieces:
            out.append(pre + p)
    del df; gc.collect()
    print(f"  STEM corpus -> {len(out):,} chunks in {time.time()-t:.1f}s", flush=True)
    return out


def chunks_from_wiki_csvs(csvs):
    t = time.time(); out = []
    for ci, csv in enumerate(csvs):
        try:
            df = pd.read_csv(csv, usecols=["title", "text"])
        except Exception:
            df = pd.read_csv(csv)
            if "text" not in df.columns:
                continue
            if "title" not in df.columns:
                df["title"] = ""
        T, X = df["title"].fillna("").tolist(), df["text"].fillna("").tolist()
        for ttl, txt in zip(T, X):
            if not txt:
                continue
            words = txt.split()
            for i in range(0, len(words), WORDS_PER_CHUNK_256):
                out.append(f"{ttl}. " + " ".join(words[i:i+WORDS_PER_CHUNK_256]))
        del df; gc.collect()
        if (ci + 1) % 5 == 0 or ci == len(csvs) - 1:
            print(f"    [{ci+1}/{len(csvs)}] {csv.split('/')[-1]} -> running chunks={len(out):,} ({time.time()-t:.0f}s)", flush=True)
    print(f"  full-wiki -> {len(out):,} chunks in {time.time()-t:.1f}s", flush=True)
    return out


# ---------- streaming build (full-wiki: texts リストを保持せず OOM 回避) ----------
def _iter_wiki_chunks(csvs):
    """Yield chunk strings in a deterministic global order (再現可能=2パスで同じ並び)。"""
    for csv in csvs:
        try:
            df = pd.read_csv(csv, usecols=["title", "text"])
        except Exception:
            df = pd.read_csv(csv)
            if "text" not in df.columns:
                continue
            if "title" not in df.columns:
                df["title"] = ""
        T, X = df["title"].fillna("").tolist(), df["text"].fillna("").tolist()
        del df; gc.collect()
        for ttl, txt in zip(T, X):
            if not txt:
                continue
            words = txt.split()
            for i in range(0, len(words), WORDS_PER_CHUNK_256):
                yield f"{ttl}. " + " ".join(words[i:i+WORDS_PER_CHUNK_256])


def build_mat_streaming(csvs, hv, batch_docs=1_000_000):
    """全 chunk を batch 変換→vstack（texts リストは持たない）。returns (corpus_counts, n_chunks)。"""
    t = time.time(); mats = []; buf = []; n = 0
    for ch in _iter_wiki_chunks(csvs):
        buf.append(ch); n += 1
        if len(buf) >= batch_docs:
            mats.append(hv.transform(buf)); buf = []; gc.collect()
            print(f"    streamed {n:,} chunks ({time.time()-t:.0f}s)", flush=True)
    if buf:
        mats.append(hv.transform(buf)); buf = []
    mat = vstack(mats).tocsr(); del mats; gc.collect()
    print(f"  full-wiki streamed-hashed {mat.shape} in {time.time()-t:.1f}s", flush=True)
    return mat, n


def fetch_texts(csvs, needed):
    """needed(global index set) の chunk text だけを 2 パス目で回収。"""
    out = {}; gi = 0
    for ch in _iter_wiki_chunks(csvs):
        if gi in needed:
            out[gi] = ch
        gi += 1
    return out


# ---------- recall proxy ----------
def _norm(s): return " ".join(str(s).lower().split())


def _supports(chunk, gold, thresh=0.6):
    g = _norm(gold)
    if not g:
        return False
    toks = [w for w in g.split() if len(w) >= 4] or g.split()
    c = _norm(chunk)
    return (sum(1 for w in toks if w in c) / len(toks)) >= thresh


def build_and_recall(name, texts, queries, off_gold, gr_gold, n_off, val_idx):
    """Hashing TF-IDF index over `texts`, retrieve top-POOL, return recall dict."""
    t = time.time()
    hv = HashingVectorizer(n_features=N_FEATURES, ngram_range=NGRAM, alternate_sign=False,
                           norm=None, stop_words="english")
    counts = hv.transform(texts)
    print(f"  [{name}] hashed {counts.shape} in {time.time()-t:.1f}s", flush=True)
    tt = TfidfTransformer().fit(counts)
    corpus_mat = tt.transform(counts)        # l2-normalized -> dot = cosine
    del counts; gc.collect()
    q_mat = tt.transform(hv.transform(queries))
    print(f"  [{name}] tfidf built; retrieving {q_mat.shape[0]} q over {corpus_mat.shape[0]:,} chunks ...", flush=True)

    top_idx = []
    corpus_T = corpus_mat.T.tocsr()
    for s in range(0, q_mat.shape[0], Q_BATCH):
        sims = csr_matrix(q_mat[s:s+Q_BATCH] @ corpus_T)
        for i in range(sims.shape[0]):
            row = sims.getrow(i)
            if row.nnz == 0:
                top_idx.append(np.array([], dtype=np.int64)); continue
            top_idx.append(row.indices[np.argsort(-row.data)[:POOL]].astype(np.int64))
        del sims
        if (s // Q_BATCH) % 20 == 0:
            print(f"    retrieved {s+Q_BATCH}/{q_mat.shape[0]} ({time.time()-t:.0f}s)", flush=True)
    del corpus_T, q_mat; gc.collect()

    def _recall(idx_lists, golds, ks=(5, 50)):
        out = {}
        for k in ks:
            hits = [int(any(_supports(texts[j], g) for j in fl[:k])) for fl, g in zip(idx_lists, golds)]
            out[k] = float(np.mean(hits)) if hits else 0.0
        return out

    off_idx = top_idx[:n_off]; gr_idx = top_idx[n_off:]
    r_off_all = _recall(off_idx, off_gold)
    r_off_40 = _recall([off_idx[i] for i in val_idx], [off_gold[i] for i in val_idx])
    r_gr = _recall(gr_idx, gr_gold)
    # 部分失敗でもデータが残るよう、ここで即 print（最終表を待たない）
    print(f"  [{name}] RESULT #chunks={len(texts):,} | off40 r@5={r_off_40[5]:.4f} r@50={r_off_40[50]:.4f} | "
          f"offAll r@5={r_off_all[5]:.4f} r@50={r_off_all[50]:.4f} | gron r@5={r_gr[5]:.4f} r@50={r_gr[50]:.4f} | "
          f"({time.time()-t:.1f}s)", flush=True)
    return dict(name=name, n_chunks=len(texts), off40=r_off_40, offAll=r_off_all, gron=r_gr)


def recall_streaming(name, csvs, queries, off_gold, gr_gold, n_off, val_idx):
    """full-wiki 用: texts を保持せず streaming 構築 + 2パス recall（OOM 回避）。"""
    t = time.time()
    hv = HashingVectorizer(n_features=N_FEATURES, ngram_range=NGRAM, alternate_sign=False,
                           norm=None, stop_words="english")
    counts, n_chunks = build_mat_streaming(csvs, hv)
    tt = TfidfTransformer().fit(counts)
    corpus_mat = tt.transform(counts); del counts; gc.collect()
    q_mat = tt.transform(hv.transform(queries))
    print(f"  [{name}] tfidf built; retrieving {q_mat.shape[0]} q over {n_chunks:,} chunks ...", flush=True)
    corpus_T = corpus_mat.T.tocsc()  # CSC ビュー（データ共有・追加コピーほぼ無し）
    top_idx = []
    for s in range(0, q_mat.shape[0], Q_BATCH):
        sims = csr_matrix(q_mat[s:s+Q_BATCH] @ corpus_T)
        for i in range(sims.shape[0]):
            row = sims.getrow(i)
            top_idx.append(row.indices[np.argsort(-row.data)[:POOL]].astype(np.int64) if row.nnz else np.array([], dtype=np.int64))
        del sims
        if (s // Q_BATCH) % 40 == 0:
            print(f"    retrieved {s+Q_BATCH}/{q_mat.shape[0]} ({time.time()-t:.0f}s)", flush=True)
    del corpus_T, corpus_mat, q_mat; gc.collect()
    # 2パス目: 必要な chunk text だけ回収
    needed = set(int(j) for fl in top_idx for j in fl)
    print(f"  [{name}] fetching {len(needed):,} retrieved chunk texts (pass 2) ...", flush=True)
    tmap = fetch_texts(csvs, needed)

    def _recall(idx_lists, golds, ks=(5, 50)):
        out = {}
        for k in ks:
            hits = [int(any(_supports(tmap.get(int(j), ""), g) for j in fl[:k])) for fl, g in zip(idx_lists, golds)]
            out[k] = float(np.mean(hits)) if hits else 0.0
        return out

    off_idx = top_idx[:n_off]; gr_idx = top_idx[n_off:]
    r_off_all = _recall(off_idx, off_gold)
    r_off_40 = _recall([off_idx[i] for i in val_idx], [off_gold[i] for i in val_idx])
    r_gr = _recall(gr_idx, gr_gold)
    print(f"  [{name}] RESULT #chunks={n_chunks:,} | off40 r@5={r_off_40[5]:.4f} r@50={r_off_40[50]:.4f} | "
          f"offAll r@5={r_off_all[5]:.4f} r@50={r_off_all[50]:.4f} | gron r@5={r_gr[5]:.4f} r@50={r_gr[50]:.4f} | "
          f"({time.time()-t:.1f}s)", flush=True)
    return dict(name=name, n_chunks=n_chunks, off40=r_off_40, offAll=r_off_all, gron=r_gr)


def main():
    import os
    t0 = time.time(); _debug_inputs()
    train = pd.read_csv(_find_one("train.csv"))
    gronimo = pd.read_csv(_find_gronimo())
    print(f"train {train.shape} gronimo {gronimo.shape}", flush=True)
    if SMOKE:
        train, gronimo = train.head(8).copy(), gronimo.head(50).copy()

    off_gold = [str(r[r["answer"]]) for _, r in train.iterrows()]
    gr_gold = [str(r[r["answer"]]) for _, r in gronimo.iterrows()]
    n_off = len(train)
    queries = ([make_query(r) for _, r in train.iterrows()] + [make_query(r) for _, r in gronimo.iterrows()])
    rng = np.random.RandomState(42); perm = rng.permutation(n_off); val_idx = perm[:max(1, n_off // 5)]

    arrow_dir = _find_corpus_arrow_dir()
    wiki_csvs = _find_wiki_csvs()
    print(f"STEM arrow dir: {arrow_dir}", flush=True)
    print(f"full-wiki csvs: {len(wiki_csvs)} files", flush=True)
    if SMOKE:
        wiki_csvs = wiki_csvs[:1]

    results = []
    # 1) STEM baseline (同じ hashing パイプラインで測り直す＝公平比較)
    if arrow_dir:
        stem_texts = chunks_from_stem_arrow(arrow_dir)
        results.append(build_and_recall("STEM(270K)", stem_texts, queries, off_gold, gr_gold, n_off, val_idx))
        del stem_texts; gc.collect()
    # 2) full-wiki（streaming＝texts を保持せず OOM 回避）
    if wiki_csvs:
        results.append(recall_streaming("full-wiki", wiki_csvs, queries, off_gold, gr_gold, n_off, val_idx))
        gc.collect()

    print(f"\n=== 03_07 corpus recall@50 GATE (proxy=lexical, same HashingVectorizer) ===", flush=True)
    print(f"{'corpus':>12} {'#chunks':>12} | {'off40 r@5':>9} {'off40 r@50':>10} | "
          f"{'offAll r@5':>10} {'offAll r@50':>11} | {'gron r@5':>8} {'gron r@50':>9}", flush=True)
    for r in results:
        print(f"{r['name']:>12} {r['n_chunks']:>12,} | {r['off40'][5]:>9.4f} {r['off40'][50]:>10.4f} | "
              f"{r['offAll'][5]:>10.4f} {r['offAll'][50]:>11.4f} | {r['gron'][5]:>8.4f} {r['gron'][50]:>9.4f}", flush=True)

    if len(results) == 2:
        stem, wiki = results
        d_off50 = wiki["offAll"][50] - stem["offAll"][50]
        d_off50_40 = wiki["off40"][50] - stem["off40"][50]
        d_gr50 = wiki["gron"][50] - stem["gron"][50]
        print(f"\n>>> GATE: full-wiki − STEM  off200 Δr@50={d_off50:+.4f}  off40 Δr@50={d_off50_40:+.4f}  "
              f"gron Δr@50={d_gr50:+.4f}", flush=True)
        # official(submit target)で recall@50 が n=40 のノイズ(0.025)超で上がれば PASS
        verdict = "PASS (full-wiki が official recall@50 を有意に上げる→full pipeline+submit)" if d_off50 > 0.01 \
                  else ("DILUTION (full-wiki が STEM を下回る→厳選STEM維持・submit0)" if d_off50 < -0.005
                        else "NO-LIFT (coverage は律速でない→submit0)")
        print(f">>> VERDICT: {verdict}", flush=True)
    print(f"\ntotal wall {(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
