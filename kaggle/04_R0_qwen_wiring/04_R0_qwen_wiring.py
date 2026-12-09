"""
Cycle 04 / 04_R0 — Qwen-7B-4bit 疎通チェック（NO SUBMIT・技術ゲートのみ）

目的（[[knowledge/04/cycle04_2_routing_week_plan]] 04_R0）: 週の最大リスク＝「Qwen-7B-4bit が
  Kaggle T4(torch2.10) kernel 内で動くか」を、**数十問の安価 run** で潰す（full run 04_R1 の前提）。
  確認する3点:
    (a) bitsandbytes 4-bit(nf4) で Qwen2.5-7B-Instruct が T4 16GB にロードできるか
    (b) per-option 尤度スコアリング（5択 A-E の logprob 比較）で MAP@3 が算出できるか
    (c) answerable 自己申告（Yes/No の logprob）= Self-Route 信号が parseable に取れるか
  → 3点が通れば 04_R1 で cdeotte2000 full run。NG なら AWQ/gptq or Qwen-3B へ縮小 or Qwen 断念。

設計（[[kaggle/04_01a_reader_modernbert]] の retrieval を流用）:
  FIXED retrieval = 03_04b: TF-IDF top-50 → bge-reranker-v2-m3(query=質問のみ) → top-k → context。
  reader = Qwen2.5-7B-Instruct（生成 LLM・fine-tune なし＝160問データ希少を回避）。
  審判（疎通段階）= official-200 から N_WIRE 問の MAP@3 が出れば PASS（数値の高低は問わない）。
  ⚠️ NO SUBMIT。submission.csv は作らない（疎通確認のみ）。Kaggle T4 ~15-25分想定。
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
from transformers import AutoModelForSequenceClassification, AutoTokenizer

OPTIONS = ["A", "B", "C", "D", "E"]
RERANK_POOL = 50
RERANK_QUERY_MODE = "prompt"
WORDS_PER_CHUNK_256 = 200
TOP_K = 5
MAX_CTX_CHARS = int(4000 * 3.6)   # ~4k token 相当（疎通なので控えめ）
RERANK_BATCH = 128; RERANK_MAXLEN = 512
N_WIRE = int(os.environ.get("N_WIRE", "24"))   # 疎通に使う official 問数（安価）
SEED = 42
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."


# ---------- retrieval（04_01a から流用・最小） ----------
def _find_one(*names, root="/kaggle/input"):
    for nm in names:
        hits = glob.glob(f"{root}/**/{nm}", recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(str(names))


def _find_corpus_dir(root="/kaggle/input"):
    for h in glob.glob(f"{root}/**/dataset_info.json", recursive=True):
        d = os.path.dirname(h)
        if glob.glob(f"{d}/*.arrow"):
            return d
    for a in glob.glob(f"{root}/**/*.arrow", recursive=True):
        return os.path.dirname(a)
    raise FileNotFoundError("corpus arrow dir")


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


def _find_qwen_dir(root="/kaggle/input"):
    """Qwen reader を探す（config.json の model_type で判定）。"""
    import json
    for cfg in sorted(glob.glob(f"{root}/**/config.json", recursive=True)):
        d = os.path.dirname(cfg)
        has_w = glob.glob(f"{d}/*.safetensors") or os.path.exists(f"{d}/pytorch_model.bin") \
                or os.path.exists(f"{d}/model.safetensors") or glob.glob(f"{d}/model-*.safetensors")
        if not has_w:
            continue
        try:
            mt = json.load(open(cfg)).get("model_type", "")
        except Exception:
            mt = ""
        if "qwen" in mt.lower() or "qwen" in d.lower():
            print(f"=== Qwen reader dir: {d} (model_type={mt}) ===", flush=True)
            return d
    raise FileNotFoundError("Qwen reader dir")


def load_corpus(corpus_dir):
    from datasets import load_from_disk
    df = load_from_disk(corpus_dir).to_pandas()
    for c in ("title", "section", "text"):
        if c not in df.columns:
            df[c] = ""
    return df


def rechunk_token256(df):
    T, S, X = df["title"].fillna("").tolist(), df["section"].fillna("").tolist(), df["text"].fillna("").tolist()
    ot, os_ = [], []
    for ttl, sec, txt in zip(T, S, X):
        if not txt:
            continue
        pre = f"{ttl}. {sec}. "; words = txt.split()
        pieces = [" ".join(words[i:i+WORDS_PER_CHUNK_256]) for i in range(0, len(words), WORDS_PER_CHUNK_256)] or [txt]
        for p in pieces:
            ot.append(p); os_.append(pre + p)
    return pd.DataFrame({"text": ot, "search_text": os_})


def make_query(row):
    return f"{row['prompt']} " + " ".join(str(row[o]) for o in OPTIONS)


def tfidf_pool(queries, corpus_df, pool):
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=2_000_000)
    cmat = vec.fit_transform(corpus_df["search_text"].tolist())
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
    return pools


def rerank_pools(queries, pools, model_dir):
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
        ranked = sorted(buf.get(qi, []), key=lambda x: -x[0]); out[qi] = [c for _, c in ranked]
    del mdl, tok; gc.collect(); torch.cuda.empty_cache()
    return out


def pools_to_context(pools, top_k):
    return [" ".join(p[:top_k])[:MAX_CTX_CHARS] if p else "" for p in pools]


# ---------- Qwen reader（per-option 尤度 + answerable） ----------
def build_prompt(context, question, options):
    opt_txt = "\n".join(f"{l}. {o}" for l, o in zip(OPTIONS, options))
    return (
        "You are a careful science exam solver. Use the context to choose the single best answer.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\nOptions:\n{opt_txt}\n\n"
        "Answer with the single letter (A, B, C, D, or E). Answer:"
    )


def load_qwen(qwen_dir):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(qwen_dir)
    t = time.time()
    mdl = AutoModelForCausalLM.from_pretrained(qwen_dir, quantization_config=bnb,
                                               device_map="auto", torch_dtype=torch.float16)
    mdl.eval()
    print(f"=== Qwen 4bit loaded in {time.time()-t:.1f}s ===", flush=True)
    return tok, mdl


@torch.no_grad()
def score_options(tok, mdl, prompt):
    """5択 A-E の次トークン logprob を返す（per-option 尤度の簡便版＝Answer: 直後の文字確率）。"""
    enc = tok(prompt, return_tensors="pt").to(mdl.device)
    logits = mdl(**enc).logits[0, -1, :].float()
    logprobs = torch.log_softmax(logits, dim=-1)
    # 各選択肢レターの先頭トークン id（" A" と "A" 両方試して大きい方）
    scores = []
    for l in OPTIONS:
        ids = set()
        for variant in (l, " " + l):
            t = tok.encode(variant, add_special_tokens=False)
            if t:
                ids.add(t[0])
        scores.append(max(float(logprobs[i]) for i in ids) if ids else -1e9)
    return np.array(scores, dtype=np.float32)


@torch.no_grad()
def answerable_prob(tok, mdl, context, question):
    """Self-Route 信号: 'この文脈で答えられるか Yes/No' の Yes 確率。"""
    p = ("Given ONLY the context below, can the question be answered confidently?\n\n"
         f"Context:\n{context}\n\nQuestion: {question}\n\nReply Yes or No. Answer:")
    enc = tok(p, return_tensors="pt").to(mdl.device)
    logits = mdl(**enc).logits[0, -1, :].float()
    lp = torch.log_softmax(logits, dim=-1)
    def _p(word):
        ids = set()
        for v in (word, " " + word):
            t = tok.encode(v, add_special_tokens=False)
            if t:
                ids.add(t[0])
        return max(float(lp[i]) for i in ids) if ids else -1e9
    y, n = _p("Yes"), _p("No")
    return float(np.exp(y) / (np.exp(y) + np.exp(n) + 1e-9))


def map_at_3(y, probs):
    top3 = np.argsort(-probs, axis=1)[:, :3]
    return float(np.mean([1.0/(list(top3[i]).index(t)+1) if t in top3[i] else 0.0 for i, t in enumerate(y)]))


def main():
    t0 = time.time()
    print(f"=== 04_R0 QWEN WIRING (N_WIRE={N_WIRE}, NO SUBMIT) ===", flush=True)
    try:
        out = subprocess.run(["find", "/kaggle/input", "-maxdepth", "3", "-printf", "%p\n"],
                             capture_output=True, text=True, timeout=15)
        print(out.stdout[:3000], flush=True)
    except Exception as e:
        print(f"(find failed: {e})", flush=True)

    corpus_dir = _find_corpus_dir(); rerank_dir = _find_reranker_dir(); qwen_dir = _find_qwen_dir()
    train = pd.read_csv(_find_one("train.csv"))
    val = train.head(N_WIRE).copy() if "answer" in train.columns else train.head(N_WIRE).copy()
    print(f"train {train.shape} -> wiring val {val.shape}", flush=True)

    corpus_df = rechunk_token256(load_corpus(corpus_dir))
    print(f"corpus chunks {len(corpus_df):,}", flush=True)
    queries = [make_query(r) for _, r in val.iterrows()]
    prompts = [str(r["prompt"]) for _, r in val.iterrows()]
    pools = tfidf_pool(queries, corpus_df, RERANK_POOL); del corpus_df; gc.collect()
    rq = prompts if RERANK_QUERY_MODE == "prompt" else queries
    pools = rerank_pools(rq, pools, rerank_dir)
    contexts = pools_to_context(pools, TOP_K)

    tok, mdl = load_qwen(qwen_dir)
    probs, ans_ps = [], []
    for j, (_, r) in enumerate(val.iterrows()):
        opts = [str(r[o]) for o in OPTIONS]
        sc = score_options(tok, mdl, build_prompt(contexts[j], str(r["prompt"]), opts))
        probs.append(np.exp(sc - sc.max()) / np.exp(sc - sc.max()).sum())
        ans_ps.append(answerable_prob(tok, mdl, contexts[j], str(r["prompt"])))
        if j < 3:
            print(f"  q{j}: opt_logprob={np.round(sc,2)} pred={OPTIONS[int(np.argmax(sc))]} "
                  f"gold={r.get('answer','?')} answerable={ans_ps[-1]:.3f}", flush=True)
    probs = np.array(probs)

    print("\n>>> 04_R0 GATE CHECK", flush=True)
    print(f"    (a) Qwen 4bit load: PASS", flush=True)
    print(f"    (b) per-option scoring: probs shape={probs.shape}, "
          f"finite={np.isfinite(probs).all()}", flush=True)
    print(f"    (c) answerable signal: mean={np.mean(ans_ps):.3f} "
          f"range=[{min(ans_ps):.3f},{max(ans_ps):.3f}]", flush=True)
    if "answer" in val.columns and val["answer"].isin(OPTIONS).all():
        y = [OPTIONS.index(a) for a in val["answer"]]
        print(f"    sanity MAP@3 (N={len(y)}, 数値の高低は不問)={map_at_3(y, probs):.4f}", flush=True)
    print(f"\nWIRING DONE. NO SUBMIT. total wall {(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
