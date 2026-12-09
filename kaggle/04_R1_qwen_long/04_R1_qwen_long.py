"""
Cycle 04 / 04_R1 — Qwen-long アーム per-q 取得（NO SUBMIT・相補性ゲート用）

目的（[[knowledge/04/cycle04_2_routing_week_plan]] 04_R1）: routing 比較の「high アーム」=
  Qwen-7B-Instruct(4bit) × 深い context(top20@~4k) を、04_00b と**同一の cdeotte2000 + official40**
  で回し、per-q（qwen_correct / qwen_margin / answerable / gold_in_top5/50 / 全5択prob）を出力する。
  → 既存 m2-short per-q（data/tmp/04_00b_out/diag_cdeotte_hardval.csv, id 0..1999）と **id で join** し、
    04_02/04_R2 で oracle・uniform・routing 3手法を **offline** 比較する（GPU 追加なし）。

相補性ゲート（advisor）: Qwen が「m2 全体超え」でなくとも、低 margin / gold not in top5 の難問サブセットで
  m2 と**異なる勝ち方**をすれば routing 価値あり。全層 m2 勝ち（相補性ゼロ）なら撤退。

整合の鍵: cdeotte val は 04_00b と同一ロジック（同 cdeotte ファイル・同 dedup・seed=42・sample(n=2000)）で
  再構築すれば row 位置（id 0..1999）が一致する。retrieval も 03_04b 固定（TF-IDF top50→bge-rerank
  q=prompt）で m2 と同一プール。context 深さのみ top20（m2 は top5）。

FIXED retrieval = 03_04b。reader = Qwen2.5-7B-Instruct(4bit nf4)。NO SUBMIT。Kaggle T4 ~3-4h 想定。
  env: TOP_K(既定20) / CTX_TOKENS(既定4000) / CDEOTTE_N(既定2000) / SMOKE / DO_OFFICIAL(既定1)。
Author: Claude Code (with kuru-bushi)
"""
from __future__ import annotations

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # 断片化→OOM 対策（v1 で q~900 OOM）

import gc, glob, json, subprocess, sys, time
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

OPTIONS = ["A", "B", "C", "D", "E"]
RERANK_POOL = 50
RECALL_POOL = 50
RERANK_QUERY_MODE = "prompt"
WORDS_PER_CHUNK_256 = 200
TOP_K = int(os.environ.get("TOP_K", "20"))               # long アーム（m2 は top5）
CTX_TOKENS = int(os.environ.get("CTX_TOKENS", "4000"))   # context 上限（~token 相当）
MAX_CTX_CHARS = int(CTX_TOKENS * 3.6)
TOK_CAP = int(os.environ.get("TOK_CAP", "3072"))         # Qwen forward のトークン長ハードキャップ（OOM/速度対策・m2=512 比 6x＝long 維持）
EMPTY_EVERY = 50                                          # N 問ごとに empty_cache
SAVE_EVERY = 200                                          # N 問ごとに partial CSV 保存（再クラッシュ耐性）
RERANK_BATCH = 128; RERANK_MAXLEN = 512
CDEOTTE_N = int(os.environ.get("CDEOTTE_N", "2000"))     # cdeotte サンプル数（m2 と同一＝seed42・id 整合）
SCORE_N = int(os.environ.get("SCORE_N", "800"))          # cdeotte の先頭何問を Qwen で採点するか（v3=method C は重いので 800・~370 in-corpus）
DO_OFFICIAL = bool(int(os.environ.get("DO_OFFICIAL", "0")))  # v3: official は R0c probe で測定済(method C acc0.717)→既定OFF で GPU 節約
SMOKE = bool(int(os.environ.get("SMOKE", "0")))
SEED = 42
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."


# ---------- find helpers ----------
def _find_one(*names, root="/kaggle/input"):
    for nm in names:
        hits = glob.glob(f"{root}/**/{nm}", recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(str(names))


def _find_cdeotte(root="/kaggle/input"):
    hits = glob.glob(f"{root}/**/all_12_with_context2.csv", recursive=True)
    if hits:
        return hits[0]
    cands = [c for c in glob.glob(f"{root}/**/*with_context*.csv", recursive=True) if os.path.isfile(c)]
    if cands:
        return max(cands, key=os.path.getsize)
    raise FileNotFoundError("cdeotte all_12_with_context2.csv")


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


# ---------- cdeotte val (04_00b と同一) ----------
def _norm_prompt(s):
    return " ".join(str(s).lower().split())


def load_cdeotte_val(official_df, n):
    path = _find_cdeotte()
    df = pd.read_csv(path, usecols=lambda c: c in {"prompt", "A", "B", "C", "D", "E", "answer"})
    print(f"  cdeotte raw {df.shape} from {path}", flush=True)
    df = df[df["answer"].isin(OPTIONS)].copy()
    off_set = set(_norm_prompt(p) for p in official_df["prompt"])
    df = df[~df["prompt"].map(_norm_prompt).isin(off_set)].copy()
    df = df.dropna(subset=["prompt", "A", "B", "C", "D", "E", "answer"])
    print(f"  cdeotte after dedup-vs-official + clean: {len(df):,}", flush=True)
    if len(df) > n:
        df = df.sample(n=n, random_state=SEED)
    return df.reset_index(drop=True)


# ---------- retrieval (03_04b 固定) ----------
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
    return [" ".join(p[:top_k])[:MAX_CTX_CHARS] if p else "" for p in pools]


# ---------- gold-in-pool 判定（04_00b と同一） ----------
def _norm(s): return " ".join(str(s).lower().split())


def _supports(chunk, gold, thresh=0.6):
    g = _norm(gold)
    if not g:
        return False
    toks = [w for w in g.split() if len(w) >= 4] or g.split()
    c = _norm(chunk)
    return (sum(1 for w in toks if w in c) / len(toks)) >= thresh


# ---------- Qwen reader ----------
# v3（advisor）: 04_R0c probe で「raw+letter=acc0.50 / chat+per-option尤度=acc0.717」と判明。
#   Instruct モデルは apply_chat_template 前提。**probe の option_likelihood を verbatim 移植**（0.717 固定・触らない）。
def user_content(context, question, options):
    opt_txt = "\n".join(f"{l}. {o}" for l, o in zip(OPTIONS, options))
    return ("You are a careful science exam solver. Use the context to choose the single best answer.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\n\nOptions:\n{opt_txt}\n\n"
            "Answer with the single letter (A, B, C, D, or E).")


def install_bnb_offline():
    """internet OFF: /kaggle/input の bitsandbytes wheel を --no-index で install（新しい版優先）。
    04_R0b probe で 0.49.2/0.46.1(py3-none-manylinux_2_24) が T4 でロード可と確認済。"""
    whls = sorted([w for w in glob.glob("/kaggle/input/**/*.whl", recursive=True)
                   if "bitsandbytes" in os.path.basename(w).lower()], reverse=True)
    print(f"  bnb wheels: {whls}", flush=True)
    for w in whls:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", w],
                           capture_output=True, text=True)
        print((r.stdout + r.stderr)[-500:], flush=True)
        if r.returncode == 0:
            import bitsandbytes as bnb
            print(f"  bitsandbytes {bnb.__version__} ready", flush=True)
            return True
    raise RuntimeError("no installable bitsandbytes wheel under /kaggle/input")


def load_qwen(qwen_dir):
    install_bnb_offline()
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(qwen_dir)
    t = time.time()
    mdl = AutoModelForCausalLM.from_pretrained(qwen_dir, quantization_config=bnb, device_map="auto",
                                               torch_dtype=torch.float16, attn_implementation="sdpa")  # v3: sdpa で全 forward 高速化
    mdl.eval()
    print(f"=== Qwen 4bit+sdpa loaded in {time.time()-t:.1f}s ===", flush=True)
    return tok, mdl


@torch.no_grad()
def option_likelihood(tok, mdl, context, question, options):
    """chat template + 各選択肢本文の尤度（teacher forcing・平均 logprob）。04_R0c probe verbatim（acc0.717固定）。"""
    base = [{"role": "user", "content": user_content(context, question, options)}]
    prefix = tok.apply_chat_template(base, tokenize=False, add_generation_prompt=True)
    pre_ids = tok(prefix, return_tensors="pt", truncation=True, max_length=TOK_CAP)["input_ids"][0]
    scores = []
    for l, o in zip(OPTIONS, options):
        ans = f"{l}. {o}"
        ans_ids = tok(ans, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        full = torch.cat([pre_ids, ans_ids]).unsqueeze(0).to(mdl.device)
        logits = mdl(input_ids=full).logits[0].float()
        lp = torch.log_softmax(logits, dim=-1)
        tot = 0.0; start = len(pre_ids) - 1
        for k, tid in enumerate(ans_ids.tolist()):
            tot += float(lp[start + k, tid])
        scores.append(tot / max(1, len(ans_ids)))
    return np.array(scores, dtype=np.float32)


def map_at_3(y, probs):
    top3 = np.argsort(-probs, axis=1)[:, :3]
    return float(np.mean([1.0/(list(top3[i]).index(t)+1) if t in top3[i] else 0.0 for i, t in enumerate(y)]))


def run_arm(tag, val, contexts, pools, tok, mdl):
    """val（prompt/A-E/answer 列）× context で Qwen-long per-q を出力（method C スコアリング）。"""
    t = time.time()
    rows = []; probs_all = []
    for j, (_, r) in enumerate(val.iterrows()):
        opts = [str(r[o]) for o in OPTIONS]
        sc = option_likelihood(tok, mdl, contexts[j], str(r["prompt"]), opts)
        p = np.exp(sc - sc.max()); p = p / p.sum()
        probs_all.append(p)
        order = np.argsort(-p); psort = np.sort(p)
        gold = str(r[r["answer"]]) if r["answer"] in OPTIONS else ""
        rank = int(list(order).index(OPTIONS.index(r["answer"]))) + 1 if r["answer"] in OPTIONS else -1
        in_top5 = int(any(_supports(pt, gold) for pt in pools[j][:5]))
        in_pool = int(any(_supports(pt, gold) for pt in pools[j][:RECALL_POOL]))
        rows.append(dict(
            tag=tag, id=r.get("id", j),
            qwen_correct=int(rank == 1), qwen_pred=OPTIONS[int(order[0])], qwen_rank=rank,
            qwen_top1_prob=round(float(psort[-1]), 4), qwen_margin=round(float(psort[-1] - psort[-2]), 4),
            gold_in_top5=in_top5, gold_in_top50=in_pool,
            **{f"p_{l}": round(float(p[k]), 4) for k, l in enumerate(OPTIONS)},
        ))
        if j < 3:
            print(f"  [{tag}] q{j}: optlik={np.round(sc,2)} pred={OPTIONS[int(order[0])]} "
                  f"gold={r.get('answer','?')} rank={rank}", flush=True)
        if j and j % EMPTY_EVERY == 0:
            torch.cuda.empty_cache()
        if j and j % SAVE_EVERY == 0:
            pd.DataFrame(rows).to_csv(f"{OUT_DIR}/qwen_long_{tag}.csv", index=False)  # partial（再クラッシュ耐性）
            print(f"  [{tag}] {j}/{len(val)} ({(time.time()-t)/60:.1f}min) partial saved", flush=True)
    df = pd.DataFrame(rows)
    if val["answer"].isin(OPTIONS).all():
        y = [OPTIONS.index(a) for a in val["answer"]]
        m3 = map_at_3(y, np.array(probs_all))
        acc = float(df["qwen_correct"].mean())
        print(f"\n=== [{tag}] Qwen-long MAP@3={m3:.4f} acc={acc:.4f} n={len(df)} "
              f"(top_k={TOP_K} ctx~{CTX_TOKENS}tok) wall={(time.time()-t)/60:.1f}min ===", flush=True)
    df.to_csv(f"{OUT_DIR}/qwen_long_{tag}.csv", index=False)
    print(f"  saved {OUT_DIR}/qwen_long_{tag}.csv", flush=True)
    return df


def main():
    t0 = time.time()
    print(f"=== 04_R1 QWEN-LONG (TOP_K={TOP_K} CTX~{CTX_TOKENS}tok N={CDEOTTE_N} NO SUBMIT) ===", flush=True)
    try:
        out = subprocess.run(["find", "/kaggle/input", "-maxdepth", "3", "-printf", "%p\n"],
                             capture_output=True, text=True, timeout=15)
        print(out.stdout[:3000], flush=True)
    except Exception as e:
        print(f"(find failed: {e})", flush=True)

    corpus_dir = _find_corpus_dir(); rerank_dir = _find_reranker_dir(); qwen_dir = _find_qwen_dir()
    train = pd.read_csv(_find_one("train.csv"))
    cdeotte = load_cdeotte_val(train, CDEOTTE_N)   # 2000-sample（m2 04_00b と同一・seed42）
    # 時間/12h上限対策: 先頭 SCORE_N 問のみ採点。head() なので id(=row位置 0..) が m2 と一致し join 可能。
    if SCORE_N and len(cdeotte) > SCORE_N:
        cdeotte = cdeotte.head(SCORE_N).copy()
        print(f"  cdeotte を先頭 {SCORE_N} 問に制限（id は m2 2000-sample と整合）", flush=True)
    if SMOKE:
        cdeotte = cdeotte.head(24).copy(); train = train.head(8).copy()
    print(f"train {train.shape} cdeotte(scored) {cdeotte.shape}", flush=True)

    # 評価セット: cdeotte（adjudicator）＋ official-40（補助）
    sets = [("cdeotte_hardval", cdeotte)]
    if DO_OFFICIAL:
        sets.append(("official", train.copy()))

    # retrieval（全セット一括で TF-IDF fit/pool → rerank）
    all_val = pd.concat([v for _, v in sets], ignore_index=True)
    corpus_df = rechunk_token256(load_corpus(corpus_dir))
    if SMOKE:
        corpus_df = corpus_df.head(50000).copy()
    print(f"corpus chunks {len(corpus_df):,}", flush=True)
    queries = [make_query(r) for _, r in all_val.iterrows()]
    prompts = [str(r["prompt"]) for _, r in all_val.iterrows()]
    pools = tfidf_pool(queries, corpus_df, max(RERANK_POOL, RECALL_POOL)); del corpus_df; gc.collect()
    rq = prompts if RERANK_QUERY_MODE == "prompt" else queries
    pools = rerank_pools(rq, pools, rerank_dir)
    contexts = pools_to_context(pools, TOP_K)

    tok, mdl = load_qwen(qwen_dir)

    off = 0
    for tag, v in sets:
        n = len(v)
        seg_ctx = contexts[off:off+n]; seg_pool = pools[off:off+n]; off += n
        run_arm(tag, v.reset_index(drop=True), seg_ctx, seg_pool, tok, mdl)

    print(f"\n04_R1 DONE. NO SUBMIT. total wall {(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
