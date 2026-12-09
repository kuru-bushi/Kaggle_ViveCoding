"""
Cycle 04 / 04_R0c — Qwen スコアリング法 PROBE（chat template バグ検証・NO SUBMIT）

背景（advisor 指摘）: 04_R1 で Qwen2.5-7B-Instruct が cdeotte acc=0.36/official 0.505 と不自然に低い。
  原因候補＝**chat template 未適用**。Instruct モデルは `apply_chat_template(add_generation_prompt=True)`
  （<|im_start|>...）で渡す前提なのに、04_R1 は raw 完了文字列＋"Answer:"直後 logprob を読んでいた
  ＝スコアリングが発火せず（id0 で distractor に p=0.70・gold が rank5 末尾＝知識不足でなく harness バグの兆候）。
  → 4-5h 再実行の前に **安価に切り分ける**。

この probe（official train 先頭 N_PROBE 問・gold 既知・03_04b retrieval 付き）で 3 法の acc を比較:
  A) raw prompt + 文字(A-E)次トークン logprob        = 04_R1 現行
  B) chat template + 文字(A-E)次トークン logprob      = 最小修正
  C) chat template + per-option 全文尤度（選択肢本文の平均 logprob・teacher forcing）= 計画intended
  決定的質問: B or C で acc が A から**大きく跳ねる**か？
    跳ねる → R2 判定はアーティファクト → R1 を修正して再実行
    跳ねない → Qwen は正しく promptしても m2 未満 → 撤退は妥当
NO SUBMIT。Kaggle T4 ~10-15分想定（retrieval + 60問×数forward）。
Author: Claude Code (with kuru-bushi)
"""
from __future__ import annotations

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gc, glob, json, subprocess, sys, time
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

OPTIONS = ["A", "B", "C", "D", "E"]
RERANK_POOL = 50; RERANK_QUERY_MODE = "prompt"; WORDS_PER_CHUNK_256 = 200
TOP_K = 20; MAX_CTX_CHARS = int(4000 * 3.6); TOK_CAP = 3072
RERANK_BATCH = 128; RERANK_MAXLEN = 512
N_PROBE = int(os.environ.get("N_PROBE", "60"))
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."


def _find_one(*names, root="/kaggle/input"):
    for nm in names:
        h = glob.glob(f"{root}/**/{nm}", recursive=True)
        if h:
            return h[0]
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
            if glob.glob(f"{d}/*.safetensors") or os.path.exists(f"{d}/pytorch_model.bin") or os.path.exists(f"{d}/model.safetensors"):
                cands.append(d)
    if not cands:
        raise FileNotFoundError("reranker dir")
    return sorted(cands, key=len)[0]


def _find_qwen_dir(root="/kaggle/input"):
    for cfg in sorted(glob.glob(f"{root}/**/config.json", recursive=True)):
        d = os.path.dirname(cfg)
        if not (glob.glob(f"{d}/*.safetensors") or glob.glob(f"{d}/model-*.safetensors")):
            continue
        try:
            mt = json.load(open(cfg)).get("model_type", "")
        except Exception:
            mt = ""
        if "qwen" in mt.lower() or "qwen" in d.lower():
            return d
    raise FileNotFoundError("Qwen dir")


def install_bnb():
    whls = sorted([w for w in glob.glob("/kaggle/input/**/*.whl", recursive=True)
                   if "bitsandbytes" in os.path.basename(w).lower()], reverse=True)
    for w in whls:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", w],
                           capture_output=True, text=True)
        if r.returncode == 0:
            import bitsandbytes as bnb
            print(f"  bitsandbytes {bnb.__version__} ready", flush=True); return
    raise RuntimeError("no bnb wheel")


def load_corpus(corpus_dir):
    from datasets import load_from_disk
    df = load_from_disk(corpus_dir).to_pandas()
    for c in ("title", "section", "text"):
        if c not in df.columns:
            df[c] = ""
    return df


def rechunk(df):
    T, S, X = df["title"].fillna("").tolist(), df["section"].fillna("").tolist(), df["text"].fillna("").tolist()
    ot, os_ = [], []
    for ttl, sec, txt in zip(T, S, X):
        if not txt:
            continue
        pre = f"{ttl}. {sec}. "; words = txt.split()
        for i in range(0, len(words), WORDS_PER_CHUNK_256):
            p = " ".join(words[i:i+WORDS_PER_CHUNK_256]); ot.append(p); os_.append(pre + p)
    return pd.DataFrame({"text": ot, "search_text": os_})


def make_query(r):
    return f"{r['prompt']} " + " ".join(str(r[o]) for o in OPTIONS)


def tfidf_pool(queries, corpus_df, pool):
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=2_000_000)
    cmat = vec.fit_transform(corpus_df["search_text"].tolist())
    texts = corpus_df["text"].tolist(); pools = []
    for s in range(0, len(queries), 250):
        qm = vec.transform(queries[s:s+250]); sims = csr_matrix(qm @ cmat.T)
        for i in range(qm.shape[0]):
            row = sims.getrow(i)
            pools.append([texts[j] for j in row.indices[np.argsort(-row.data)[:pool]]] if row.nnz else [])
        del qm, sims; gc.collect()
    return pools


def rerank(queries, pools, model_dir):
    dev = "cuda"; tok = AutoTokenizer.from_pretrained(model_dir)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_dir).eval().to(dev).half()
    qs, ps, owner = [], [], []
    for qi, (q, cand) in enumerate(zip(queries, pools)):
        for c in cand:
            qs.append(q); ps.append(c); owner.append(qi)
    scores = np.zeros(len(qs), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(qs), RERANK_BATCH):
            enc = tok(qs[s:s+RERANK_BATCH], ps[s:s+RERANK_BATCH], padding=True, truncation=True,
                      max_length=RERANK_MAXLEN, return_tensors="pt").to(dev)
            scores[s:s+enc["input_ids"].shape[0]] = mdl(**enc).logits.view(-1).float().cpu().numpy()
    out = [[] for _ in pools]; buf = {}
    for idx, qi in enumerate(owner):
        buf.setdefault(qi, []).append((scores[idx], ps[idx]))
    for qi in range(len(pools)):
        out[qi] = [c for _, c in sorted(buf.get(qi, []), key=lambda x: -x[0])]
    del mdl, tok; gc.collect(); torch.cuda.empty_cache()
    return out


def user_content(context, question, options):
    opt_txt = "\n".join(f"{l}. {o}" for l, o in zip(OPTIONS, options))
    return ("You are a careful science exam solver. Use the context to choose the single best answer.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\n\nOptions:\n{opt_txt}\n\n"
            "Answer with the single letter (A, B, C, D, or E).")


def raw_prompt(context, question, options):
    return user_content(context, question, options) + " Answer:"


def chat_prompt(tok, context, question, options):
    msgs = [{"role": "user", "content": user_content(context, question, options)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _first_ids(tok, words):
    ids = set()
    for w in words:
        t = tok.encode(w, add_special_tokens=False)
        if t:
            ids.add(t[0])
    return ids


@torch.no_grad()
def letter_logprob(tok, mdl, prompt_str, opt_ids):
    enc = tok(prompt_str, return_tensors="pt", truncation=True, max_length=TOK_CAP).to(mdl.device)
    try:
        lg = mdl(**enc, logits_to_keep=1).logits[0, -1, :].float()
    except TypeError:
        lg = mdl(**enc).logits[0, -1, :].float()
    lp = torch.log_softmax(lg, dim=-1)
    return np.array([max(float(lp[i]) for i in opt_ids[l]) if opt_ids[l] else -1e9 for l in OPTIONS])


@torch.no_grad()
def option_likelihood(tok, mdl, context, question, options):
    """chat template + 各選択肢の本文尤度（teacher forcing・平均 logprob）。"""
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
        # ans_ids[k] は位置 len(pre_ids)-1+k の予測
        tot = 0.0; start = len(pre_ids) - 1
        for k, tid in enumerate(ans_ids.tolist()):
            tot += float(lp[start + k, tid])
        scores.append(tot / max(1, len(ans_ids)))
    return np.array(scores)


def acc_of(preds, gold_idx):
    return float(np.mean([int(p == g) for p, g in zip(preds, gold_idx)]))


def main():
    t0 = time.time()
    print(f"=== 04_R0c CHAT-TEMPLATE PROBE (N_PROBE={N_PROBE}, NO SUBMIT) ===", flush=True)
    corpus_dir = _find_corpus_dir(); rerank_dir = _find_reranker_dir(); qwen_dir = _find_qwen_dir()
    train = pd.read_csv(_find_one("train.csv")).head(N_PROBE).reset_index(drop=True)
    gold = [OPTIONS.index(a) for a in train["answer"]]
    corpus_df = rechunk(load_corpus(corpus_dir))
    print(f"corpus {len(corpus_df):,}", flush=True)
    queries = [make_query(r) for _, r in train.iterrows()]
    prompts = [str(r["prompt"]) for _, r in train.iterrows()]
    pools = tfidf_pool(queries, corpus_df, RERANK_POOL); del corpus_df; gc.collect()
    pools = rerank(prompts if RERANK_QUERY_MODE == "prompt" else queries, pools, rerank_dir)
    contexts = [" ".join(p[:TOP_K])[:MAX_CTX_CHARS] if p else "" for p in pools]

    install_bnb()
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(qwen_dir)
    mdl = AutoModelForCausalLM.from_pretrained(qwen_dir, quantization_config=bnb,
                                               device_map="auto", torch_dtype=torch.float16).eval()
    print(f"Qwen loaded ({time.time()-t0:.0f}s). has_chat_template={tok.chat_template is not None}", flush=True)
    opt_ids = {l: _first_ids(tok, (l, " " + l)) for l in OPTIONS}

    pA, pB, pC = [], [], []
    for j in range(len(train)):
        r = train.iloc[j]; opts = [str(r[o]) for o in OPTIONS]; ctx = contexts[j]
        sA = letter_logprob(tok, mdl, raw_prompt(ctx, str(r["prompt"]), opts), opt_ids)
        sB = letter_logprob(tok, mdl, chat_prompt(tok, ctx, str(r["prompt"]), opts), opt_ids)
        sC = option_likelihood(tok, mdl, ctx, str(r["prompt"]), opts)
        pA.append(int(np.argmax(sA))); pB.append(int(np.argmax(sB))); pC.append(int(np.argmax(sC)))
        if j < 3:
            print(f"  q{j} gold={OPTIONS[gold[j]]} | A:{OPTIONS[pA[-1]]} B:{OPTIONS[pB[-1]]} C:{OPTIONS[pC[-1]]}", flush=True)
        if j and j % 20 == 0:
            torch.cuda.empty_cache()
            print(f"  {j}/{len(train)}", flush=True)

    aA, aB, aC = acc_of(pA, gold), acc_of(pB, gold), acc_of(pC, gold)
    print("\n>>>>> PROBE VERDICT (acc, N={})".format(len(train)), flush=True)
    print(f"    A) raw + letter      (=04_R1現行) : {aA:.4f}", flush=True)
    print(f"    B) chat + letter     (最小修正)   : {aB:.4f}", flush=True)
    print(f"    C) chat + optlik     (intended)   : {aC:.4f}", flush=True)
    jump = max(aB, aC) - aA
    print(f"    => 跳ね幅 max(B,C)-A = {jump:+.4f}", flush=True)
    if jump >= 0.10:
        print("    => CHAT TEMPLATE バグ確定。R1 を chat/optlik で再実行（R2 判定は無効）。", flush=True)
    else:
        print("    => 跳ねず。Qwen は正しくpromptしても弱い→撤退は妥当。", flush=True)
    print(f"\nPROBE DONE. NO SUBMIT. wall {(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
