"""
Cycle 04 / 04_R0b — quant backend PROBE（1回で全部切り分ける・NO SUBMIT）

背景（[[report/04/04_01_reader]] 系 / 04_R0 ログ）: 04_R0 が gate-a で失敗。原因＝
  `ImportError: bitsandbytes 4-bit quantization requires bitsandbytes>=0.46.1`。Kaggle torch環境に
  bnb が無い/古く、internet OFF で pip 不可。→ advisor 指針: 量子化方式の切替(AWQ/GPTQ)も依存問題を
  回避しない（autoawq/auto-gptq も同様に欠落しうる）。本命＝**bnb wheel を dataset 経由で offline install**
  （R0/R1 のコード変更ゼロ）。

この probe が 1 push で答える（fallback ladder 内蔵）:
  STEP1: 環境（torch / cuda / python / 既存 bnb の有無・バージョン）を表示
  STEP2: /kaggle/input 配下の *.whl を列挙し、bitsandbytes wheel を --no-index --no-deps で install
  STEP3: import bitsandbytes（CUDA setup が通るか＝.so がこの driver でロードできるか）
  STEP4: Qwen2.5-7B-Instruct を 4bit(nf4) で 3 問ロード→per-option 尤度 + answerable が出るか
  STEP5（bnb 失敗時）: 7B-AWQ + autoawq wheel を試す
  → どの backend が「この T4 上で offline ロードできるか」を実機で確定し、R1 の構成を決める。
NO SUBMIT。Kaggle T4 ~5-10分想定。
Author: Claude Code (with kuru-bushi)
"""
from __future__ import annotations

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import glob, subprocess, sys, time
import numpy as np

OPTIONS = ["A", "B", "C", "D", "E"]


def sh(cmd):
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    out = (r.stdout or "") + (r.stderr or "")
    print(out[:4000], flush=True)
    return r.returncode, out


def step1_env():
    print("\n========== STEP1: ENV ==========", flush=True)
    import torch
    print(f"python={sys.version.split()[0]} torch={torch.__version__} "
          f"cuda={torch.version.cuda} cuda_avail={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)} "
              f"mem={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB", flush=True)
    print("--- pip show bitsandbytes (既存の有無・version) ---", flush=True)
    sh("pip show bitsandbytes 2>&1 | head -5")
    print("--- transformers / accelerate ---", flush=True)
    sh("pip show transformers accelerate 2>&1 | grep -E '^(Name|Version)'")


def list_wheels():
    whls = glob.glob("/kaggle/input/**/*.whl", recursive=True)
    print(f"\n--- {len(whls)} wheels under /kaggle/input ---", flush=True)
    for w in whls:
        print(f"  {w}", flush=True)
    return whls


def step2_install_bnb(whls):
    print("\n========== STEP2: INSTALL bitsandbytes (offline) ==========", flush=True)
    cands = sorted([w for w in whls if "bitsandbytes" in os.path.basename(w).lower()],
                   reverse=True)  # 新しいバージョン優先（名前降順の近似）
    print(f"bnb wheel candidates: {cands}", flush=True)
    for w in cands:
        rc, out = sh(f"pip install --no-index --no-deps '{w}' 2>&1 | tail -8")
        if rc == 0 and "Successfully installed" in out or "already satisfied" in out:
            print(f">>> installed from {w}", flush=True)
            return True
    # find-links 方式も試す（dir 指定）
    dirs = sorted({os.path.dirname(w) for w in cands})
    for d in dirs:
        rc, out = sh(f"pip install --no-index --no-deps --find-links '{d}' bitsandbytes 2>&1 | tail -8")
        if rc == 0:
            print(f">>> installed via find-links {d}", flush=True)
            return True
    return len(cands) > 0


def step3_import_bnb():
    print("\n========== STEP3: import bitsandbytes ==========", flush=True)
    try:
        import importlib
        import bitsandbytes as bnb
        importlib.reload(bnb)
        print(f"  bitsandbytes {bnb.__version__} imported OK", flush=True)
        return True
    except Exception as e:
        print(f"  bnb import FAIL: {type(e).__name__}: {e}", flush=True)
        return False


def _find_qwen_dir(kind="instruct"):
    import json
    for cfg in sorted(glob.glob("/kaggle/input/**/config.json", recursive=True)):
        d = os.path.dirname(cfg)
        has_w = glob.glob(f"{d}/*.safetensors") or glob.glob(f"{d}/model-*.safetensors")
        if not has_w:
            continue
        try:
            mt = json.load(open(cfg)).get("model_type", "")
        except Exception:
            mt = ""
        low = d.lower()
        if "qwen" in mt.lower() or "qwen" in low:
            is_awq = "awq" in low
            if (kind == "awq") == is_awq:
                print(f"  qwen[{kind}] dir: {d} (model_type={mt})", flush=True)
                return d
    return None


def _dummy_context(n=3600):
    return ("Photosynthesis converts light energy into chemical energy stored in glucose. "
            "The mitochondrion is the site of cellular respiration producing ATP. ") * (n // 140 + 1)


def _three_q():
    import pandas as pd
    hits = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    df = pd.read_csv(hits[0]).head(3) if hits else None
    return df


def step4_load_qwen_4bit():
    print("\n========== STEP4: load Qwen-7B 4bit + score 3 q ==========", flush=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    qdir = _find_qwen_dir("instruct")
    if not qdir:
        print("  no Qwen instruct dir found", flush=True); return False
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(qdir)
    t = time.time()
    try:
        mdl = AutoModelForCausalLM.from_pretrained(qdir, quantization_config=bnb,
                                                   device_map="auto", torch_dtype=torch.float16)
    except Exception as e:
        print(f"  4bit load FAIL: {type(e).__name__}: {e}", flush=True); return False
    mdl.eval()
    print(f"  Qwen 4bit loaded in {time.time()-t:.1f}s "
          f"mem={torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)
    df = _three_q(); ctx = _dummy_context()
    opt_ids = {l: _first_ids(tok, (l, " " + l)) for l in OPTIONS}
    yes_ids = _first_ids(tok, ("Yes", " Yes")); no_ids = _first_ids(tok, ("No", " No"))
    ok = True
    for j in range(len(df)):
        r = df.iloc[j]; opts = [str(r[o]) for o in OPTIONS]
        prompt = build_prompt(ctx, str(r["prompt"]), opts)
        sc = score_options(tok, mdl, prompt, opt_ids)
        ans = answerable_prob(tok, mdl, ctx, str(r["prompt"]), yes_ids, no_ids)
        fin = bool(np.isfinite(sc).all())
        print(f"  q{j}: logprob={np.round(sc,2)} pred={OPTIONS[int(np.argmax(sc))]} "
              f"finite={fin} answerable={ans:.3f}", flush=True)
        ok = ok and fin
    return ok


def _first_ids(tok, words):
    ids = set()
    for w in words:
        t = tok.encode(w, add_special_tokens=False)
        if t:
            ids.add(t[0])
    return ids


def build_prompt(context, question, options):
    opt_txt = "\n".join(f"{l}. {o}" for l, o in zip(OPTIONS, options))
    return ("You are a careful science exam solver. Use the context to choose the single best answer.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\n\nOptions:\n{opt_txt}\n\n"
            "Answer with the single letter (A, B, C, D, or E). Answer:")


def score_options(tok, mdl, prompt, opt_ids):
    import torch
    enc = tok(prompt, return_tensors="pt").to(mdl.device)
    with torch.no_grad():
        try:
            logits = mdl(**enc, logits_to_keep=1).logits[0, -1, :].float()
        except TypeError:
            logits = mdl(**enc, num_logits_to_keep=1).logits[0, -1, :].float()
    lp = torch.log_softmax(logits, dim=-1)
    return np.array([max(float(lp[i]) for i in opt_ids[l]) if opt_ids[l] else -1e9 for l in OPTIONS],
                    dtype=np.float32)


def answerable_prob(tok, mdl, context, question, yes_ids, no_ids):
    import torch
    p = ("Given ONLY the context below, can the question be answered confidently?\n\n"
         f"Context:\n{context}\n\nQuestion: {question}\n\nReply Yes or No. Answer:")
    enc = tok(p, return_tensors="pt").to(mdl.device)
    with torch.no_grad():
        try:
            logits = mdl(**enc, logits_to_keep=1).logits[0, -1, :].float()
        except TypeError:
            logits = mdl(**enc, num_logits_to_keep=1).logits[0, -1, :].float()
    lp = torch.log_softmax(logits, dim=-1)
    y = max(float(lp[i]) for i in yes_ids) if yes_ids else -1e9
    n = max(float(lp[i]) for i in no_ids) if no_ids else -1e9
    return float(np.exp(y) / (np.exp(y) + np.exp(n) + 1e-9))


def step5_awq_fallback():
    print("\n========== STEP5: AWQ fallback ==========", flush=True)
    whls = glob.glob("/kaggle/input/**/*.whl", recursive=True)
    awq_whls = [w for w in whls if "awq" in os.path.basename(w).lower()]
    print(f"  awq wheels: {awq_whls}", flush=True)
    for w in awq_whls:
        sh(f"pip install --no-index --no-deps '{w}' 2>&1 | tail -4")
    qdir = _find_qwen_dir("awq")
    if not qdir:
        print("  no Qwen-AWQ dir mounted (add dataset to test)", flush=True); return False
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(qdir)
        t = time.time()
        mdl = AutoModelForCausalLM.from_pretrained(qdir, device_map="auto", torch_dtype=torch.float16)
        mdl.eval()
        print(f"  AWQ loaded in {time.time()-t:.1f}s mem={torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)
        return True
    except Exception as e:
        print(f"  AWQ load FAIL: {type(e).__name__}: {e}", flush=True); return False


def main():
    t0 = time.time()
    print("=== 04_R0b QUANT BACKEND PROBE (NO SUBMIT) ===", flush=True)
    step1_env()
    whls = list_wheels()
    installed = step2_install_bnb(whls)
    bnb_ok = step3_import_bnb() if installed else False
    load_ok = False
    if bnb_ok:
        load_ok = step4_load_qwen_4bit()
    awq_ok = False
    if not load_ok:
        awq_ok = step5_awq_fallback()

    print("\n>>>>> PROBE VERDICT", flush=True)
    print(f"    bnb install/import : {installed}/{bnb_ok}", flush=True)
    print(f"    7B-4bit load+score : {load_ok}", flush=True)
    print(f"    AWQ fallback       : {awq_ok}", flush=True)
    if load_ok:
        print("    => R1 = bnb-4bit のまま GO（wheel dataset を R1 metadata に追加）", flush=True)
    elif awq_ok:
        print("    => R1 = 7B-AWQ に切替（autoawq wheel + AWQ model dir）", flush=True)
    else:
        print("    => 7B 系 offline ロード全滅 → 3B-fp16 last resort or Qwen 断念を要判断", flush=True)
    print(f"\nPROBE DONE. NO SUBMIT. wall {(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
