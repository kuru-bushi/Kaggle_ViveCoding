"""Local wiring smoke test for 02_rag_ensemble (NOT for submission).

Exercises the full chain on a tiny synthetic corpus + 5 test rows + local DeBERTa
weights reused 3x. Proves: TF-IDF retrieve -> context -> tokenize(context+prompt) ->
1 train step per model -> infer -> mean+max -> submission.csv. Says nothing about MAP@3.

Run: SMOKE=1 ~/.local/bin/uv run python kaggle/02_rag_ensemble/_smoke_local.py
"""
from __future__ import annotations

import os
import sys

os.environ["SMOKE"] = "1"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import importlib.util
import pandas as pd

ROOT = "/mnt/c/Users/USER/Documents/DevClaude/Kaggle_ViveCoding"
WEIGHTS = f"{ROOT}/data/tmp/deberta_v3_large"   # local microsoft/deberta-v3-large weights

spec = importlib.util.spec_from_file_location("rag", f"{ROOT}/kaggle/02_rag_ensemble/02_rag_ensemble.py")
rag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rag)

# Tiny config so it finishes in well under a minute.
rag.EPOCHS = 1
rag.TOP_K = 3
rag.MAX_LEN_TRAIN = 256
rag.MAX_LEN_INFER = 256

# --- monkeypatch input discovery to local paths ---
rag._debug_inputs = lambda: print("[smoke] skip input tree", flush=True)
rag._find_all_model_dirs = lambda root="/kaggle/input": [WEIGHTS, WEIGHTS, WEIGHTS]
rag._find_one = lambda *names, root="/kaggle/input": (
    f"{ROOT}/data/train/train.csv" if "train.csv" in names else f"{ROOT}/data/test/test.csv"
)

# Synthetic 200-row corpus instead of the real 270K arrow dataset.
def _fake_corpus(corpus_dir):
    import numpy as np
    rng = np.random.RandomState(0)
    words = ["physics", "energy", "galaxy", "newton", "gravity", "mass", "matter",
             "dark", "velocity", "cluster", "dynamics", "baryonic", "neutrino", "axion"]
    rows = []
    for i in range(200):
        txt = " ".join(rng.choice(words, size=20))
        rows.append({"title": f"t{i}", "section": "s", "text": txt})
    df = pd.DataFrame(rows)
    df["search_text"] = df["title"] + ". " + df["section"] + ". " + df["text"]
    return df

rag.load_corpus = _fake_corpus
rag._find_corpus_dir = lambda root="/kaggle/input": "fake"

# submission.csv lands in cwd's /kaggle/working — redirect to local tmp.
import types
_orig_main = rag.main

def main_local():
    os.makedirs("/tmp/kaggle_working", exist_ok=True)
    # patch the hardcoded output path by string replace via a wrapper
    import builtins
    real_to_csv = pd.DataFrame.to_csv
    def patched_to_csv(self, path_or_buf=None, *a, **k):
        if isinstance(path_or_buf, str) and path_or_buf.startswith("/kaggle/working"):
            path_or_buf = path_or_buf.replace("/kaggle/working", "/tmp/kaggle_working")
        return real_to_csv(self, path_or_buf, *a, **k)
    pd.DataFrame.to_csv = patched_to_csv
    # also redirect Trainer output_dir
    orig_args = rag.make_training_args
    rag.make_training_args = lambda od: orig_args(od.replace("/kaggle/working", "/tmp/kaggle_working"))
    try:
        _orig_main()
    finally:
        pd.DataFrame.to_csv = real_to_csv

main_local()
print("\n[smoke] OK — submission written to /tmp/kaggle_working/submission.csv")
