"""Local wiring smoke for 02_days_cascade (NOT submission). Target: <3 min.

Reuses local deberta weights for all 3 roles, synthetic 200-row corpus, 8 train / 5 test,
1 epoch. Proves: retrieve top-20 -> 4 TTA views -> train 3 roles -> 11-slot predict ->
4-stage cascade blend -> submission.csv. Says nothing about MAP@3.

Run: ~/.local/bin/uv run python kaggle/02_days_cascade/_smoke_local.py
"""
from __future__ import annotations

import os
os.environ["SMOKE"] = "1"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import importlib.util
import pandas as pd

ROOT = "/mnt/c/Users/USER/Documents/DevClaude/Kaggle_ViveCoding"
WEIGHTS = f"{ROOT}/data/tmp/deberta_v3_large"

spec = importlib.util.spec_from_file_location("casc", f"{ROOT}/kaggle/02_days_cascade/02_days_cascade.py")
casc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(casc)

casc.EPOCHS = 1
casc.RETRIEVE_N = 20
casc.MAX_LEN_TRAIN = 256
casc.MAX_LEN_INFER = 256

casc._debug_inputs = lambda: print("[smoke] skip tree", flush=True)
casc._find_model_dirs_by_role = lambda root="/kaggle/input": {"m1": WEIGHTS, "m2": WEIGHTS, "m3": WEIGHTS}
casc._find_one = lambda *names, root="/kaggle/input": (
    f"{ROOT}/data/train/train.csv" if "train.csv" in names else f"{ROOT}/data/test/test.csv"
)
casc._find_corpus_dir = lambda root="/kaggle/input": "fake"

def _fake_corpus(_):
    import numpy as np
    rng = np.random.RandomState(0)
    words = ["physics", "energy", "galaxy", "newton", "gravity", "mass", "matter",
             "dark", "velocity", "cluster", "dynamics", "baryonic", "neutrino", "mond"]
    rows = [{"title": f"t{i}", "section": "s", "text": " ".join(rng.choice(words, 20))}
            for i in range(200)]
    df = pd.DataFrame(rows)
    df["search_text"] = df["title"] + ". " + df["section"] + ". " + df["text"]
    return df
casc.load_corpus = _fake_corpus

# redirect /kaggle/working writes to local tmp
real_to_csv = pd.DataFrame.to_csv
def patched(self, path=None, *a, **k):
    if isinstance(path, str) and path.startswith("/kaggle/working"):
        path = path.replace("/kaggle/working", "/tmp/kaggle_working")
    return real_to_csv(self, path, *a, **k)
pd.DataFrame.to_csv = patched
_orig_args = casc.make_training_args
casc.make_training_args = lambda od: _orig_args(od.replace("/kaggle/working", "/tmp/kaggle_working"))
os.makedirs("/tmp/kaggle_working", exist_ok=True)

casc.main()
print("\n[smoke] OK -> /tmp/kaggle_working/submission.csv")
