# scripts/ — 補助スクリプト

セットアップ・データ取得・提出 etc. を補助する shell / python スクリプト群。

## ファイル一覧

| ファイル | 用途 |
|---|---|
| `setup_kaggle.sh` | `.env` の `KAGGLE_USERNAME` / `KAGGLE_KEY` を `~/.kaggle/kaggle.json` に配置し、Kaggle CLI を使えるようにする |
| `download_data.sh` | Kaggle 公式 train / test データを `data/{train,test}/` に取得 |
| `submit.py` | competition への submit（1 日 1 回ガード + 24h ガード付き）。Kaggle Code Comp 用には kernel-based submit (`-k -v -f`) を推奨 |
| `prefetch_hf_model.py` | HuggingFace から model weights を事前ダウンロード（`hf_transfer` で高速化）。WSL2 環境で NAT 経由の素 curl が遅い場合の対策 |

## 認証

初回のみ:
```bash
cp .env.example .env
# .env に KAGGLE_USERNAME / KAGGLE_KEY を記入
bash scripts/setup_kaggle.sh
```

API トークンは <https://www.kaggle.com/settings> → "Create New Token" から取得。

## データ取得

```bash
bash scripts/download_data.sh
```

## 提出

### Late Submission (CSV 直接 upload) — 通常 Code Comp では使えない

```bash
uv run python scripts/submit.py --message "01 baseline ..."
```

- `submit.py` は `data/tmp/last_submission.txt` で **24h ガード**（1 日 1 回まで）
- `--force` で bypass
- **Code Competition では CSV 直接 upload が 400 で弾かれる**ため、本コンペでは kernel-based submit を使う（[`../kaggle/README.md`](../kaggle/README.md) 参照）

### Code Competition (kernel-based) — 本コンペで使う形式

```bash
~/.local/bin/uv run kaggle competitions submit \
  -c kaggle-llm-science-exam \
  -k <user>/<kernel-id> \
  -v <version> \
  -f submission.csv \
  -m "submission message"
```

## HF / モデル重みの事前 DL（最速手順・`CLAUDE.md §6` の本体）

WSL2 では多くの DL 経路が rate limit / NAT で 1–4 MB/s に張り付く。実測で **最速かつ最安定は `prefetch_hf_model.py`（`snapshot_download` + Xet / hf_transfer + 並列 workers + safetensors 優先）** 一択:

```bash
~/.local/bin/uv run python scripts/prefetch_hf_model.py \
    --repo <hf-user>/<model-name> \
    --dest data/tmp/<model-name> \
    --workers 8
```

- `--workers 8` で並列ファイル取得、Xet / hf_transfer で 1 ファイル内チャンク並列も同時に効く
- safetensors を優先取得。`.safetensors` が無いリポは自動で `.bin` にフォールバック
- 既に dest にウェイトがあれば skip。`--force` で再 DL
- `HF_XET_HIGH_PERFORMANCE=1` / `HF_HUB_ENABLE_HF_TRANSFER=1` はスクリプトが setdefault（ユーザー設定不要）
- **Kaggle Dataset / コンペデータ**: `kaggle datasets download -d <ref> -p <dest> --unzip` または `kaggle competitions download -c <comp> -p <dest>`
- **やってはいけない**: 単発 `curl`/`wget` で巨大 weight（遅く resume 無し）、Windows 側 `curl.exe` 経由（`/mnt/c/` 越し write が overhead）
- 高頻度に必要なら `.env` の `HF_TOKEN` を置く（rate-limit 解除、スクリプトが自動使用）
