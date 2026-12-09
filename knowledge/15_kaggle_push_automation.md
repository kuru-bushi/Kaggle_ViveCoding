# 15. Kaggle kernels push 自動化 (`scripts/kaggle_run.py`)

## 概要

- `kaggle kernels push` → 完了までの status 監視 → output/ログ取得 を 1 コマンドに自動化
- 複数カーネルの並列 push・並列監視に対応（Kaggle は複数 Notebook を同時実行できる）
- output は `data/tmp/runs/<kernel_dir名>/` に保存、ログ末尾 15 行とエラー様の行を要約表示
- 終了コード: 全 complete なら 0、error/timeout を含むと 1（CI・自動化から判定可能）

## 使い方（プロジェクトルートから）

```bash
# push → 完了待ち → output 取得（フルサイクル）
~/.local/bin/uv run python scripts/kaggle_run.py kaggle/04_R1_qwen_long

# 複数を並列実行（全完了を待つ。完了したものから順次 output 取得）
~/.local/bin/uv run python scripts/kaggle_run.py kaggle/03_06_topk2 kaggle/03_06_topk3

# push のみ（監視しない。後で --status / --output で回収）
~/.local/bin/uv run python scripts/kaggle_run.py kaggle/04_R1_qwen_long --no-wait

# 状態確認のみ / output 回収のみ
~/.local/bin/uv run python scripts/kaggle_run.py kaggle/04_R1_qwen_long --status
~/.local/bin/uv run python scripts/kaggle_run.py kaggle/04_R1_qwen_long --output
```

## オプション

| オプション | 既定 | 説明 |
|---|---|---|
| `--no-wait` | off | push だけして終了 |
| `--status` | off | push せず状態表示のみ |
| `--output` | off | push せず output 取得 + ログ要約のみ |
| `--poll N` | 60 | 監視ポーリング間隔（秒） |
| `--timeout H` | 12 | 監視の最大待ち時間（時間） |

## 実装メモ / 落とし穴

- kernel ID は各ディレクトリの `kernel-metadata.json` の `id` から読む（引数はディレクトリだけでよい）
- `kaggle kernels status` の出力は CLI バージョンで `"complete"` と
  `"KernelWorkerStatus.COMPLETE"` の 2 形式がある → スクリプト内で小文字に正規化済み
- Kaggle の `.log` は JSON 配列形式（`[{"data": "..."}]`）の場合がある → 両対応でパース
- 終端状態は `complete` / `error` / `cancelacknowledged`。それ以外（queued / running）は継続監視
- push 直後は数十秒 queued のまま。`--poll` を短くしすぎない（API レート節約）
- **提出（competitions submit）は従来どおり `scripts/submit.py`**（1 日 1 回ガード付き、
  `knowledge/11_kaggle_submission.md` 参照）。本スクリプトは kernels の実行までを担当

## 典型ワークフロー

```bash
# 1. カーネル実行（学習・推論は Kaggle T4 上）
~/.local/bin/uv run python scripts/kaggle_run.py kaggle/NN_experiment

# 2. 結果確認（ログ要約は自動表示。submission.csv は data/tmp/runs/NN_experiment/）

# 3. 提出する場合
cp data/tmp/runs/NN_experiment/submission.csv .
~/.local/bin/uv run python scripts/submit.py --message "NN experiment ..."
```
