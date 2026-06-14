# kaggle/ — Kaggle Notebook (Submit 用コード)

**Kaggle Code Competition への提出向け Notebook** を置くディレクトリ。ローカル学習スクリプト (`NN_train_pred.py`) とは別物として扱う。

## レイアウト

```
kaggle/
  NN_<purpose>.py             ← Notebook 本体（または .ipynb）
  kernel-metadata.json        ← Kaggle CLI 用 metadata
  m2_openassistant/           ← 派生 Notebook はサブディレクトリで分ける
    01_v1_m2_openassistant.py
    kernel-metadata.json
  m3_deepset/
    ...
```

## Submit 用コードの規約

| 項目 | 内容 |
|---|---|
| Checkpoint 保存 | **付けない** (Notebook は 1 ラン完結、scoring は fresh re-run なので checkpoint 不要) |
| `--resume` | 不要 |
| Model weights | 既存の **public Kaggle Dataset を input にマウント** して読込（internet OFF 制約下で動作するように）。Notebook 内 DL は避ける |
| 実行時間 | **最短設計**を優先。Kaggle 9h GPU 制限内に余裕を持って収める |
| 命名 | `kaggle/NN_<purpose>.py` (例: `kaggle/01_v1_baseline.py`) |
| metadata | 同フォルダに `kernel-metadata.json` を配置、`kaggle kernels push` で submit |
| Visibility | デフォルト **private** |
| Output | `/kaggle/working/submission.csv` |
| 単一 GPU | `os.environ["CUDA_VISIBLE_DEVICES"] = "0"` を **torch import 前に**設定（DataParallel のメモリ二重消費を防ぐ） |

> ローカル学習でモデルが完成したら、その重みを Kaggle Dataset 化して Notebook で読み込む構成 (inference-only Notebook) も可。Cycle 02 以降で検討。

## Kaggle Notebook で選択可能な GPU

| GPU | `machine_shape` 値 | VRAM | Compute Cap. | bf16 | 強い場面 |
|---|---|---|---|---|---|
| **NVIDIA T4 x2** | `NvidiaTeslaT4` | 16GB × 2 = 32GB | sm_75 (Turing) | ❌ | Inference, 中-小 model (fp16), 並列推論、デフォルト推奨 |
| **NVIDIA P100** | `NvidiaTeslaP100` | 16GB × 1 (HBM2) | sm_60 (Pascal) | ❌ | 大バッチ・vision 中心。**ただし最新 PyTorch (sm_70+) と非互換で SDK_no_kernel_image エラー多発、現実的には避ける** |
| **TPU v3-8** | `Tpu1VmV38` | 128GB HBM | — | ✅ | TPU 最適化済 (Flax/JAX or torch_xla) フレームワーク使用時のみ |

### 選定基準

1. **デフォルトで `NvidiaTeslaT4` を選ぶ** — sm_75 で最新 PyTorch とほぼ全互換、2 GPU で並列処理も可能
2. P100 はメモリ帯域 (HBM2) が魅力だが **2024 年以降の PyTorch wheel が sm_60 を切り捨てた** ため、in-notebook で `torch` を使う場合は P100 を避ける (TF/JAX 等なら別途検討)
3. fp16 を使うなら T4 (TensorCore 利用可)。bf16 が欲しい場合は A100 が必要だが Kaggle にはない → fp16 で代用
4. TPU は xla 等への移植コストが高く、ピンポイントに最適化された Notebook 以外では使われない

→ **本プロジェクト Cycle 01-N は `NvidiaTeslaT4` 固定**。

## Submit の手順

Kaggle Code Competition では **kernel 経由必須**（CSV 直接 upload は 400 Bad Request）。

```bash
# 1. kernel push
~/.local/bin/uv run kaggle kernels push -p kaggle/<dir>/

# 2. 完了確認
~/.local/bin/uv run kaggle kernels status <user>/<kernel-id>

# 3. competition へ submit
~/.local/bin/uv run kaggle competitions submit \
  -c kaggle-llm-science-exam \
  -k <user>/<kernel-id> \
  -v <version-num> \
  -f submission.csv \
  -m "submission message"
```

- `-k`: kernel ID
- `-v`: kernel version (push のたびに 1, 2, ... と増える)
- `-f`: **kernel output 内の filename**（ローカルパスではない）

提出後の history は `~/.local/bin/uv run kaggle competitions submissions -c kaggle-llm-science-exam`。

## 提出物のスナップショット保存

実際に Kaggle に提出した Notebook + `kernel-metadata.json` は **書き換えない形で** [`submit/NN_<purpose>/`](../submit/) に保管する。詳細は [`submit/README.md`](../submit/README.md)。

## 実行中 kernel の中断と GPU 時間の節約

**概要**: ① `kaggle kernels push` で走らせた batch run（Kaggle 上で学習・推論する run）が**長すぎる・終わらない・submit できない見込み**のとき、途中で止めて GPU 時間を節約したい。② しかし **Kaggle CLI に stop/cancel コマンドは無い**（`kernels` のサブコマンドは `list/files/get/init/push/pull/output/status/logs/update/delete` のみ — 実機確認 2026-06-11）。③ 中断は **Web UI 経由**か **同一 kernel への再 push** で行う。本節はその手順と判断基準をまとめる。

### 用語・前提

- **batch run**: `kaggle kernels push` で起動する非対話実行（"Save & Run All" 相当）。最後まで走るか実行上限で打ち切られる。idle timeout は無い。
- **interactive session**: Web エディタを開いている対話セッション。**60 分の idle timeout** があり、手動で閉じれば最大 60 分の GPU を節約できる（本プロジェクトは push 主体なので主対象は batch run）。
- **GPU quota**: 週 **30 時間**（T4/P100 合算）。**毎週土曜 00:00 UTC リセット**。残量と同時セッションの管理は **Kaggle の account / Settings の GPU 使用状況ページ**で行う（CLI では残量照会不可）。
- **同時 GPU セッション上限 = 2 本**（実機確認: 3 本目の push は `Kernel push error: Maximum batch GPU session count of 2 reached.` で弾かれる）。→ **「次々 push」は最大 2 本並列**。3 本目以降は走行中の 1 本が終わってから push する。
- **batch run の実行上限**: 公称 ~9h（GPU セッション）。本プロジェクト実測では **623 分(≈10.4h) / 707 分(≈11.8h) の run が「正常完了」と記録されず submit が 400 で弾かれた**（[`report/03/03_03_embedder.md`](../report/03/03_03_embedder.md)）。→ **6h 超は黄信号・9h 超〜12h 付近は提出不可クリフ**（CLAUDE.md §4-2）。

### 中断手段（GPU を止める 3 つの方法）

| # | 方法 | 操作 | GPU 解放 | 副作用 / 注意 |
|---|---|---|---|---|
| **1（推奨）** | **Web UI から Stop** | Kaggle の **Notebooks 一覧（Your Work › Code）** または **account の GPU 使用状況ページ**で該当 run の **Stop / Cancel** を押す。Notebook 内の "Stop Session" ボタンが効かない場合は一覧ページ側の停止を使う | ✅ 確実に即解放 | CLI 不可（Web UI 必須）。最も安全 |
| **2** | **同一 kernel id へ"軽量版"を再 push** | `kaggle kernels push` を**現行 run と同じ kernel id** で実行 → 走行中の batch run が**新 version に置き換わって停止**する。新コードを `print()` だけ等の即終了内容にしておくと GPU をすぐ手放せる | △ 旧 run は止まるが新 run も僅かに GPU を使う | CLI だけで完結。完全に止めたいなら #1 |
| **3（非推奨）** | **`kaggle kernels delete`** | `kaggle kernels delete <user>/<kernel-id>` で kernel 定義ごと削除 → 走行中 run も停止 | ✅ 止まる | **kernel の過去 version / output も消える**ため乱暴。常用しない |

### いつ中断するか（判断フロー）

1. `kaggle kernels status <user>/<kernel-id>` で監視（`RUNNING` / `COMPLETE` / `ERROR`）。`logs` で進捗 wall を確認。
2. **重い処理を含む run が 6h を超えて RUNNING** → 提出不可クリフ手前。**その run が LB 本命でなければ #1 で中断**して GPU を別の本命に回す。本命なら 9h を超える前に「間に合うか」を logs の進捗から見積もる。
3. **そもそも長時間化を避ける（予防が最善）**: dense 埋め込みで 2.1M コーパスを in-kernel encode する等の重処理は、**事前計算 → Kaggle Dataset 化 → 提出 kernel は index ロードのみ**にして短時間完了させる（CLAUDE.md §4-2 / task_board の鉄則）。
4. 中断した run は **submit せずスキップ**し、report に「中断（実行時間超過のため GPU 節約）」と明記して次へ進む。

### よくある別案との違い

- `!pkill jupyter` を Notebook 内で実行して kernel を殺す手も知られるが、**batch run には使えない**（対話セッション向け）。batch run の中断は #1〜#3 を使う。
- submit の 1 日枠（5/日）は中断では消費されない。中断で節約するのは **GPU 週 30h** の方。push 回数と submit 回数は別資源（§4-0）。

> 参照: [Kaggle: stop a kernel via command line?](https://www.kaggle.com/general/109874) / [Efficient GPU Usage Tips](https://www.kaggle.com/docs/efficient-gpu-usage) / [Weekly GPU quota reset](https://www.kaggle.com/product-feedback/127380)
