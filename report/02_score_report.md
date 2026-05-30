# Cycle 02 — Score Report (created: 2026-05-30)

> ⚠️ **進行中**: Kaggle Notebook 実行待ち。スコア欄（val MAP@3 / Public / Private）は**実行完了後に追記**する。
> 本ファイルは現時点で「実験設計 + 進行状況」を記録した雛形。数値が揃ったら R1–R5 規約（`knowledge/README.md`）に沿って本文を埋める。

## 実験 ID
`02_rag_tfidf_ensemble`（案② f1 = TF-IDF retrieval + m1/m2/m3 mean+max。案③ g1 = m2-with-context を同ログから参照）

## モデル / パイプライン

```mermaid
flowchart LR
  CORP[mbanaei/all-paraphs-parsed-expanded<br/>270K STEM 段落<br/>cols: title/section/text] --> TFIDF[TF-IDF fit<br/>1-2gram, stopwords=en]
  TR[train.csv 200 + test.csv 200] --> Q[query = prompt + 5択]
  Q --> TFIDF
  TFIDF --> TOPK[top-5 段落 retrieve]
  TOPK --> CTX[context 連結 max1800字<br/>★train/test 両方に付与]
  CTX --> M1[m1 microsoft deberta-v3-large]
  CTX --> M2[m2 OpenAssistant reward]
  CTX --> M3[m3 deepset squad2]
  M1 --> ENS[mean + max blending]
  M2 --> ENS
  M3 --> ENS
  ENS --> SUB[submission.csv top-3]
```

- 入力: `text_a = "{context} {prompt}"`, `text_b = 各選択肢`（5 並列 → MCQ ロジット）
- **context を学習時にも注入**（train-test consistency、`knowledge/search/04` 原則4）。これが Cycle 01（closed-book）との本質的差分。

## ハイパーパラメータ（Cycle 01 との差分を太字）

| 項目 | 値 | Cycle 01 |
|---|---|---|
| Backbone | m1/m2/m3（3 DeBERTa-v3-large、Cycle 01 と同一重み） | 同左 |
| retrieval | **TF-IDF (1-2gram) on 270K STEM corpus, top-5** | **無し（closed-book）** |
| context 注入 | **train & infer 両方、max 1800字** | **無し** |
| max_length (train/infer) | **512 / 512** | 256 / 384 |
| gradient_checkpointing | **on**（512 len を 16GB に収める） | off |
| epochs / lr / batch / accum | 3 / 1e-5 / 2 / 8（据え置き） | 同左 |
| ensemble | mean + max（days 7th 構成、据え置き） | 同左 |
| 実行場所 | **Kaggle T4（kernel push）** | 同左 |

## スコア（実行完了後に追記）

### 案② f1: TF-IDF context + m1/m2/m3 mean+max

| 集約 | val MAP@3 (80/20, val=40) | Public LB | Private LB | submission ref |
|---|---|---|---|---|
| m1 alone (with context) | _TBD_ | — | — | — |
| m2 alone (with context) ← **案③ g1 参照** | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| m3 alone (with context) | _TBD_ | — | — | — |
| ensemble (mean) | _TBD_ | — | — | — |
| **ensemble (mean+max)** ← 提出 | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

### Cycle 01 比較（retrieval 純効果 Δ）

| 構成 | Public | Private | 出典 |
|---|---|---|---|
| Cycle 01 ens（closed-book, mean+max） | 0.684144 | 0.714858 | ref 53157358 |
| Cycle 02 ens（**+TF-IDF context**） | _TBD_ | _TBD_ | 本提出 |
| **retrieval Δ** | _TBD_ | _TBD_ | = 02 − 01 |

> closed-book 対照は Cycle 01 既存提出（ref 53157358）を流用。再学習不要（同一 3 モデル・同一 mean+max、差分は context 有無 + max_len のみ）。
> ⚠️ max_len 256→512 も同時に変わっているため、厳密には Δ = (retrieval + max_len拡大) の合算。純 retrieval 効果の分離は次サブ（同 max_len で closed-book 再走）で必要なら測る。

## 進行状況ログ

| 時刻 (JST) | イベント |
|---|---|
| 2026-05-30 ~22:49 | ローカル配線 smoke 完走（0.8分、synthetic corpus・1step、出力形式 OK。スコアは見ない） |
| 2026-05-30 ~23:0x | `kaggle kernels push` version 1 成功 → Kaggle T4 で実行開始 |
| 実行中 | 3 モデル fine-tune（context付き, max_len512）+ retrieval。完了待ち |
| _TBD_ | kernel COMPLETE → val MAP@3 取得 → `competitions submit` |
| _TBD_ | Public LB 取得 → 本 report に追記 |

## スコア考察 (R1–R5)

> 実行完了・LB 取得後に `knowledge/README.md` の R1–R5 規約（具体例必須・Δ の解釈・仮説）に沿って記述する。
> 検証する主仮説: **H2（retrieval で固有名詞・数値設問の取りこぼしが改善するか）**。Cycle 01 R5 で立てた仮説の検証にあたる。

## 関連

- `knowledge/02/cycle02_6_cycle01_models_days_ensemble.md` — 案②（本提出の設計）
- `knowledge/02/cycle02_7_rag_improved.md` — 案③（retrieval 改善、g2 は次回）
- `knowledge/02/cycle02_5_days_faithful_replica.md` — 案①（11モデル、reference target）
- `report/01_score_report.md` — Cycle 01（closed-book、比較対照 ref 53157358）
- `kaggle/02_rag_ensemble/` — 提出 Notebook 本体 + kernel-metadata
