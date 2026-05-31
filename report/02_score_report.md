# Cycle 02 — Score Report (created: 2026-05-30, val 実数更新: 2026-05-31)

> Cycle 02 = days 7th place 構成を 01 の 3 モデル (m1/m2/m3) で再現した 3 提出ファイル。
> **val MAP@3 は Kaggle T4 実行ログの実測値**（`data/tmp/k02_{ens,m2,casc}`）。
> **Public/Private LB は submit 後に追記**（submit は自主 1/日の希少枠。本命を選んで提出）。
> 「なぜ精度が上がるか / RAG 評価」の考察は [[../knowledge/02/cycle02_9_why_rag_ensemble_works.md]]。

## 実験 ID
`02_rag_tfidf_*`（retrieval = TF-IDF on `mbanaei/all-paraphs-parsed-expanded` 270K STEM 段落）

## 3 提出ファイル

| # | dir | 構成 | retrieval | val MAP@3 |
|---|---|---|---|---|
| **f1** | `kaggle/02_rag_ensemble/` | m1/m2/m3 × context, mean+max | TF-IDF top-5 | **0.9333** |
| g1 | `kaggle/02_rag_m2_only/` | m2 単独 × context | TF-IDF top-5 | 0.9042 |
| 案① | `kaggle/02_days_cascade/` | 11 slot 4-stage cascade（記事忠実 weight） | TF-IDF top-20 + 4 TTA view | **0.8750** (v3, ゲート修正後) |

## パイプライン（f1）

```mermaid
flowchart LR
  CORP[270K STEM 段落] --> TFIDF[TF-IDF 1-2gram]
  TR[train/test prompt+5択] --> Q[query] --> TFIDF
  TFIDF --> TOPK[top-5] --> CTX[context 連結 max1800字<br/>★train/test 両方に注入]
  CTX --> M1[m1 microsoft] & M2[m2 OpenAssistant] & M3[m3 squad2]
  M1 & M2 & M3 --> ENS[mean+max] --> SUB[submission.csv]
```

## スコア（val 実測）

### closed-book (Cycle 01) → open-book (Cycle 02) のモデル別変化

| model | C01 closed val | C02 open val | Δ |
|---|---|---|---|
| m1 microsoft plain | 0.4042 | **0.8500** | **+0.4458** |
| m2 OpenAssistant reward | 0.7958 | 0.9042 | +0.1084 |
| m3 deepset squad2 | 0.6458 | 0.3208 | −0.3250 ⚠️(fp16 学習不安定) |
| **ensemble (mean+max)** | **0.7958** | **0.9333** | **+0.1375** |

### Public/Private LB（submit 後に追記）

| # | val | Public LB | Private LB | submission ref |
|---|---|---|---|---|
| f1 ensemble | 0.9333 | _TBD_ | _TBD_ | _TBD_ |
| g1 m2単独 | 0.9042 | _TBD_ | _TBD_ | _TBD_ |
| 案① cascade | 0.8750 | _TBD_ | _TBD_ | _TBD_ |
| (参照) C01 ens | 0.7958 | 0.684144 | 0.714858 | 53157358 |

### cascade v3 診断（ゲートbugfix後の per-slot val、ゲート不発の確定原因）

| slot | model/view | stage | weight | val MAP@3 |
|---|---|---|---|---|
| 1 (1st gate) | m1/A microsoft | 1st | 1.0 | **0.4125** ← 1st が最弱 |
| 2 (2nd gate) | m1/B microsoft | 2nd | 1.0 | 0.3375 |
| 5 | m3/A squad2 | 3rd | 0.5 | 0.9000 |
| 10 | m2/B OpenAssistant | 4th | 1.5 | 0.8750 |
| 11 | m3/A squad2 | 4th | 1.25 | 0.9000 |

- **ゲート不発の確定原因**: 1st stage が m1/A (microsoft, val 0.41, max softmax≈0.4) のため生 softmax > 0.95 を超える設問がゼロ → 全 40 問が 4th まで素通り → **cascade 0.8750 = flat 0.8750**。
- ゲート判定バグ（weighted blend で判定 → 生 softmax で判定）は v3 で**修正済み**。残る不発は実装バグではなく**記事忠実構成の構造的帰結**（1st に最弱モデルが来る weight 配分）。詳細 [[../knowledge/02/cycle02_9_why_rag_ensemble_works.md]] §5。
- なお v3 run では m3(squad2) が正常学習（val 0.90）。fp16 grad_norm=inf は run ごとにランダムに発生する不安定性（f1 run では m3 が 0.32 に崩れていた）。

## スコア考察 (R1–R5)

### R1. ベースラインスコア
- f1 ensemble val MAP@3 = **0.9333**（公式 train.csv 200 行を 80/20 split, val=40, SEED=42, 3 モデル共通分割）。
- 同分布信号 = 公式 train 由来 40 行 hold-out。Cycle 01 と同一分割なので直接比較可能。
- **具体例**: 予測 `[C,A,B]` で正解 C なら 1.0、`[A,C,B]` なら 0.5。val=40 なので 1 問の正誤で ±0.025 動く粗い指標。

### R2. Kaggle スコアの特徴（submit 後に実数追記）
- 採点母集団: 公式 test 200 行（Public ≈ 公開部分, Private ≈ 残り + 隠し）。
- Cycle 01 では Public < Private（m2: 0.682 < 0.714、公開側が辛い）。Cycle 02 も同傾向と予想。
- val 0.9333 は楽観的に出やすい（val=40 のノイズ + retrieval が val 設問に効きやすい）。LB はこれより低く出る見込み。

### R3. スコアが上下するデータ特性
- ✅ **上がった**: 固有名詞・数値・定義を問う設問（retrieval が Wikipedia 段落を供給 → plain m1 が 0.40→0.85）。
  - 具体例: MOND の baryonic mass 設問で *"MOND is ... modified gravity ... alternative to dark matter halos"* を引けた。
- ⚠️ **下がる/不安定**: squad2 が context 長 512 + fp16 で grad_norm=inf → 学習進まず val 0.32。RAG 化で入力が伸びた副作用。
- ⚠️ closed-book と同様、選択肢間の編集距離が小さい設問・数式記号設問は依然弱い（TF-IDF が言い換えに弱い）。

### R4. データレベル比較考察
- closed-book ens 0.7958 → open-book ens 0.9333（+0.1375）。差の主因は **retrieval が parametric memory の長尾を補完**したこと（[[../knowledge/02/cycle02_9_why_rag_ensemble_works.md]] §2）。
- plain m1 の +0.4458 が最も純粋な retrieval 効果の証拠（知識ゼロ reader に知識を外挿）。
- ⚠️ max_len も 256→512 に同時変更しているため、Δ は (retrieval + 長文化) の合算。純化には同 max_len で closed-book 比較が要る（次サイクル ablation）。

### R5. スコア差 (Δ)
- val Δ（C02 f1 − C01 ens）= **+0.1375**（向上）。
- Public/Private の Δ は submit 後に確定。
- 仮説: val 0.9333 と LB の差は (a) val=40 ノイズ (b) Public 側の難設問偏在（Cycle 01 で観測）。検証は LB 取得後。

## 進行状況ログ

| 時刻(JST) | イベント |
|---|---|
| 05-30 22:49 | f1/g1 ローカル配線 smoke 完走 |
| 05-31 00:1x | f1 push v1 → T4 実行（42.4min, val 0.9333） |
| 05-31 朝 | g1 push v1 → 実行（22.5min, val 0.9042） |
| 05-31 午前 | 案① cascade v1 ❌OOM → v2 修正(46.7min, 0.8833, ゲート不発判明) → v3 ゲートbugfix push, 集計中 |
| _TBD_ | どれを submit するか確認 → 本命提出 → LB 追記 |

## 課題 / 次サイクル
- squad2 の fp16 学習不安定（grad_norm=inf）→ max_len 調整 / grad clip。
- cascade は記事 weight 忠実だと弱モデル過大評価（[[../knowledge/02/cycle02_9_why_rag_ensemble_works.md]] §5）。weight を val 最適化するか判断。
- retrieval を dense+reranker に強化（案③ [[../knowledge/02/cycle02_7_rag_improved.md]]）。

## 関連
- [[../knowledge/02/cycle02_9_why_rag_ensemble_works.md]] — なぜ精度が上がるか + RAG 評価（本サイクルの考察本体）
- `kaggle/02_rag_ensemble/` `02_rag_m2_only/` `02_days_cascade/` — 3 提出 Notebook
- `report/01_score_report.md` — Cycle 01（closed-book 比較対照）
