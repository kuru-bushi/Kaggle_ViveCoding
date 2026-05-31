# Cycle 02 評価: なぜ RAG + アンサンブルで精度が上がるのか（実測ベース）

> Cycle 02 で実際に Kaggle T4 上で走らせた 3 提出ファイル（f1 ensemble / g1 m2単独 / 案① cascade）の
> **実測 val MAP@3** を一次データとして、「なぜ精度が上がったか」を分解する。特に **RAG（retrieval）の純効果**を評価する。
> スコア表の正本は [[../../report/02_score_report.md]]。本ファイルは「効いた理由」の保管。

最終更新: 2026-05-31（Kaggle 実行ログ `data/tmp/k02_ens` / `k02_m2` / `k02_casc` より）

---

## 0. 結論（先に）

- **RAG（TF-IDF context 注入）が精度向上の主因**。同じ 3 モデルで closed-book → open-book にしただけで **val MAP@3 0.7958 → 0.9333（+0.1375）**。
- 向上の正体は **「parametric memory に無い固有名詞・数値を context が供給した」**こと。特に **plain microsoft が val 0.40 → 0.85（+0.45）** と激変したのが動かぬ証拠。
- アンサンブル（mean+max）は **その上に +0.03 程度を上積み**する補助。主役は retrieval、ensemble は仕上げ。
- 一方 **記事忠実 cascade は 0.8750 と f1 に劣後**。これは「記事の weight 構造を、性能プロファイルの違う我々の 3 モデルに適用した」ことの帰結（§4）。

---

## 1. 実測スコア一覧（val MAP@3, 公式 train 200 行を 80/20 split, val=40, SEED=42）

| 構成 | retrieval | アンサンブル | val MAP@3 | 出典 |
|---|---|---|---|---|
| Cycle 01 ens（参照） | ❌ closed-book | mean+max | **0.7958** | `report/01_score_report.md` |
| **f1: Cycle 02 ens** | ✅ TF-IDF top-5 | mean+max | **0.9333** | `data/tmp/k02_ens` |
| g1: m2 単独 | ✅ TF-IDF top-5 | なし（単体） | 0.9042 | `data/tmp/k02_m2` |
| 案① cascade | ✅ TF-IDF top-20 + TTA | 4-stage 重み付き | 0.8750 | `data/tmp/k02_casc` |

### モデル単位の closed-book → open-book 比較（f1 run 内の per-model val）

| model | Cycle 01 closed-book val | Cycle 02 open-book val | Δ（RAG 純効果） |
|---|---|---|---|
| m1 `microsoft/deberta-v3-large` (plain) | 0.4042 | **0.8500** | **+0.4458** 🚀 |
| m2 `OpenAssistant/reward...` | 0.7958 | 0.9042 | +0.1084 |
| m3 `deepset/...squad2` | 0.6458 | 0.3208 | **−0.3250** ⚠️ |
| **ensemble (mean+max)** | 0.7958 | **0.9333** | **+0.1375** |

> ⚠️ m3(squad2) だけ open-book で**下がった**。fp16 で grad_norm=inf（学習が進まず loss 12.9 固定、val 0.32）。これは context のせいではなく **squad2 + fp16 + 512 長の学習不安定**（§5 課題）。それでも ensemble の `max` 項が m1/m2 の確信を拾うため、足を引っ張らずに 0.9333 を達成。

---

## 2. なぜ RAG で精度が上がるのか（3 つの機序）

### 機序1: parametric memory の長尾を non-parametric memory が補う

- 本コンペの設問は **GPT-3.5 が Wikipedia 記事から生成**（`knowledge/search/01` §0）。**正解の根拠は必ず Wikipedia のどこかにある**。
- closed-book では、モデルが**重みに暗記していない固有名詞・年代・数値・定義**は当てられない（Cycle 01 R3 の「下がる」群）。
- TF-IDF retrieval が設問に関連する段落を引いて context として与えると、モデルは**「暗記」ではなく「読解」で解ける**ようになる。
- **具体例**（実データ）: 設問 *"...impact of Modified Newtonian Dynamics (MOND) on the missing baryonic mass..."* に対し、retrieval が *"MOND is an example of a class of theories known as modified gravity, and is an alternative to ... dark matter halos."* という段落を引いた（実ログ `k02_ens` の train context[0]）。これで選択肢の真偽判定が context 照合に帰着する。

### 機序2: 弱いモデルほど RAG の恩恵が大きい

- plain microsoft は中間 pretrain が無く、160 行 fine-tune では知識を引き出せなかった（Cycle 01 Public 0.388）。
- だが **context を与えると val 0.40 → 0.85（+0.45）** と激変。**「知識が無いモデル」に「知識（context）」を外挿した**ので伸び幅が最大。
- 逆に m2（reward 済で元から強い）は +0.11 と伸びは穏やか（既に parametric に多くを持つため）。
- → **RAG は "弱い reader を底上げする" 効果が大きい**。これは ensemble の多様性（§3）にも効く。

### 機序3: MAP@3 指標との相性

- MAP@3 は top-3 に正解があれば部分点（1位=1.0, 2位=0.5, 3位=0.33）。
- context があると「正解 1 つを確信」できなくても「**ありえない選択肢を排除**」でき、正解を top-3 に残しやすい。
- closed-book の当てずっぽう（下限≈0.367）から、context 照合で top-3 内に正解を押し込む確率が上がる。

---

## 3. なぜアンサンブル（mean+max）が単体を超えるか

- f1 ens 0.9333 > 最良単体 m2 0.9042（**+0.0291**）。単純だが効いている。
- **mean 項**: 3 モデルの平均で分散を下げ、1 モデルの偶然の誤りを薄める。
- **max 項**: どれか 1 モデルが強く確信した選択肢を引き上げる。**m3 が壊れている（0.32）のに ens が下がらない**のは、max 項が m1/m2 の高確信を拾い、m3 のフラットな確率に引きずられないため（Cycle 01 で plain m1 を含めても下がらなかったのと同じ機序）。
- **多様性の源**: m1(plain)/m2(reward)/m3(squad2) は事前学習が異なる → 異なる誤りをする → ensemble が効く前提（`knowledge/search/00` の「強い single + 違う誤りをするモデル」）。
- 数式: `score(id, opt) = mean_models(P) + max_models(P)` → top-3。実装 `kaggle/02_rag_ensemble/02_rag_ensemble.py`。

---

## 4. RAG の評価 — retrieval は本当に効いたのか（ablation 的考察）

### 4-1. retrieval 純効果の切り分け

| 比較 | val Δ | 何を意味するか |
|---|---|---|
| Cycle 01 ens 0.7958 → Cycle 02 f1 0.9333 | **+0.1375** | retrieval + max_len 拡大(256→512) の合算効果 |
| うち plain m1 単体 0.4042 → 0.8500 | **+0.4458** | retrieval が「知識ゼロ reader」に効いた最も純粋な証拠 |

> ⚠️ **厳密な純 retrieval 効果ではない**: f1 は max_len も 256→512 に変えている。両者が混ざった Δ。純化するには「同 max_len 512 で closed-book」を 1 本 push して比較する必要がある（次サイクルの ablation 候補）。ただし plain m1 の +0.45 は context 注入以外で説明しづらく、retrieval が主因と強く示唆する。

### 4-2. この retrieval（TF-IDF on 270K STEM）の質

- **コーパス**: `mbanaei/all-paraphs-parsed-expanded`（270K STEM 段落）。記事の "MB 270K + TF-IDF" と同一手法・同一コーパス。
- **検索**: TF-IDF (1-2gram, stopwords=en) を全 210万段落に fit、query=prompt+5択、top-5 を連結（最大1800字）。
- **学習時にも context を注入**（train-test consistency, `knowledge/search/04` 原則4）。これが効いた核心。**推論時だけ context を渡すと reader が context を読めず効果ゼロ**になるところだった。
- retrieval recall は未計測（gold 注釈が無い）。だが下流 MAP@3 が +0.14 なので、**実用上「正解根拠を引けている」と判断**。記事も "only-a accuracy は LB と相関しない" と述べ、下流指標を信頼していた。

### 4-3. RAG の弱点（このコンペで観測されたもの）

- **squad2 が context 長 512 + fp16 で学習不安定**（§5）。RAG で context を入れると入力が長くなり、fp16 のオーバーフロー（grad_norm=inf）を誘発しやすい。RAG 化の副作用。
- **TF-IDF は言い換えに弱い**（sparse の限界）。dense（gte-small 等）や hybrid + reranker で recall を上げる余地（案③ [[cycle02_7_rag_improved]]）。今回はそこまで到達せず、TF-IDF 単独で +0.14 を確認した段階。

---

## 5. 記事忠実 cascade が f1 に負けた理由（重要な知見）

案① cascade 0.8750 < f1 ens 0.9333。**バグではなく構造的帰結**:

- 記事の weight 表を忠実コピーした結果、**累積 weight が m1(microsoft, val 0.32)=4.25 / m3(squad2)=3.25 / m2(最強 0.90)=1.5** となり、**最弱モデルに最大 weight・最強モデルに最小 weight**を与えてしまった。
- 証拠: cascade 0.8750 < 最良単体 m2 0.9042。**アンサンブルが構成メンバー最良を下回る = weight が逆**。
- **なぜ記事では機能したか**: 記事の 8 DeBERTa は全部 val 0.78-0.88（数千行学習）で性能が揃っていた。weight 差があっても破綻しない。我々の 3 モデルは 0.32〜0.90 と**性能差が大きすぎ**、忠実な weight 配分が弱モデルを過大評価した。
- **cascade ゲートも本番ではほぼ不発**: 1st stage が m1(microsoft, max softmax≈0.2-0.3) なので「max prob > 0.95」を超えられず、全問が後段へ素通り → cascade が flat と同義に退化。記事は 1st に有能なモデルを置いて簡単な設問を早期確定していた。
- **教訓**: **上位解法の "構造" は移植できるが、"ハイパラ（weight/閾値）" は自分のモデル性能プロファイルに合わせて再調整が要る**。盲目的コピーは弱モデル過大評価を生む。

---

## 6. Cycle 03 への含意

1. **retrieval をさらに強くする**（案③ [[cycle02_7_rag_improved]]）: TF-IDF → dense(gte-small) + hybrid + bge-reranker。recall を上げれば reader 上限も上がる。
2. **squad2 の学習安定化**: fp16 → bf16 不可(T4) なので、squad2 は max_len を抑える / lr 調整 / grad clip で grad_norm=inf を回避。
3. **cascade を活かすなら weight を val で最適化**: 記事コピーではなく、我々の val MAP@3（m2>m1>m3）順に weight を振り、1st stage に m2 を置く。これは「忠実」ではないが機能する（ユーザー判断が要る領域）。
4. **純 retrieval 効果の ablation**: 同 max_len 512 で closed-book を 1 本 push し、Δ を retrieval 単独に純化。

## 関連

- [[../../report/02_score_report.md]] — スコア正本
- [[cycle02_6_cycle01_models_days_ensemble]] — f1/g1 の設計（案②）
- [[cycle02_5_days_faithful_replica]] — cascade の設計（案①）
- [[cycle02_7_rag_improved]] — retrieval をさらに改善する案③
- `knowledge/search/02_rag_accuracy_quantitative_impact.md` — RAG 改善幅の一般的定量
- `knowledge/search/03_rag_why_it_works.md` — RAG がなぜ効くかの理論
- `knowledge/search/00_ensemble_pipeline_origin_validity.md` — ensemble 多様性の根拠
