# Cycle 03 — Score Report (created: 2026-05-31)

> Cycle 03 = reader を m2 単独に固定し、RAG を系統 ablation で評価するサイクル。
> 計画 `knowledge/03/cycle03_1_plan.md` / ablation 表 `cycle03_2` / 読み物 `cycle03_3`。
> スコアは Kaggle T4 実行ログの実測 val MAP@3（公式 train 200 を 80/20, val=40, SEED=42）。LB は最良構成確定後に取得。

## Step 0 — 純 RAG 効果（context on/off, max_len=512 統制）

**目的**: Cycle 02 の +0.1375 は max_len も 256→512 と同時変更しており「retrieval 効果 + 長文化効果」の合算だった。max_len を 512 に固定して context の有無だけを変え、**retrieval の正味の効果**を切り出す。

| ラン | context | max_len | reader | val MAP@3 | kernel |
|---|---|---|---|---|---|
| s0-off | 無し（closed-book） | 512 | m2 | **0.7875** | `03-s0-closedbook` |
| s0-on | TF-IDF top-5 | 512 | m2 | **0.9042** | `02-rag-m2-only`（既存） |

### 結論

- **純 RAG 効果 = 0.9042 − 0.7875 = +0.1167**（max_len 統制済み, m2 単独ベース）。
- **長文化（256→512）の効果はほぼゼロ**: closed-book は Cycle 01 の val 0.7958（max_len 256）→ s0-off 0.7875（max_len 512）でむしろ微減（val=40 のノイズ範囲 ±0.025 内）。
- → **Cycle 02 の見かけ +0.1375 の正体は、ほぼ全てが retrieval の寄与**。長文化は寄与していない。RAG が効果の主因という Cycle 02 の結論を、統制実験で裏付けた。

> 注: Cycle 02 の f1 ens は +0.1375、ここでの m2 単独は +0.1167。差は ensemble の上積みと val=40 のノイズ。

## スコア考察 (R1–R5) — Step 0

### R1. ベースラインスコア
- s0-off（closed-book, max_len 512, m2 単独）val MAP@3 = **0.7875**（公式 train 200 を 80/20, val=40, SEED=42）。
- これが Cycle 03 ablation の基準線（context を足す前の地点）。

### R2. Kaggle スコアの特徴
- 未 submit（Step 0 は val 比較が目的。LB は最良 retrieval 構成の確定後に 1 本）。

### R3. スコアが上下するデータ特性
- s0-off は Cycle 01 の closed-book と同じ失敗様式（固有名詞・数値・定義を問う設問で落ちる）。
- s0-on でその群が回復（RAG が根拠段落を供給）。詳細な誤答 4 分類は P1（A3）で実施予定。

### R4. データレベル比較考察
- closed-book を max_len 256（C01 = 0.7958）と 512（s0-off = 0.7875）で比較 → 長文化単独はほぼ無効。
- context 有(0.9042) vs 無(0.7875) の差 +0.1167 は、val=40 に含まれる固有名詞・数値設問が context で解けるようになった分。

### R5. スコア差 (Δ)
- **Δ_retrieval（純）= +0.1167**（s0-on − s0-off, max_len 統制）。
- Δ_長文化 ≈ −0.008（s0-off − C01, ノイズ範囲、実質ゼロ）。
- 仮説の検証: 「RAG が主因・長文化は脇役」が統制実験で確定。次は retrieval 内部の ablation（どの retrieval 設定が効くか）へ。

## B1 — chunk size ablation（push 済・結果取得待ち）

**目的**: RAG の検討。chunk size 以外を固定（reader=m2 単独 / TF-IDF / top-5 / max_len 512）し、chunk 粒度だけで val/LB がどう変わるかを測る。push 記録は [[../knowledge/03/cycle03_4_chunk_ablation_run.md]]。

| chunk mode | kernel | #chunks | val MAP@3 | Top1 | Top3 | MRR | recall@5 | recall@50 | retr-miss | Public LB | Private LB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sentence（最小）| 03-chunk-sentence | 9.60M | 0.9208 | 0.900 | 0.950 | 0.932 | **0.500** | 0.600 | **3** | PENDING (53214323) | — |
| **token256（中）** | 03-chunk-token256 | 2.35M | **0.9375** | 0.875 | 1.000 | 0.938 | **0.825** | 0.900 | **0** | PENDING (53214329) | — |
| paragraph（最大・現状相当）| 03-chunk-paragraph2 | 2.10M | 0.9042 | 0.875 | 0.950 | 0.917 | 0.825 | **0.925** | 0 | PENDING (53215723) | — |

> 実行状況（2026-06-02 更新）: **3 本とも COMPLETE・submit 済**（sentence 53214323 / token256 53214329 / paragraph 53215723）。⚠️ **LB は COMPLETE でありながら Public/Private が空欄のまま丸一日経過＝採点されず（遅延ではない。同条件の 03_02-a は2時間で採点、Cycle01 も採点済）→ 03_01 の chunk LB は取得不可扱い**。chunk の LB 判定は 03_02 の b(token256@1024)/c(paragraph@1024) に依存。paragraph は旧 id が `Notebook not found` 焼き付き → 新 id `03-chunk-paragraph2` で再 push して取得。
> 読み筋: recall@k（retrieval 単体）→ val MAP@3（reader 込み）→ 誤答 4 分類。val=40 の SE ~±0.06（要 5-fold）/ recall は proxy（相対比較用）。

### 所見（⚠️ 暫定・val=40 ノイズ内・詳細は [`report/03/03_01`](03/03_01_chunk_size.md)）— 中粒度(token256)が最良「らしい」
- **U 字（中粒度が頂点）**: val MAP@3 = sentence **0.9208** / token256 **0.9375** / paragraph **0.9042**。**token256 が最良**、paragraph（=Cycle02 と同設定）が最下位。token256 は paragraph 比 **+0.033**。
- **小さすぎ（sentence）は retrieval が壊れる**: 段落→9.6M 文に過分割 → recall@5 が 0.825→**0.500** に急落、retrieval-miss 3。chunk が短く TF-IDF が拾えない（`knowledge/search/04` 原則3「minimum sufficient」を下回る）。
- **大きすぎ（paragraph）は reader が薄まる**: recall は token256 と同等(@5 0.825)〜やや上(@50 0.925)なのに **reader-miss が最多(5)**＝「根拠は引けているのに長文 context に紛れて読み違える」。val は最低。
- **中粒度(token256)が両者の良いとこ取り**: recall 高(0.825@5, retrieval-miss 0) かつ reader-miss も paragraph より少ない(4) → val 最良。
- **誤答 4 分類で機序が見える**: sentence の失敗は *retrieval-miss*（引けない）、paragraph の失敗は *reader-miss*（引けるが読めない）と**質が違う**。chunk size は「retrieval 不足」と「reader 希釈」のトレードオフを動かすノブだと実証。
- 注: val=40 の SE ~±0.06（per-question std 0.4/√40）のため token256/sentence/paragraph の差(0.017〜0.033)は**いずれもノイズ未満**。**5-fold(val=200)化が先決**、LB でも確認。recall は proxy。

| chunk | val MAP@3 | recall@5 | retrieval-miss | reader-miss | 主因 |
|---|---|---|---|---|---|
| sentence（小）| 0.9208 | 0.500 | **3** | 0 | 引けない（過分割）|
| **token256（中）** | **0.9375** | 0.825 | 0 | 4 | 最良バランス |
| paragraph（大）| 0.9042 | 0.825 | 0 | **5** | 読めない（希釈）|

## 使用したデータベース / データセット（Kaggle、internet OFF でマウント）

| 役割 | Kaggle ref | 規模 / 中身 |
|---|---|---|
| **検索 DB（retrieval コーパス）** | `mbanaei/all-paraphs-parsed-expanded` | **2,101,279 段落**（列: title / section / text）。Wikipedia 由来の段落集。TF-IDF の検索対象 |
| reader 重み | `nags98/openassistantreward-model-deberta-v3-large-v2` | DeBERTa-v3-large（435M, m2）。Cycle 01 最良 single |
| コンペデータ | `kaggle-llm-science-exam` | 公式 train 200 / test。train を 80/20（val=40, SEED=42）|

## データセット別の最適 chunk size（⚠️ 暫定・未確定）

> **詳細・確定のための実験計画は [`report/03/03_01_chunk_size.md`](03/03_01_chunk_size.md) を参照。**
> 現時点で確定しているのは「**過分割(sentence)は retrieval を壊す**」まで。中 vs 大の優劣は **val=40 の SE ~±0.06・context 予算交絡・proxy recall・LB 不在**で**未確定**。テストした検索 DB も 1 個のみ＝「各データセット別」は語れない。

| 検索 DB | 暫定最適 chunk | 確度 | 備考 |
|---|---|---|---|
| `mbanaei/all-paraphs-parsed-expanded` | token256（~256token） | **低** | sentence 0.9208 / token256 0.9375 / paragraph 0.9042（差は val ノイズ内）。要 5-fold + 予算交絡除去 + LB |
| （将来追加コーパス）| — | — | コーパス追加時に chunk sweep を再実行 |

- **確定には何が要るか**（[`03/03_01`](03/03_01_chunk_size.md) §「何を試せば分かるか」）: ①val 5-fold 化でノイズ除去 ②context 予算交絡を外す(=03_02 と一体) ③真の gold-passage recall ④LB ⑤chunk 細格子+overlap ⑥複数コーパスで各々 sweep。
- 暫定採用: 以降の ablation の既定 chunk は **token256**（最も妥当だが未確定）。

## 03_02 — 測定地固め(二重val) + max_len(E2) + chunk再比較(B1決着)

**目的**: ①val を二重化（公式40=gold分布 + g-ronimo大val 5389=SE±0.005の高解像ランキング）して測定器を強化し、その上で②max_len 512↔1024、③token256 vs paragraph を予算↑で再比較。詳細・全指標は [`report/03/03_02_measurement_and_maxlen.md`](03/03_02_measurement_and_maxlen.md)、push記録 [[../knowledge/03/cycle03_5_0302_run.md]]。

| config | 公式val MAP@3 (SE) | g-ronimo MAP@3 (SE) | recall@5 公式/gr | wall | submit | Public | Private |
|---|---|---|---|---|---|---|---|
| token256 / 512 | **0.9625** (±0.021) | 0.5583 (±0.005) | 0.825 / 0.175 | 55分 | 53258101 | 0.829 | 0.851 |
| **token256 / 1024** | 0.9583 (±0.024) | 0.5506 (±0.005) | 0.825 / 0.175 | 144分 | 53260673 | **0.847** | **0.863** |
| paragraph / 1024 | 0.9083 (±0.041) | 0.5523 (±0.005) | 0.825 / 0.178 | 142分 | 53262284 | 0.838 | 0.854 |

- **🚨 max_len 1024 > 512（LB 確定・val は見落とし）**: LB Public +0.018 / Private +0.011（Public/Private 一致）。だが val は公式−0.004 / g-ronimo−0.008 で「無効〜微減」＝**二重val が揃って小効果を見落とした**。→ 当初の「512 維持」を撤回、**最終構成は max_len 1024**（反復は 512 で時短）。
- **chunk: token256 > paragraph（LB 確認）**: @1024 で Public/Private とも +0.009、公式40 の弱い示唆と一致・g-ronimo のタイは誤り → **token256 確定**。
- **最良 = token256 / max_len 1024**: Public **0.847** / Private **0.863**（Cycle01 closed-book 比 **+0.165/+0.149**）。RAG が LB でも主因。val 0.96→Public 0.85 で val は約+0.11 楽観。
- **方法論の学び**: ±0.01〜0.02 の小効果は val（公式40 もノイズ大、g-ronimo も off-distribution）では決められず **LB が最終審**。g-ronimo は embedder/corpus（被覆律速 floor を動かす）にのみ信頼。

## Cycle 03 まとめ（完了 2026-06-16）

1. **Step 0**: RAG の純効果 = **+0.1167**（max_len 統制, closed-book 0.7875 → open-book 0.9042）。長文化はほぼ無効、RAG が主因。
2. **chunk = token256 確定**（LB で token256 > paragraph 確認、+0.009 Public/Private 一致。過分割 sentence は retrieval を壊す）。
3. **max_len = 最終 1024**（**LB で 1024 > 512 確認**、+0.018/+0.011。**val は両方見落とした**＝小効果は LB 主審）。反復は 512 で時短。
4. **embedder = TF-IDF 据え置き**（03_03: dense gte/e5/bge に一貫した勝者なし・LB で gte≈TF-IDF・768次元は12h超で提出不能）。
5. **reranker = bge-reranker-v2-m3, query=質問のみ 採用＝本Cycle最大の上積み源**（03_04: query=prompt で両val改善し Public0.855/Private0.871。query=full は recall@5 0.825→0.525 で悪化）。
6. **top-k = k=3〜5（大差なし・速度優先 k=3 可）**（03_06）。
7. **hybrid = 不採用**（03_05: 第1段融合は r@5 を上げるが reranker 後に washout・微減。reranker が ranking を握り recall@50 天井ゆえ第1段融合は冗長）。
8. **corpus = 据え置き**（03_07: STEM recall@50=0.945 で伸びしろ最大5.5%、full-wiki 17.87M は in-kernel OOM で実測不能・希釈リスク・第1段は非律速）。
9. **最良構成 = 03_04b = TF-IDF→reranker(q=prompt)→top5→m2 @token256/max_len1024 = Public 0.855 / Private 0.871**（closed-book 比 +0.141/+0.157）。
10. **二重 val ハーネス + push-only ゲート設計**: ±0.01〜0.02 は val で決まらず LB が主審。03_05/03_07 は **recall ゲートで早期に切り submit 枠を1本も消費せず**（希少枠を保護）。**推奨パラメータ概要は [[knowledge/03/cycle03_6_rag_param_optimization]] §7-ter に集約**。

## 次サイクルへ（Cycle 03 完了・以降は Cycle04+）

- [x] Cycle 03 完了: 最良 03_04b（0.855/0.871）確定、推奨パラメータを次サイクルのデフォルトとして引き継ぐ。
- [ ] **Cycle 04**: corpus 再挑戦（full-wiki を streaming-retrieval で実測 or GraphRAG）・公開 augmentation データ統合・reranker 構成に ensemble を戻して最高スコア。
- [ ] **Cycle 05**: reader（LLM）比較 = ModernBERT / Qwen3（reader-miss 層に効く）。

## 関連
- `report/03/03_05_hybrid.md` — 03_05 hybrid（washout）/ `report/03/03_07_corpus.md` — 03_07 corpus（OOM・据え置き）
- `knowledge/03/cycle03_6_rag_param_optimization.md` — §7-ter 推奨パラメータ概要（本体）
- `knowledge/03/cycle03_1_plan.md` — Cycle 03 計画
- `knowledge/03/cycle03_2_rag_ablation_list.md` — ablation チェックリスト
- `knowledge/03/cycle03_3_rag_settings_story.md` — RAG 設定の読み物
- `report/02_score_report.md` — Cycle 02（見かけ +0.1375 の出所）
- `kaggle/03_s0_closedbook/` — s0-off コード
