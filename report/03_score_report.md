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
| paragraph（最大・現状相当）| 03-chunk-paragraph2 | 2.10M | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

> 実行状況（2026-05-31）: sentence/token256 = **COMPLETE・submit済**（LB採点 PENDING）。paragraph = 旧 id への push が `Notebook not found` を 30 回連続（初回 GPU 上限エラーで slug が中途半端に予約され CREATE 不能化）→ **新 id `03-chunk-paragraph2` で再 push 成功**、完了待ち→submit を監視中。
> 読み筋: recall@k（retrieval 単体）→ val MAP@3（reader 込み）→ 誤答 4 分類。val=40 ノイズ ±0.025 / recall は proxy（相対比較用）。

### 暫定所見（paragraph 待ちだが既に傾向あり）
- **token256（中粒度）が sentence（最小）を recall・val とも明確に上回る**: recall@5 0.825 vs 0.500、val 0.9375 vs 0.9208、retrieval-miss 0 vs 3。
- **sentence は過分割で retrieval が劣化**: 段落を 9.6M 文に割った結果、1 chunk が短すぎて TF-IDF マッチが弱まり recall が落ちた（「最小 sufficient より小さすぎる」`knowledge/search/04` 原則3）。
- ただし sentence でも val 0.9208 と高い（reader の素の力 + recall proxy が短文で過小評価の可能性）。確定は LB と paragraph 待ち。

## 次の ablation（`knowledge/03/cycle03_2_rag_ablation_list.md` 順）

- [ ] P0: retrieval recall@k 計測（s0-on の TF-IDF が正解段落を top-k に拾えているか）
- [ ] P1: top-k(E1) / context長(E2) / embedder TF-IDF→gte-small(C1) / reranker(D1) / hybrid RRF(C3)
- [ ] P1: 誤答 4 分類（retrieval-miss / rerank-miss / reader-miss / unanswerable）
- [ ] 最良構成を 1 本 submit → 初の LB 取得 → val↔LB ギャップ確定

## 関連
- `knowledge/03/cycle03_1_plan.md` — Cycle 03 計画
- `knowledge/03/cycle03_2_rag_ablation_list.md` — ablation チェックリスト
- `knowledge/03/cycle03_3_rag_settings_story.md` — RAG 設定の読み物
- `report/02_score_report.md` — Cycle 02（見かけ +0.1375 の出所）
- `kaggle/03_s0_closedbook/` — s0-off コード
