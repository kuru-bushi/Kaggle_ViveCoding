# Cycle 02 案③: 記事の RAG を 2026 視点で改善する（最もレバレッジが高い・他案の前提）

> **位置付け**: 元記事（days 7th place）の retrieval を**そのまま再現するのではなく改善**し、Cycle 02 の retrieval 基盤にする。案②（[[cycle02_6_cycle01_models_days_ensemble]]）の context 軸、案①（[[cycle02_5_days_faithful_replica]]）の retrieval 層は**本案が供給する**。
>
> **このシリーズ（Cycle 02 の3案）**: 案① [[cycle02_5_days_faithful_replica]] / 案② [[cycle02_6_cycle01_models_days_ensemble]] / **案③（本ファイル）**
>
> **ビルド順序**: **案③（本ファイル）が最初** → 案② → 案①。retrieval が無いと reader 強化も ensemble の context 軸も成立しないため。
>
> ⚠️ **本案は `dataset_improvements.md` / `wikipedia_retrieval_plan.md` の「cirrussearch 切替」前提を上書きする**。記事の実際のコーパスは **Wikipedia-20230801 (bwandowando)** であり、**cirrussearch は記事に一切出てこない**（別解法との混同と推測）。旧 2 ファイルは参照時に本案を優先すること。

最終更新: 2026-05-30

---

## 0. 記事の RAG（改善の出発点）

記事の retrieval（[[cycle02_5_days_faithful_replica]] §1 に詳細）を要点だけ:

| 層 | 記事の採用 | 時代背景 |
|---|---|---|
| コーパス | **Wikipedia-20230801**（6.67M）+ MB 270K + Cohere en-wiki | 2023 |
| embedder | **gte-small**（article retrieve, MB 270K-ST） | 2023 の MTEB 上位級 |
| sparse | **TF-IDF**（sentence retrieve, MB 270K, Cohere）+ `sparse_dot_topn` の sparse KNN | 古典手法 |
| chunk | article: **256 token**、sentence: 文単位、Cohere: 段落単位 | — |
| reranker | **無し（明示的 cross-encoder なし）** | ← **2026 の最大の空白** |
| fusion | retriever 結果を**統合せず、別 context として ensemble 段で混ぜる** | RRF 等の検索時融合は未使用 |

→ **改善余地が大きいのは「reranker 不在」と「検索時 fusion 不在」**。

---

## 1. 改善方針（2026 視点・効果サイズ順）

> ⚠️ **humility note（最重要）**: 「新しい embedder = 勝ち」とは限らない。**本コンペの自前知見では gte-small が bge-small を上回った**（Lizhecheng02 ablation: gte-small 0.851 vs bge-small 0.822, `knowledge/search/01_rag_top_solutions_survey.md`）。よって下の embedder 更新は **foregone win ではなく ablation 必須の仮説**として扱う。盲目的に最新へ替えない。

### 改善 A: reranker を入れる（記事に無い・効果サイズ大）

- **`BAAI/bge-reranker-v2-m3`**（cross-encoder）で retriever の top-k（例 top-50）→ top-5/10 に並べ直す。
- 効果の根拠: 上位解法 2nd/4th/6th 位はいずれも明示 reranker を持つ（`knowledge/search/01_rag_top_solutions_survey.md` §4）。記事 7 位は reranker 無し → **ここが伸びしろ**。
- 原則「recall を上流（retriever, top-k 大）/ precision を下流（reranker）」（`knowledge/search/04_rag_build_and_iterate.md` 原則1）。

### 改善 B: hybrid（sparse + dense）を検索時 fusion する

- 記事は sparse(TF-IDF) と dense(gte) を**別 context として後段 ensemble で混ぜる**。代わりに **検索段で RRF（Reciprocal Rank Fusion）融合**して 1 つの高品質 context を作る案を ablation する。
- sparse は固有名詞・数値・記号に強く、dense は言い換えに強い（`knowledge/search/04_rag_build_and_iterate.md` 原則2）。本コンペは選択肢に固有名詞が多い → **BM25/TF-IDF を必ず基底に残す**（記事の Cohere TF-IDF 仮説と整合）。
- 注: 「後段 ensemble で混ぜる」記事方式も多様性源として有効なので、**fusion vs 別 context を ablation で比較**する（どちらか一方に決め打ちしない）。

### 改善 C: embedder を更新候補として ablation（盲信しない）

| 候補 | 位置付け |
|---|---|
| `thenlper/gte-small` | **記事 baseline・自前知見で本コンペ最良級**。まずこれを基準線に置く |
| `intfloat/e5-large-v2` / `BAAI/bge-large-en-v1.5` | dim 1024、MTEB 上位。**仮説**として ablation |
| `BAAI/bge-m3` | dense+sparse+multivec を 1 モデルで。hybrid を 1 本化できる可能性 |
| `Alibaba-NLP/gte-Qwen2-1.5B-instruct` 等 | 2024+ の上位。重いので余力時 |

→ **基準 = gte-small**。更新は「gte-small を超えたら採用」の ablation でのみ行う。

### 改善 D: コーパスは Wikipedia-20230801 に正す（cirrussearch ではない）

- 記事準拠の **bwandowando Wikipedia-20230801**（6.67M、Kaggle Dataset）。数値欠落問題は記事も認識し Cohere 等で補完していた。
- 我々のローカル DL 帯域問題は [[12_web_fetch_jina_reader]] とは別系統（モデル/データ DL は `CLAUDE.md §6` の `prefetch_hf_model.py` / `kaggle datasets download`）。Kaggle Notebook では Dataset マウントで完結するのでローカル DL を避けられる。

### 改善 E: chunk と context 長

- article retrieve は記事の **256 token chunk** を踏襲（短すぎず長すぎず、science の局所事実に good）。
- reader 側 context 長: 4th place の知見「512 → 1024 → 1280 で steady gain」（survey §2.4）。DeBERTa reader なら **max_length 768–1024** を ablation（Cycle 01 は 384）。

---

## 2. 改善後の RAG パイプライン（v1 提案）

```
Wikipedia-20230801 (bwandowando, 6.67M)
   │ article を 256 token chunk
   ├─ dense:  gte-small（基準）/ e5-large（仮説）→ top-50
   └─ sparse: BM25 or TF-IDF                    → top-50
                  │ RRF fusion（改善B、ablation 対象）
                  ▼  top-50
        bge-reranker-v2-m3（改善A, cross-encoder）
                  ▼  top-5/10
        context（[CTX] 連結）→ reader（案②の m1/m2/m3 / 案①の LLM）
```

- **最小構成（まず疎通）**: gte-small dense のみ → reranker 無し → top-5（記事の article-retrieve 相当）。
- **標準構成**: dense + sparse → RRF → bge-reranker → top-10。
- 各層は 1 つずつ足して ablation（`knowledge/search/04_rag_build_and_iterate.md` §7、複数同時変更しない）。

---

## 3. 評価（層別・必須）

| 層 | 指標 | 目標目安 |
|---|---|---|
| retriever | recall@50（正解 chunk が top-50 に入る率） | ≥ 0.90 |
| reranker | MRR@10 / nDCG@10 | MRR ≥ 0.50 |
| E2E | MAP@3（案② reader で測る） | Cycle 01 ens 0.684 を超える |

- gold 注釈は記事同様 **GPT 生成 val（科学 MCQ）+ 手動 50 問**で代替（`knowledge/search/04_rag_build_and_iterate.md` §6）。
- **ablation 必須**: (a) reranker 有無、(b) RRF fusion vs 別 context、(c) embedder 各候補 vs gte-small、(d) top-k=5/10/30。

---

## 4. 提出ファイル（本案ぶん）

| # | submit dir 案 | 説明 |
|---|---|---|
| g1 | `submit/02_rag_dense_only/` | gte-small dense + top-5、reranker 無し（記事 article-retrieve 相当の再現基準線） |
| g2 | `submit/02_rag_hybrid_rerank/` | dense+sparse RRF + bge-reranker + top-10（改善版） |

→ g2 − g1 = reranker + hybrid の純効果。reader は案②（m2 等）で固定して測る。

---

## 5. 現実性（RTX 3080 10GB / Kaggle T4×2）

- embedder（gte-small/e5/bge）・bge-reranker-v2-m3 はいずれも **数百 MB〜1GB 級、RTX 3080 で余裕**。embedding は GPU batch + fp16。
- 6.67M chunk の embedding 計算は**事前に Kaggle Dataset 化**（Notebook 内で全 embedding は 9h に間に合わない、survey §5 注意点）。
- reranker は top-50 → top-10 の cross-encoder 推論のみなので軽い（設問数 × 50 ペア）。
- **現実性: 高**。新規学習は不要（embedder/reranker は事前学習済を推論利用）。**最初に着手すべきはここ**（案②・案①の前提）。

## 6. 関連

- [[cycle02_5_days_faithful_replica]] — 記事 retrieval の正確な原典（本案の改善前）
- [[cycle02_6_cycle01_models_days_ensemble]] — 本案の context を消費する reader/ensemble
- [[cycle02_4_model_plan]] — Cycle 02 全体方針（cirrussearch 前提は本案で訂正）
- [[wikipedia_retrieval_plan]] / [[dataset_improvements]] — 旧計画（cirrussearch 前提、**本案が上書き**）
- `knowledge/search/01_rag_top_solutions_survey.md` — reranker / embedder ablation の根拠
- `knowledge/search/02_rag_accuracy_quantitative_impact.md` — retrieval 改善の定量幅
- `knowledge/search/04_rag_build_and_iterate.md` — RAG 構築の原則・改善ループ
- [[12_web_fetch_jina_reader]] — 記事一次情報の取得手段
