# Cycle 03 / 03_02 — push 記録と実行ログ（測定地固め + max_len + chunk再比較）

> **役割**: 03_02 で Kaggle に push した 3 本の内容・目的・実行状況の単一記録。スコア正本＝[[../../report/03/03_02_measurement_and_maxlen.md]] / [[../../report/03_score_report.md]]。設計＝[[cycle03_2_rag_ablation_list]]（03_02 行）。

最終更新: 2026-06-01

---

## 0. 目的 — 1 サイクルに「測定器強化 + 2 パラメータ」を詰め込む（ユーザー指示 2026-06-01）

- **測定器（infra）**: val を **公式40（gold分布アンカー）+ g-ronimo 大val 5389（高解像ランキング, SE~±0.003）** の二重に。03_01 の「val=40 では結論不能」を解消。
  - 注: 03_01 の `analysis_*.csv` から真の per-question std を計算したところ **0.17〜0.27**（旧計画の 0.4 は [0,1] 有界で不可能だった）。公式 val=40 の実 SE は **±0.027〜0.04**。
- **param① max_len(E2)**: 512 vs 1024（CONTEXT_MAX_CHARS を連動で上げ予算を実際に使う）。
- **param② chunk 再比較(B1決着)**: 予算↑状態で token256 vs paragraph を再走 → 03_01 の「paragraph が低いのは chunk か truncate か」交絡を分離。
- reader=m2 単独固定・公式160 のみで学習（g-ronimo は eval 専用）。1 変更 1 実験。

## 1. push した 3 本

| kernel id | CHUNK_MODE | MAX_LEN | dir |
|---|---|---|---|
| `kunihiro1997/llm-science-exam-03-02-token256-len512` | token256 | 512 | `kaggle/03_02_token256_len512/` |
| `kunihiro1997/llm-science-exam-03-02-token256-len1024` | token256 | 1024 | `kaggle/03_02_token256_len1024/` |
| `kunihiro1997/llm-science-exam-03-02-paragraph-len1024` | paragraph | 1024 | `kaggle/03_02_paragraph_len1024/` |

### 全 3 本共通の固定条件
- reader: `OpenAssistant/reward-model-deberta-v3-large-v2`（m2）1 モデル。
- retriever: TF-IDF（1-2gram, max_features=2e6）on `search_text`。top-k=5、recall プール top-50。
- コーパス: `mbanaei/all-paraphs-parsed-expanded`（2.1M 段落）。CHUNK_MODE に応じ rechunk。
- 学習: 3 epoch / lr 1e-5 / effective batch 16（512=bs2×accum8, 1024=bs1×accum16）/ fp16 / grad-checkpoint / SEED=42 / 公式80-20（val=40）。
- **train/test/g-ronimo すべてに context 注入**（train-test consistency）。
- dataset_sources: m2 重み + コーパス + **g-ronimo 大val（`kunihiro1997/llm-sci-exam-gronimo-bigval`）**の 3 つ。

### 各 Notebook の出力
- `submission.csv`（公式 test 200 の top-3）
- `analysis_official.csv` / `analysis_gronimo.csv`（per-question: pred_top3 / 誤答 4 分類 / gold_rank …）
- kernel ログに **公式40 と g-ronimo 双方の MAP@3(SE)/Top1/Top3/MRR/recall@k/誤答4分類** + SUMMARY 行。

## 2. 実行状況（更新する）

| # | kernel | 公式val MAP@3 | g-ronimo MAP@3 | recall@5(公式/gr) | submit | LB |
|---|---|---|---|---|---|---|
| a | 03-02-token256-len512 | **0.9625**(±0.021) | **0.5583**(±0.005) | 0.825 / 0.175 | ✅ 53258101 | Pub 0.829 / Pri 0.851 |
| b | 03-02-token256-len1024 | 0.9583(±0.024) | 0.5506(±0.005) | 0.825 / 0.175 | ✅ 53260673 | **Pub 0.847 / Pri 0.863** 🏆 |
| c | 03-02-paragraph-len1024 | 0.9083(±0.041) | 0.5523(±0.005) | 0.825 / 0.178 | ✅ 53262284 | Pub 0.838 / Pri 0.854 |

> **🚨 LB(全3本着地 2026-06-06)が val を覆した**（詳細 [[../../report/03/03_02_measurement_and_maxlen.md]] §4）:
> 1. **max_len 1024 > 512**: LB Public +0.018 / Private +0.011（Public/Private 一致）。**だが val は b−a で 公式−0.004 / gr−0.008 と「無効〜微減」を出し、二重val が揃って見落とした** → 「512維持」撤回・**最終 max_len 1024**（反復は512で時短）。
> 2. **chunk: token256 > paragraph を LB 確認**（@1024 で +0.009 Public/Private 一致）→ **token256 確定**（g-ronimo のタイは誤り、公式40 の弱い示唆が正しかった）。
> 3. **最良 = token256/max_len1024 = Pub 0.847 / Pri 0.863**（closed-book 比 +0.165/+0.149）。
> 教訓: ①±0.01〜0.02 の小効果は **val では決まらず LB が最終審**（val=40 ノイズ大・g-ronimo off-distribution）。②g-ronimo は被覆律速(retrieval-miss 44%)で embedder/corpus 専用。③v1 は build_context の query バッチ 2000 で CPU RAM OOM(`Killed`)→ 250 に縮小し解決。

> **a の所見（v2 OOM 修正後・wall 55分）**: 公式 0.9625 は 03_01 token256(0.9375) とノイズ内一致＝ハーネスが基準を再現。g-ronimo は 0.558 と低く、recall@5 が 0.825(公式)→0.175(gr) ＝ 一般雑学はこのコーパスで根拠が引けず retrieval-miss 44%。**g-ronimo は retrieval 改善の dynamic range が大きい proxy**。
> 教訓: 初回 v1 は build_context の query バッチ 2000 で CPU RAM OOM（`Killed`）→ 250 に縮小し解決。

## 3. 実行ポリシー（CLAUDE.md §3-bis 準拠）
- **学習・推論は 100% Kaggle T4（push 先）で実行**。ローカル GPU 学習は禁止。
- ローカルは **数秒のドライランのみ**（py_compile / config スケーリング確認 / 出力列チェック）。モデル forward はしない。
- push は回数制限なし（消費は GPU 週30h のみ）→ 配線確認は push で。submit は希少（5/日）。

## 4. 関連
- [[cycle03_2_rag_ablation_list]] — 03_02 = 測定地固め + E2 + B1決着
- [[../../report/03/03_02_measurement_and_maxlen.md]] — スコア・RAG 指標の正本
- [[cycle03_4_chunk_ablation_run]] — 03_01 chunk ablation の push 記録（前段）
