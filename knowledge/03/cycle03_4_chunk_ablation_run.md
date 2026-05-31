# Cycle 03: chunk size ablation — push 記録と実行ログ

> **このファイルの役割**: Cycle 03 で **Kaggle に push した chunk-size ablation 3 本**の内容・目的・実行状況を記録する（push したものの単一記録）。スコアの正本は [[../../report/03_score_report.md]]、設計は [[cycle03_2_rag_ablation_list]] の B1。

最終更新: 2026-05-31

---

## 0. 目的（最重要）— これは RAG の検討である

本 ablation の目的は **RAG（retrieval-augmented）の有用性を評価すること**、その中でも **「chunk size（検索の分割単位）を変えると精度がどう変わるか」（[[cycle03_2_rag_ablation_list]] B1）** を切り出して測ること。

- Cycle 03 全体の方針: **reader を m2 単独に固定して単純化し、浮いた予算を RAG の系統 ablation に投じる**（[[cycle03_1_plan]]）。複雑な ensemble/cascade は使わない（Cycle 02 で「複雑さ≠精度」が判明したため）。
- Step 0 で「RAG は効く（純効果 +0.1167）」を統制実験で確認済（[[../../report/03_score_report.md]]）。本 run はその次の問い **「RAG の chunk size をどう設計すれば retrieval が良くなるか」** に答える。
- **1 変数 ablation**: chunk size 以外（reader / retriever / top-k / max_len / split）は全モード固定。LB/val 差は chunk size のみに帰属する。

---

## 1. push した 3 本（reader = m2 単独・chunk のみ可変）

| kernel id | CHUNK_MODE | chunk 粒度 | dir |
|---|---|---|---|
| `kunihiro1997/llm-science-exam-03-chunk-sentence` | `sentence` | 文単位（最小）| `kaggle/03_chunk_sentence/` |
| `kunihiro1997/llm-science-exam-03-chunk-token256` | `token256` | ~256token(≈200word) 窓（中）| `kaggle/03_chunk_token256/` |
| `kunihiro1997/llm-science-exam-03-chunk-paragraph` | `paragraph` | 段落そのまま（最大・Cycle02 相当）| `kaggle/03_chunk_paragraph/` |

### 全モード共通の固定条件（chunk 以外は同一）
- **reader**: `OpenAssistant/reward-model-deberta-v3-large-v2`（= Cycle 01 最良 single の m2）**1 モデルのみ**。ensemble/cascade なし。
- **retriever**: TF-IDF（1-2gram, max_features=2,000,000）on コーパス `search_text`。
- **コーパス**: `mbanaei/all-paraphs-parsed-expanded`（2.1M 段落, title/section/text）。chunk mode に応じ `rechunk_corpus()` で段落を再分割。
- **context**: top-5 chunk を連結（max 1800字）。**recall 計測用に top-50 もプール取得**。
- **reader 学習**: max_len 512 / 3 epoch / lr 1e-5 / bs2×accum8 / fp16 / 80-20 split SEED=42（val=40）。
- **train/test 両方に context 注入**（train-test consistency）。
- dataset_sources: m2 重み + コーパスの 2 つだけ（m1/m3 は載せない）。

### 各 Notebook が出力する評価指標（ユーザー要望「主要指標を全部」）
val=40（labeled hold-out）で in-notebook 算出 → kernel ログ + `analysis_<mode>.csv`:
- **reader/E2E**: MAP@3（公式）/ Top1 Acc / Top3 Hit / MRR
- **retrieval**: recall@{1,5,10,20,50}（proxy: 正解選択肢の内容語が chunk に 60%以上含まれるか。chunk mode 間の**相対比較**用）
- **誤答 4 分類**: correct / reader-miss（根拠ありで誤答）/ rank-miss（pool 内だが top-k 外）/ retrieval-miss（pool にも無し）
- ⚠️ 指標・解析は **labeled val のみ**。Kaggle test はラベル隠匿のため算出不可（test は submission.csv のみ）。

---

## 2. 実行状況（2026-05-31 更新）

| # | kernel | #chunks | val MAP@3 | recall@5 | retr-miss | submit | LB |
|---|---|---|---|---|---|---|---|
| c1 | 03-chunk-sentence | 9.60M | 0.9208 | 0.500 | 3（retrieval-miss）| ✅ 53214323 | PENDING |
| c2 | **03-chunk-token256** | 2.35M | **0.9375** | **0.825** | 0 | ✅ 53214329 | PENDING |
| c3 | 03-chunk-paragraph2 | 2.10M | 0.9042 | 0.825 | 0（但 reader-miss 5）| ✅ 53215723 | PENDING |

**確定所見**: val MAP@3 は **中粒度 token256(0.9375) > sentence(0.9208) > paragraph(0.9042)** の U 字。小さすぎ=retrieval が引けない(sentence recall@5 0.500, retrieval-miss 3)、大きすぎ=reader が長文に希釈される(paragraph reader-miss 5)。**token256 が両者のバランスで最良**。3 本とも submit 済（LB 採点待ち）。詳細・誤答分類は `report/03_score_report.md` B1。

- **Kaggle 制限にヒット（2 件）**:
  1. **同時 GPU セッション最大 2 本** → 初回 c3 push が `Maximum batch GPU session count of 2 reached` で弾かれた。
  2. その後スロットが空いても c3 push が **`Notebook not found` を 30 回連続**で失敗。原因＝**初回 GPU 上限エラーで slug `03-chunk-paragraph` が中途半端に予約され、CREATE 不能な状態**に（`kernels list` にも 404 にも出ず＝未作成だが新規作成も拒否）。c1/c2 は同一構成で正常作成できたため構成バグではない。
  - → **対処: 新 id `kunihiro1997/llm-science-exam-03-chunk-paragraph2`（title も paragraph2）で再 push し成功**。中身・目的は同一（CHUNK_MODE=paragraph）、slug のみ変更。完了待ち→submit を監視中。
  - 教訓: **push が GPU 上限で弾かれた kernel id は焼き付く可能性 → 別 id で作り直すのが確実**。また submit 監視は 404 の "Client Error" を ERROR と誤判定しないよう、終端判定は `KernelWorkerStatus.COMPLETE/ERROR` の厳密一致にする。
- その他の Kaggle 制限: GPU 週 ~30h（最希少資源, push 回数自体は無制限）/ 1 セッション最大 12h / submit はコンペ 5/日。
- submit 方針: **3 本とも今日 submit**（ユーザー指示。自主 1/日ガードは override、Kaggle 5/日枠内）。c1/c2 は submit 済、c3 は復旧後に submit。
- **暫定所見**: token256（中粒度）が sentence（過分割）を recall・val とも上回る。詳細は `report/03_score_report.md` の B1 表。

---

## 3. 期待と読み筋（結果が出たら report/03 に転記）
- 仮説（B1）: 科学 MCQ は局所事実を問うことが多く、**短い chunk ほど retrieval recall が上がる**（days も 90word/256token を採用）。sentence < token256 < paragraph の順で recall が変化するか。
- 見方: まず **recall@k が chunk mode でどう動いたか**（retrieval 単体の質）→ 次に **val MAP@3**（reader 込み）→ **誤答 4 分類**で「retrieval-miss が減ったか / reader-miss に移ったか」。
- 注意: val=40 はノイズ大。chunk 間の val 差が ±0.025 以内なら有意でない扱い。recall は proxy なので絶対値でなく相対で読む。

## 4. 関連
- [[cycle03_1_plan]] — Cycle 03 方針（reader 単純化 + RAG 徹底評価）
- [[cycle03_2_rag_ablation_list]] — 検討項目の重要度ランキング（本 run = B1）
- [[cycle03_3_rag_settings_story]] — RAG 設定の通読解説
- [[../../report/03_score_report.md]] — スコア正本（Step 0 + 本 chunk 結果）
- `kaggle/03_chunk_{sentence,token256,paragraph}/` — push したコード
</content>
