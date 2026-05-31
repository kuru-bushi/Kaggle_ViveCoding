# Cycle 03 計画: reader を単純化し、RAG の有用性を徹底評価する

> **このサイクルの一文要約**: Cycle 02 で「RAG が効く」ことは分かった（val 0.7958→0.9333）。Cycle 03 は **reader を 1 モデル（m2 単独）に固定して単純化し**、浮いた計算予算を全部 **retrieval（RAG）の系統的 ablation** に投じて「RAG のどの要素がどれだけ効くか」を定量化する。
>
> 関連: Cycle 02 実測 [[../../report/02_score_report.md]] / RAG が効いた理由 [[../02/cycle02_9_why_rag_ensemble_works.md]] / 改善版 RAG 実装 spec [[../02/cycle02_8_rag_v2_improved_spec.md]] / ablation の網羅リスト [[cycle03_2_rag_ablation_list]]

最終更新: 2026-05-31

---

## 0. なぜ「モデルを単純化」するのか（Cycle 02 実測が根拠）

ユーザー指示「Cycle 03 はモデルをよりシンプルに」は、Cycle 02 の実測データが**強く支持**する。

| Cycle 02 構成 | 複雑さ | val MAP@3 | wall |
|---|---|---|---|
| 案① cascade（11 slot・4-stage・TTA 4 view）| **最も複雑** | **0.8750** ← 最下位 | 47.7min |
| f1 ensemble（m1/m2/m3 mean+max）| 中 | 0.9333 | 42.4min |
| **g1 m2 単独 × context** | **最も単純** | **0.9042** | **22.5min** |

- **複雑さは精度に比例しなかった**。最も複雑な cascade が最下位、最も単純な m2 単独が ensemble に肉薄（0.9042 vs 0.9333、差 0.029）。
- ensemble の上積み（+0.029）は **m3(squad2) が run ごとに 0.32〜0.90 と不安定**（fp16 grad_norm=inf, `report/02_score_report.md`）な 3 モデルを混ぜた結果で、**再現性が低い**。
- RAG の効果を測りたいのに、ensemble/cascade の分散が混ざると **「retrieval を変えた効果」と「ensemble のブレ」が切り分けられない**（1 変更 1 実験の原則破り、`knowledge/search/04` §7）。

→ **Cycle 03 の reader = `OpenAssistant/reward-model-deberta-v3-large-v2`（m2）単独に固定**。理由:
1. context 付きで最強かつ最安定（val 0.9042、run 間でブレない）。
2. 単独なので 1 実験 ~10–20min → **多数の ablation を回せる**（RAG 徹底評価の前提）。
3. retrieval だけを動かせば val 差 = retrieval 効果、と clean に読める。
4. m3(squad2) は **fp16 grad_norm=inf の run 間不安定**で除外（context のせいで崩れるのではなく、学習が run ごとに 0.32〜0.90 とブレる＝再現性が低い。`report/02_score_report.md`）。m1(plain) は単独では弱い（除外）。

> ensemble に戻すのは「最良の単一 RAG 構成」が確定してから（Cycle 04 以降）。まず RAG を煮詰める。

---

## 1. Cycle 03 のゴールと完了の定義

**ゴール**: 「RAG のどの要素が MAP@3 をどれだけ動かすか」を、reader 固定の clean ablation で定量化し、**最良の単一 RAG 構成**を 1 つ確定する。

**完了の定義**:
- [ ] Step 0（§2）の **純 RAG 効果**（context on/off, 同 max_len）を val で確定。
- [ ] [[cycle03_2_rag_ablation_list]] の **P0/P1 ablation を一通り**消化し、各々の val Δ を `report/03_score_report.md` に記録。
- [ ] 層別評価（retrieval recall@k）と **誤答 4 分類**（retrieval-miss / rerank-miss / reader-miss / unanswerable）を最低 1 回実施。
- [ ] 最良構成を 1 本 submit して LB を取得（Cycle 02 は val のみで LB 未取得 → Cycle 03 で **val↔LB ギャップも確定**）。
- [ ] R1–R5 で `report/03_score_report.md` を記述。

---

## 2. Step 0（まず最初にやる）: 純 RAG 効果を簡易確認する

> ユーザー要望「まず RAG によってどれだけ精度が向上するかを簡単に確認したい」への直接の答え。

### なぜ Cycle 02 の +0.1375 では不十分か
Cycle 02 の Δ（closed-book 0.7958 → open-book 0.9333）は **max_len も 256→512 に同時変更**しているため、`Δ = retrieval効果 + 長文化効果` の**合算**（`report/02_score_report.md` R4 が明記）。純粋な retrieval 効果ではない。

### Step 0 の設計（1 変数だけ動かす）
reader=m2 固定、**max_len=512 で固定**、corpus/retrieval を Cycle 02 と同一にして、**context の有無だけ**を変える 2 ラン:

| ラン | context | max_len | corpus/retrieval | reader | 測る |
|---|---|---|---|---|---|
| s0-off | **無し（closed-book）** | 512 | — | m2 | closed-book 基準（max_len 統制済）|
| s0-on | TF-IDF top-5 | 512 | MB 270K/2.1M | m2 | open-book |

→ **純 retrieval Δ = s0-on − s0-off**（max_len 統制済）。これが「RAG だけで何点上がるか」の正味の答え。
- 既存 `kaggle/02_rag_m2_only/`（s0-on 相当, val 0.9042）を流用、closed-book 版（s0-off）を 1 本作るだけ。
- コスト: 各 ~20min（うち TF-IDF fit が ~10min 支配的）。**まずこの 1 Δ を出してから**詳細 ablation（§3）に入る。

---

## 3. 進め方（ablation を回す順序）

1. **Step 0**（§2）で純 RAG Δ を確定。
2. [[cycle03_2_rag_ablation_list]] を **効果サイズ × 低コスト順**（P0→P1→P2）に消化。1 ラン 1 変数。
3. 各ランの val MAP@3 + retrieval recall を `report/03_score_report.md` の ablation 表に追記。
4. P0/P1 が出揃ったら **誤答 4 分類**で「次に効く層」を特定（retrieval-miss が多い→corpus/embedder、rerank-miss→reranker、reader-miss→context長/format）。
5. 最良構成を 1 本 submit → LB 取得 → val↔LB ギャップ確定 → R1–R5。

> 実行は全て Kaggle Notebook（`CLAUDE.md` 学習ルール: ローカル GPU 学習しない、push は日次無制限・submit のみ希少）。ローカルは retrieval 部分（recall 計測・TF-IDF/embed の数行ドライラン）だけ。

---

## 4. 想定する提出ファイル（確定は ablation 後）

| # | submit dir 案 | 構成 | 位置付け |
|---|---|---|---|
| h0 | （submit せず val のみ）| m2 単独 closed-book, max_len 512 | Step 0 対照 |
| h1 | `submit/03_rag_best_single/` | m2 単独 × 最良 retrieval（ablation 勝者）| **Cycle 03 本命・LB 取得** |

→ Cycle 02 は LB 未取得なので、h1 が **Cycle 02 系（val 0.93 台）で初の LB 値**になる。val↔LB ギャップを Cycle 01（val が +0.08〜0.11 楽観）と比較する。

---

## 5. リスク / 注意

| リスク | 対応 |
|---|---|
| ablation が多すぎて submit 枠（1/日）を食う | **ablation は val で判定**、submit は最良 1 本だけ。push は無制限なので val はいくらでも取れる |
| val=40 が小さく ablation の Δ がノイズに埋もれる | Δ が ±0.025（1 問分）以下の差は「有意でない」と扱う。重要 ablation は **5-fold（val=200 フル）化**を検討（R1 で val 設計を明記）|
| TF-IDF fit 10min が毎回かかり ablation が遅い | retrieval 結果（top-k 段落 id）を**事前計算して Kaggle Dataset 化**し、reader 学習だけ回す構成にすると 1 ラン数分 |
| m2 単独だと天井が ensemble より低い | 本サイクルの目的は **RAG 評価**であって最高スコアではない。最高スコアは Cycle 04 で最良 RAG × ensemble に戻して取りに行く |

---

## 6. 関連
- [[cycle03_2_rag_ablation_list]] — **RAG 検討項目の網羅リスト**（chunk size / embedder / top-k / hybrid / reranker / context長 / 誤答解析 …）
- [[../02/cycle02_9_why_rag_ensemble_works.md]] — Cycle 02 で RAG が効いた理由（本計画の出発点）
- [[../02/cycle02_8_rag_v2_improved_spec.md]] — dense/hybrid/reranker の実装 spec（Cycle 03 の ablation 実装はここを流用）
- [[../../report/02_score_report.md]] — Cycle 02 実測（単純化の根拠データ）
- `knowledge/search/04_rag_build_and_iterate.md` — RAG 改善ループ・層別評価・誤答 4 分類の原典
</content>
