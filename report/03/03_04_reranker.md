# Cycle 03 / 実験 03_04 — reranker (D1) ablation（bge-reranker-v2-m3）

## この文書の概要（最初に読む）

**何をした実験か**: reader=m2・embedder=TF-IDF（03_03 で確定）固定のまま、**TF-IDF top-50 → cross-encoder reranker(bge-reranker-v2-m3) で再ランク → 上位5を reader へ**を入れて精度が上がるか測る。

**結論（暫定 2026-06-09, query変種のLB待ち）**:
- **1本目（rerank クエリ=質問+5択全部）は逆効果**: 公式 recall@5 が **0.825→0.525 に急落**、MAP@3 0.9625→0.9083。cross-encoder が4つの誤答選択肢に惑わされ gold を上位から押し下げた疑い。
- → **2本目（rerank クエリ=質問のみ）を追加検討中**（ユーザー方針「検討要な段階は submit 増やす」）。

設計＝[[../../knowledge/03/cycle03_6_rag_param_optimization]]（03_04 行）。

最終更新: 2026-06-09（1本目 submit 済・LB待ち / 2本目 query=prompt 実行中）

---

## 調整パラメータの表（§7-bis）

| NN | レバー | 調整パラメータ（変数・水準） | 仮説 | 証明したいこと |
|---|---|---|---|---|
| 03_04 | reranker (D1) | **reranker 有無 + rerank クエリ**: 無し(基準) / bge-reranker-v2-m3 (query=full / query=prompt), pool=50 | 本番は TF-IDF の pool recall@50=0.90 と広いのに recall@5=0.825＝上位5に入りきらない根拠がある。cross-encoder で上位へ押し上げれば recall@5↑・reader-miss↓ | reranker で公式40 の recall@5 / reader-miss / MAP@3 が改善するか。審判=公式40+LB。**悪化したら不採用** |

## 実測

| 構成 | official MAP@3 (SE) | recall@1 | recall@5 | g-ronimo | 4-class(公式) | wall | submit | LB |
|---|---|---|---|---|---|---|---|---|
| TF-IDF 基準(03_03) | 0.9625 (±0.021) | 0.650 | **0.825** | 0.5583 | 37/2/1/0 | 55分 | 53258101 | Pub 0.829 |
| **reranker query=full** | 0.9083 (±0.032) | 0.400 | **0.525** ⬇ | 0.5551 | 33/2/**4**/1 | 151分 | 53484350 | PENDING |
| reranker query=prompt | — | — | — | — | — | 🔄実行中 | — | — |

- **query=full は明確に悪化**: recall@1 0.65→0.40、recall@5 0.825→**0.525**、rank-miss 1→4。**reranker が gold を top-5 外へ押し下げた**（pool は同じ50なので recall@50 は 0.90 で不変＝並べ替えだけで悪化）。
- gronimo はほぼ不変（0.5583→0.5551）。被覆律速(recall@50 0.28)で reranker の効く余地が小さい（想定どおり）。
- wall 151分（reranking 289k pair=99分込み）＝**提出可能な範囲**（12h上限に余裕）。

## 仮説の検証状況
- 「reranker で recall@5↑」→ **query=full では逆に大幅低下**。原因の最有力＝**rerank クエリに誤答4択が混ざり cross-encoder を誤誘導**（retrieval は wide net で良いが reranker の精度評価には汚いクエリ）。
- → **query=prompt（質問のみ）で再検証中**。これでも改善しなければ「この pipeline では reranker 不採用」。

## 所見（query=prompt の結果後に確定）
- 現時点では **reranker 不採用が濃厚**（query=full は害）。query=prompt が TF-IDF 基準(recall@5 0.825 / MAP@3 0.9625)を上回れば採用、さもなくば不採用で 03_05 hybrid へ。

## 関連
- [[../../knowledge/03/cycle03_6_rag_param_optimization]] — 03_04 計画（5列表の出所）
- [[03_03_embedder]] — 前段（embedder=TF-IDF 確定、base retrieval）
- `report/03_score_report.md` — Cycle 03 スコア正本
