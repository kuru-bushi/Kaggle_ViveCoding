# Cycle 03: RAG 検討項目の網羅リスト（ablation チェックリスト）

> reader を **m2 単独に固定**した上で、RAG（retrieval）の各要素を 1 つずつ動かして val MAP@3 への効果を測る。全体方針は [[cycle03_1_plan]]。
> **読み方**: 各行 = 1 つの ablation。「変数」だけを動かし「固定」は据え置く（1 変更 1 実験、`knowledge/search/04` §7 原則5）。優先度 P0=最初, P1=次, P2=余力。
> **判定**: val=40 では Δ ≤ 0.025（1 問分）は有意でないと扱う。重要項目は val=200（5-fold）で再確認。

最終更新: 2026-05-31

---

## A. 純効果・診断（まず土台を作る）

| # | 検討項目 | 変数 | 固定 | 指標 | 仮説 / 狙い | P |
|---|---|---|---|---|---|---|
| A1 | **RAG on/off**（純 retrieval 効果）| context 有 / 無 | reader=m2, **max_len=512**, corpus, top-5 | val MAP@3 | Cycle 02 の +0.1375 から max_len 効果を除いた**正味の retrieval Δ**を確定（[[cycle03_1_plan]] §2 Step0）| **P0** |
| A2 | **retrieval recall@k 計測**（層別評価）| k=5/10/30/50 | retrieval 構成 | recall@k | 「正解の根拠段落が top-k に入る率」。reader を通す前に retrieval 単体の質を測る。recall が低ければ reader をいくら強くしても天井（`knowledge/search/04` §6）| **P0** |
| A3 | **誤答 4 分類（ASD/誤答解析）** | — | 最良構成の誤答 | 件数分布 | 各誤答を **retrieval-miss / rerank-miss / reader-miss / unanswerable** に分類し「次に効く層」を特定（`knowledge/search/04` §6.3）| **P1** |
| A4 | **train/test context 整合性チェック** | 学習時 context 有/無（推論は常に有）| reader=m2 | val MAP@3 | 推論だけ context を入れて学習に入れないと distribution shift で効果消失。整合の重要度を実測（`knowledge/search/04` 原則4）| P1 |

---

## B. chunk（ジャンクサイズ）— 検索単位の設計

| # | 検討項目 | 変数 | 固定 | 指標 | 仮説 / 狙い | P |
|---|---|---|---|---|---|---|
| B1 | **chunk 長**（ジャンクサイズ）| 90word / 256token / sentence / paragraph | embedder, top-k, reader | recall@k, val | 短文 chunk は局所事実に強く検索精度↑、長文は文脈は豊富だが薄まる。科学 MCQ は局所事実が多い仮説（days は 90word/256tok）| **P1** |
| B2 | **chunk overlap** | overlap 0 / 1sent / 3sent | chunk 長, 他 | recall@k | 境界跨ぎの事実取りこぼし防止。days は 3 sentence overlap | P2 |
| B3 | **chunk への title/section 前置** | text のみ / "title. section. text" | 他 | recall@k | sparse retrieval に固有名詞の手掛かりを与える（既存 `02_rag_ensemble.py` は search_text で連結済）| P2 |

---

## C. retrieval 本体（embedder / sparse / hybrid）

| # | 検討項目 | 変数 | 固定 | 指標 | 仮説 / 狙い | P |
|---|---|---|---|---|---|---|
| C1 | **embedder 入替**（dense）| TF-IDF（基準）/ gte-small / e5-base / bge-base | chunk, top-k, reader | recall@k, val | 本コンペ自前知見では **gte-small が最良級**（Lizhecheng02: 0.851 vs bge 0.822）。盲信せず ablation（[[../02/cycle02_7_rag_improved]] humility note）| **P1** |
| C2 | **sparse の種類** | TF-IDF / BM25 | embedder=同, reader | recall@k, val | BM25 は短query×短chunkで精度↑（2nd/4th place 採用）| P2 |
| C3 | **hybrid（sparse+dense）fusion** | dense単独 / sparse単独 / **RRF 融合** | chunk, reader | recall@k, val | sparse=固有名詞/数値、dense=言い換え、で補完。RRF(k=60) は weight 不要で堅牢（`knowledge/search/04` 原則2、実装 [[../02/cycle02_8_rag_v2_improved_spec.md]] §3）| **P1** |
| C4 | **query 構成** | question のみ / question+5択連結 / 選択肢ごとに別query | retrieval, reader | recall@k, val | 5択を query に混ぜると正解側 chunk を引きやすい一方ノイズも増える。per-option は精度上限↑だが 5× コスト | P2 |

---

## D. reranker（記事に無い・効果サイズ大の本命）

| # | 検討項目 | 変数 | 固定 | 指標 | 仮説 / 狙い | P |
|---|---|---|---|---|---|---|
| D1 | **reranker 有無** | 無し / **bge-reranker-v2-m3** で top-50→top-10 | retrieval, reader | val MAP@3 | recall を上流(top-50)で広く、precision を下流(reranker)で絞る。上位 2nd/4th/6th が明示 reranker、記事 7位は不在＝**最大の空白**（[[../02/cycle02_7_rag_improved]] 改善A）| **P1** |
| D2 | **reranker への投入 top-k** | top-30/50/100 → top-10 | reranker=同 | val | 上流 recall と reranker コストの trade-off | P2 |

---

## E. context 注入（reader への渡し方）

| # | 検討項目 | 変数 | 固定 | 指標 | 仮説 / 狙い | P |
|---|---|---|---|---|---|---|
| E1 | **top-k（注入 chunk 数）** | k=3 / 5 / 10 / 20 | retrieval, reader | val MAP@3 | 少なすぎ=根拠不足、多すぎ=ノイズ/attention希薄化（long-context劣化, arXiv 2510.05381）。最適点を探す | **P1** |
| E2 | **reader max_length / context 長** | 512 / 768 / 1024 | top-k, reader | val MAP@3 | 4th place「512→1024→1280 で steady gain」。ただし diminishing return を見て止める（`knowledge/search/04` 原則3）| **P1** |
| E3 | **context 順序 / dedup** | retrieve順 / score降順 / 重複段落除去 | 他 | val | 重複・近接重複段落が枠を食うのを防ぐ | P2 |
| E4 | **context フォーマット** | `[CTX]..[Q]..[A]` / プレーン連結 / 区切りトークン | 他 | val | DeBERTa への提示形式の感度 | P2 |

---

## F. corpus（コーパス）

| # | 検討項目 | 変数 | 固定 | 指標 | 仮説 / 狙い | P |
|---|---|---|---|---|---|---|
| F1 | **コーパス入替** | MB `all-paraphs-parsed-expanded`(2.1M) / Wikipedia-20230801(bwandowando 6.67M) | retrieval, reader | recall@k, val | 記事の実コーパスは Wikipedia-20230801。数値欠落の少ない方が recall↑の仮説（[[../02/cycle02_7_rag_improved]] 改善D）| P2 |
| F2 | **複数コーパス併用** | 単一 / 2 種を別 context | 他 | val | 1st place は多 dump 併用。再現性 trade-off（必須ではない）| P2 |

---

## 推奨実行順（効果サイズ × 低コスト）

```
P0:  A1 純RAG効果(on/off)  →  A2 recall@k 計測
P1:  E1 top-k  →  E2 context長  →  C1 embedder(TF-IDF→gte-small)  →  D1 reranker
     →  B1 chunk長  →  C3 hybrid(RRF)  →  A3 誤答4分類
P2:  C2/C4/D2/E3/E4/F1/F2 を余力と誤答分類の示唆に応じて
```

- **まず A1/A2**（土台＝純効果と recall の現在地）。
- 次に **reader 側の安い levers（E1 top-k, E2 長さ）** で「今の retrieval をどう渡すと最大化するか」を絞る。
- そのうえで **retrieval 本体（C1 embedder, D1 reranker, C3 hybrid）** に投資。ここが効果サイズ大。
- **A3 誤答 4 分類**を P1 終盤に挟み、残差の主因（retrieval-miss か reader-miss か）で P2 の優先を決める。

> 各 ablation の結果（val Δ・recall・所見）は `report/03_score_report.md` の ablation 表に 1 行ずつ追記する。
> 「効かなかった」も必ず記録（`knowledge/search/04` §7.2 のループ・フォーマット）。

---

## 関連
- [[cycle03_1_plan]] — Cycle 03 全体計画（reader 単純化の根拠・Step0・完了定義）
- [[../02/cycle02_8_rag_v2_improved_spec.md]] — dense/hybrid/reranker の具体実装（C1/C3/D1 の実装はここ）
- [[../02/cycle02_9_why_rag_ensemble_works.md]] — Cycle 02 で RAG が効いた理由（仮説の出発点）
- `knowledge/search/04_rag_build_and_iterate.md` — 層別評価・誤答 4 分類・1変更1実験の原典
- `knowledge/search/02_rag_accuracy_quantitative_impact.md` — 各 lever の定量効果幅
</content>
