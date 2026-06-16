# 03_05 — hybrid (sparse TF-IDF + dense gte-small, RRF融合)

## 概要（最初に読む）

**何をした文書か**: Cycle03 のレバー 03_05「hybrid（TF-IDF と gte-small dense を RRF 融合）」の結果記録。計画は [[../../knowledge/03/cycle03_7_hybrid_corpus_plan]]。

**なぜやったか**: 第1段 retrieval を sparse+dense 融合に替えると、失敗モードが相補的（sparse=固有名詞/数値・dense=言い換え）で recall が上がる、という仮説の検証。現ベスト = 03_04b（TF-IDF→bge-reranker→top5→m2@1024, Public 0.855 / Private 0.871）。

**結論（確定）**: **WASHOUT＝hybrid 不採用・submit 0 本**。ゲートA では融合 w=0.5 が第1段 recall@5 を改善（公式40 0.825→0.875）したが、**ゲートB で reranker を通すと改善は完全に消え、むしろ微減**（post-rerank r@5: 公式200 −0.005 / g-ronimo −0.0096、reader MAP@3 も公式40・g-ronimo とも 03_04 比微減）。**reranker が既に precision/ranking の仕事を担っており、recall@50 が天井（0.94）に達している以上、第1段の dense 融合は冗長**と確定。→ 03_05 は **submit せず 03_07 corpus へ**。

最終更新: 2026-06-15（ゲートB 完了・WASHOUT 確定）。

---

## ロードマップ該当行（§7-bis 再掲）

| NN | レバー | 調整パラメータ（変数・水準） | 仮説 | 証明したいこと |
|---|---|---|---|---|
| 03_05 | hybrid (C3) | 融合重み w_dense {0.0,0.25,0.5,0.75,1.0}（0=sparse/1=dense単独）、RRF定数 k=60 | sparse/dense は失敗モードが相補的→RRF 融合は単独より recall↑。ただし 03_03 で dense≤sparse だったので上積みは限定的かも | ①融合が recall@50/@5 を sparse 単独より上げるか（ゲートA）②その改善が LB MAP@3 で 0.871 を超えるか（ゲートB）。審判=g-ronimo recall+公式40 でふるい→LB で決定 |

## 用語

- **recall@k（proxy）**: 上位 k chunk に gold 解答テキストが語彙一致（thresh0.6）で含まれる割合。**真の gold-passage recall ではなく近似**。0〜1・大きいほど良い。
- **w_dense**: RRF 融合の dense 寄与重み。score(d)=w/(k+rank_dense)+(1−w)/(k+rank_sparse), k=60。w=0 で sparse 単独・w=1 で dense 単独。

---

## ゲートA 結果（push-only / kernel `llm-science-exam-03-05-hybrid-gatea`, wall 84.9分）

> 第1段 retrieval だけを sparse→融合に替え、recall を w 5水準で1 run測定（reader を回さない）。

| w_dense | 公式40 r@5 | 公式40 r@50 | 公式200 r@5 | 公式200 r@50 | g-ronimo r@5 | g-ronimo r@50 |
|---|---|---|---|---|---|---|
| 0.00 (sparse単独) | 0.8250 | 0.9000 | 0.8500 | 0.9400 | 0.1748 | 0.2815 |
| 0.25 | 0.8500 | 0.9000 | 0.9000 | 0.9450 | 0.1874 | 0.2889 |
| **0.50** | **0.8750** | 0.9000 | **0.9150** | 0.9450 | **0.1921** | **0.3008** |
| 0.75 | 0.8500 | 0.9000 | 0.9050 | 0.9450 | 0.1744 | 0.2696 |
| 1.00 (dense単独) | 0.8500 | 0.9000 | 0.8650 | 0.9450 | 0.1529 | 0.2654 |

**VERDICT: PASS**（best 公式40 r@5 = w=0.5, Δ+0.05）。

### 考察（設定基準→予測→事後→情報不足・批判の型）

- **設定基準**: RRF定数 k=60 は定番値（RRF 文献／cycle03_2 §C3）。融合重み5水準は dense/sparse 相補仮説。embedder=gte-small は自前知見で最良級。**※これら出典（論文名・順位・スコア）は一次ソース未確認＝「要出典確認」。捏造で根拠化しない。**
- **事前の言える化**: 中間 w が両端（単独）を recall で上回れば「本タスクも sparse/dense 相補的＝文献どおり」。
- **事後考察**: **w=0.5 が両端を上回った → 本タスクでも sparse/dense は相補的と言える**（dense が言い換え設問を、sparse が固有名詞を、それぞれ別の正解 chunk を top へ運び、融合で top5 に集約された）。03_03 で「dense 単独 ≤ sparse 単独」だったのは事実だが、**「融合」は単独比較とは別問題**で、相補性は確認された。
- **情報不足（断定回避）**: ①これは**語彙 proxy recall** で真の recall ではない。②公式40（n=40, r@5≈0.85 の SE≈0.056）では +0.05 は約1SE＝**単独では有意と言い切れない**。ただし公式200（+0.065, ≈3SE）と g-ronimo（+0.017, SE極小）が同符号で**3 val 一致**なので方向は信頼できる。③**recall@50 が全 w で不変＝reranker が見る pool は変わらない**。よって「**r@5 改善が reranker 後も残るか**」はこの実験では言えない。さらに**ゲートB（reranker+reader 込みの MAP@3）と LB** が必要。
- **次にやるべき（情報補充）**: ゲートB を push し、hybrid(w=0.5)+reranker の公式40/g-ronimo MAP@3 と **rerank 後の recall@5** を、03_04b ベースラインと比較する。改善が残れば 1024+submit、washout なら 03_05 は submit せず 03_07 へ。

---

## ゲートB 結果（push-only / kernel `llm-science-exam-03-05-hybrid-gateb`, wall 390分）

> 1 run で sparse/hybrid 両 arm を bge-reranker(query=prompt) で rerank → **post-rerank recall@5** を arm 別に算出（washout 判定・reader 不要）。さらに hybrid arm で reader@1024 学習し submission.csv 生成（提出はゲート判定後）。

| arm | 公式200 post-rerank r@5 | 公式200 r@1 | g-ronimo r@5 | reader MAP@3 公式40 | reader MAP@3 g-ronimo |
|---|---|---|---|---|---|
| sparse（=03_04b baseline） | 0.8400 | 0.6800 | 0.1902 | (03_04: 0.9875) | (03_04: 0.5645) |
| hybrid (w=0.5) | 0.8350 | 0.6450 | 0.1806 | 0.9750 | 0.5579 |
| **Δ (hybrid−sparse)** | **−0.0050** | −0.0350 | **−0.0096** | −0.0125 | −0.0066 |

**VERDICT: WASHOUT**（off200 Δr@5=−0.005, gron Δr@5=−0.0096＝hybrid が僅かに悪化）。→ **submit 0 本**。

### 考察（型に沿って・washout の機序）

- **設定基準**: ゲートA勝者 w=0.5、RRF k=60、reranker/reader は 03_04b 固定（1変更=第1段のみ）。
- **事前の言える化（advisor 設計）**: recall@50 が同じでも pool の中身は query ごとに違うので washout は保証されない→ post-rerank r@5 で経験的に判定。hybrid>sparse なら submit、≈なら skip。
- **事後考察**: **hybrid は sparse を超えず（むしろ −0.005〜−0.0096）→ washout 確定**。機序: bge-reranker は (query,passage) を独立スコアして並べ替えるので、**pool に正解があれば順序は reranker が決め直す**。第1段 hybrid が r@5（生の検索順）を上げても、reranker がその順序を上書きするため効果が消える。さらに **recall@50（pool 被覆）は hybrid でも上がらない**（gate-A で 0.94 据え置き＝既に天井）ので、reranker に与える「正解を含む確率」は不変。よって **dense 融合は reranker の前段では冗長**。微減は、融合で pool の一部が dense 寄りの無関係 chunk に置き換わり reranker のノイズになったため（proxy は hybrid を過小評価する向きなので、実差はほぼゼロ〜微減と読む）。
- **本タスクとして言えること**: 「03_03 で dense 単独 ≤ sparse」「03_05 で hybrid もゲート通過せず」→ **本コーパス(all-paraphs 2.1M)＋STEM設問では、cross-encoder reranker が precision を握る構成において第1段の embedder/融合は律速でない**。律速は coverage（recall@50 の 6% 取りこぼし）か reader 側。→ 次は coverage を 03_07 で当たる。
- **情報不足（断定の限界）**: 真の gold-passage recall ではなく proxy。ただし3指標（post-rerank r@5 公式/g-ronimo、reader MAP@3）が**揃って非改善**なので「hybrid は採らない」判断は堅い。LB は引く価値が無い（val が揃って非改善＝LB で 0.871 超は期待薄、希少枠を使わない）。
- **副産物**: gte-small の corpus 埋め込み（2.345M×384 fp16, 1.8GB）を kernel output `gte_corpus_emb.npy` に保存（将来 dense が必要なら再利用可）。

---

## 関連
- [[../../knowledge/03/cycle03_7_hybrid_corpus_plan]] — 03_05/03_07 計画（push/submit 方針・考察の型）
- [[03_04_reranker]] — 直前ベスト 03_04b（reranker, 0.855/0.871）
- `kaggle/03_05_hybrid_gateA/` — 本ゲートA コード
