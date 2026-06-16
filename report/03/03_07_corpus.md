# 03_07 — corpus (F1) recall@50 ゲート

## 概要（最初に読む）

**何の文書か**: corpus 入替（現 STEM 270K → full-wiki 6.5M記事）が **coverage=recall@50** を上げるかを測る安価なゲートの記録。計画 [[../../knowledge/03/cycle03_7_hybrid_corpus_plan]]。

**なぜ recall@50 一本か（advisor 2026-06-15）**: corpus 入替が動かせるのは coverage（gold が pool に入るか）のみ。下流の rank/precision は reranker が握り、03_05 で第1段 retrieval は律速でないと確定済み。よって recall@50 が現コーパスを有意に超えなければ corpus 入替は無価値＝submit 0 本。

**結論（現時点）**: **STEM ベースライン確定**（公式 recall@50=0.945, g-ronimo 0.283）。**full-wiki(bwandowando 20230801, 17.87M chunk) は in-kernel で OOM・測定できず**（30GB RAM に TF-IDF 行列が載らない。streaming build でも全行列保持のため800万chunkで Killed）。真の数値取得には streaming-retrieval（全行列を作らず running top-50 のみ保持）への書き直しが必要。**期待値は低い**（STEM 既に 0.945＝伸びしろ最大5.5%、かつ 17.87M の非STEM chunk による希釈リスク、reranker が ranking を握る）。→ **ユーザー判断（streaming書き直し vs Cycle03 締め）**。

最終更新: 2026-06-15。

---

## ロードマップ該当行（§7-bis 再掲）

| NN | レバー | 調整パラメータ（変数・水準） | 仮説 | 証明したいこと |
|---|---|---|---|---|
| 03_07 | corpus (F1) | 検索コーパス: all-paraphs 2.1M(基準) / full-wiki 20230801(bwandowando 6.5M記事→17.87M chunk) | コーパス拡張で「コーパスに無い事実」が減り検索漏れ↓。ただし本番は既に recall@50≈0.945 で伸びしろ小 | 拡張が official recall@50 を有意(>0.01)に上げるか＝coverage が本番の律速か。審判=official recall@50（>ノイズ0.025）→ PASS なら LB |

## 用語
- **recall@50（proxy）**: 上位50 chunk に gold 解答テキストが語彙一致(thresh0.6)で含まれる割合。真の gold-passage recall の近似。
- **希釈(dilution)**: 広いコーパスの無関係段落が STEM 設問の上位を奪い recall を下げる現象。

---

## 結果

> STEM(現コーパス) を full-wiki と**同一 HashingVectorizer(2^20, ngram1-2) パイプライン**で測定（hashing衝突の交絡を除く公平比較のため）。CPU のみ＝GPU 週次枠を消費しない。

| corpus | #chunks | 公式40 r@5 | 公式40 r@50 | 公式200 r@5 | 公式200 r@50 | g-ronimo r@5 | g-ronimo r@50 |
|---|---|---|---|---|---|---|---|
| STEM(270K, 現) | 2,345,229 | 0.800 | 0.900 | 0.870 | **0.945** | 0.172 | 0.283 |
| full-wiki(20230801) | 17,872,813 | — | — | — | **OOM 測定不能** | — | — |

- **STEM baseline は gate-A(03_05) と整合**（公式200 r@50=0.945, g-ronimo 0.283）＝測定器は妥当。
- **full-wiki は3度 push して全て OOM**: v1 glob バグ(dir 誤マッチ) → v2 全 texts 保持で Killed(17.87M) → v3 streaming build でも 800万 chunk 時点で Killed。

### 考察（型に沿って）

- **設定基準**: full-wiki=bwandowando 20230801（記事7位の実コーパス系列。※「7位採用」は一次出典未確認＝要出典確認）。chunk=token256（現行確定値）。
- **事前の言える化**: full-wiki r@50 > STEM+0.01 → coverage 律速＝広いコーパス有利／≈STEM → coverage 非律速／<STEM → 希釈（厳選STEM優位）。
- **事後考察（測定不能の扱い・情報不足の型）**: **full-wiki r@50 は in-kernel で測れなかった（OOM）。よって「coverage が律速か」は言い切れない。** 原因は計測手法の限界（17.87M chunk × ngram(1,2) nnz≈400 → TF-IDF 行列 ~80GB規模 > 30GB RAM。行列materialize 方式では原理的に不可）。**追加で必要な情報/手段**: ①全行列を作らない streaming-retrieval（コーパスをバッチで流し running top-50 のみ保持）への書き直し、または ②オフラインで index 構築→dataset 化。
- **批判的判断（やる価値の評価）**: ただし測れたとしても**期待値は低い**と複数の証拠が示唆する — ①STEM の official recall@50 が既に 0.945＝**伸びしろは最大5.5%**（proxy は paraphrase を miss と過大計上するので実際さらに小）②17.87M の大半が非STEM chunk＝**希釈で逆に下がる**現実的リスク ③03_05 で「第1段 retrieval は律速でない（reranker が ranking を握り recall@50 天井）」と確定。→ **コスト（streaming 書き直し+長時間 run）に対し上積み期待が乏しい**。
- **結論候補**: 「coverage は in-kernel で測定困難。STEM(0.945) からの上積み期待は小さく希釈リスクが上回る公算 → corpus 据え置き(all-paraphs)」が現時点の妥当な暫定。確定には streaming-retrieval での実測が要る（やるなら）。

---

## 関連
- [[../../knowledge/03/cycle03_7_hybrid_corpus_plan]] — 03_05/03_07 計画
- [[03_05_hybrid]] — 第1段 retrieval は律速でないと示した直前の結果（本ゲートの前提）
- `kaggle/03_07_corpus_gate/` — 本ゲート コード（v3=streaming build、なお OOM）
