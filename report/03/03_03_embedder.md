# Cycle 03 / 実験 03_03 — embedder (C1) ablation（検索モデル: TF-IDF → dense）

## この文書の概要（最初に読む）

**何をした実験か**: reader=m2 固定のまま、RAG の**検索モデル（embedder）**だけを TF-IDF（sparse）から dense（gte-small / e5-base-v2 / bge-base）に差し替え、val と LB がどう変わるか測る。chunk=token256 / max_len=512 は 03_02 の勝者を引き継ぎ固定。**embedder は RAG パラメータであり LLM ではない**（LLM=reader は不変）。

**なぜやったか（仮定）**: dense は語彙ミスマッチ（言い換え・同義語）を救うので TF-IDF より recall↑、精度↑のはず。加えて本段は **g-ronimo の LB 較正ゲート**（g-ronimo は LB 予測 0勝2敗なので、ここで LB と一致するか確かめてから以降の信用度を決める）。

**結論（暫定・2026-06-07, e5/bge の LB 待ち）**:
- **e5-base が official val 最高（0.9750, 38/40正解）**。gte-small は TF-IDF と同値（0.9625）。
- **g-ronimo と official で順位が食い違う**（g-ronimo: gte>tfidf>e5 / official: e5>tfidf=gte）→ **どちらが正しいかは LB で決める**。
- LB（着地分）: gte-small Public 0.835（TF-IDF/512 0.829 比 +0.006）。**e5 の LB が最重要データ点**（official 最高が LB でも勝つか）。

設計＝[[../../knowledge/03/cycle03_6_rag_param_optimization]]（03_03 行）。push 記録＝同 cycle03_6。

最終更新: 2026-06-07（gte LB 着地・e5 は submit が Kaggle API 障害で保留・bge 実行中）

> ⚠️ **e5/bge は LB 取得不可（kernel が長時間で失敗扱い）**: 2026-06-08 の切り分けで、**gte-small(104分) の再submitは成功・e5(623分)/bge(707分) は 400** と判明。submission API は正常で、**e5/bge 固有の問題＝Kaggle がセッションを正常完了と記録していない**（dense 768次元の 2.35M 埋め込みが重く、bge は 720分上限の13分手前）。**日次上限でも API 障害でもないのでリトライ/翌日でも通らない**。→ この run から e5/bge の LB は取れない。取るには **埋め込みを事前計算してKaggle dataset化し、提出kernelは index ロードのみで高速完了させる**再設計が必要。

---

## 用語（03_02 と共通・要点のみ）
- **embedder**: 質問とコーパス2.35M段落をベクトル化し関連段落を引く検索モデル（≠回答する LLM）。dense は文の意味ベクトル。
- **official val=40**（STEM・本番に近い・SE±0.017〜0.027）/ **g-ronimo 大val=5389**（一般雑学・SE±0.005・off-distribution・retrieval-miss 44%）。
- **MAP@3 等は無次元 0〜1・大きいほど良い**。recall@k は proxy（近似）。LB=本番（Public 即時 / Private 最終）。

## 調整パラメータの表（§7-bis 固定フォーマット・該当行）

| NN | レバー | 調整パラメータ（変数・水準） | 仮説 | 証明したいこと |
|---|---|---|---|---|
| 03_03 | embedder (C1) | **埋め込みモデル**: TF-IDF(基準) / gte-small / e5-base-v2 / bge-base | dense は語彙ミスマッチ（言い換え・同義語）を救い recall↑。ただし本番(STEM)は既に recall@5=0.825 で上げ幅は小さいかも | ①dense は recall を TF-IDF より上げるか ②**その改善が公式40+LB に転移するか＝g-ronimo の較正ゲート**（審判=公式40+LB、g-ronimo は参考） |

## 実測（val はログ・LB は submit）

| embedder | dim | official MAP@3 (SE) | g-ronimo MAP@3 (SE) | recall@5 公/gr | wall | submit | Public | Private |
|---|---|---|---|---|---|---|---|---|
| TF-IDF（基準, 03_02流用）| — | 0.9625 (±0.021) | 0.5583 (±0.005) | 0.825/0.175 | 55分 | 53258101 | 0.829 | 0.851 |
| gte-small | 384 | 0.9625 (±0.021) | **0.5628** (±0.005) | 0.850/0.153 | 104分 | 53425855 | 0.835 | 0.847 |
| **e5-base-v2** | 768 | **0.9750** (±0.017) | 0.5570 (±0.005) | 0.825/0.162 | **623分** | (保留:API400) | PENDING | — |
| bge-base | 768 | 0.9625 (±0.028) | 0.5559 (±0.005) | **0.875**/0.161 | **707分** | (保留:API400) | PENDING | — |

- **official MAP@3 最高 = e5-base 0.9750**（Top1=0.95, 38/40正解）。TF-IDF/gte/bge は横並び 0.9625。e5 の +0.0125 は SE±0.017 で約0.7SE＝**official40 では有意と言えないが最高**。
- **official recall@5 最高 = bge-base 0.875**（tfidf 0.825 / gte 0.850 / e5 0.825）＝**検索の引きは bge が最良**だが MAP@3 は e5 に及ばず（引けても reader が活かしきれず）。
- **g-ronimo 最高 = gte-small 0.5628**（e5 0.5570 / bge 0.5559 はむしろ最下位群）。**official と g-ronimo で順位が真逆**。
- **dense の recall proxy は TF-IDF と同等〜やや下**（語彙一致ベースの proxy が dense の意味検索を過小評価しうる）。
- **wall（コスト）**: 768次元 dense は **e5 623分 / bge 707分（10〜12時間）＝極めて重い**（gte 384次元 104分、TF-IDF 55分）。**dense 768 は反復に全く不向き、最終構成で僅かに勝てる時のみ**。

## ⚠️ 提出できなかった run（submit 不可一覧）

| run | kernel | wall | 出力 | LB | 理由 |
|---|---|---|---|---|---|
| e5-base | `03-03-emb-e5-base` v1 | **623分** | submission.csv 取得済 | ❌ 提出不可 | 実行が長すぎ Kaggle がセッションを正常完了と記録せず → submit=400 |
| bge-base | `03-03-emb-bge-base` v1 | **707分**（720分上限の13分手前）| submission.csv 取得済 | ❌ 提出不可 | 同上 |

- **切り分け根拠**: 2026-06-08 に **gte-small(104分) を再 submit したら成功**、e5/bge は 400 → submission API は正常で **e5/bge 固有の「長時間 run 失敗扱い」**と確定。**リトライ/翌日でも通らない**（日次上限でも API 障害でもない）。
- **教訓（CLAUDE.md §4-2 に明文化）**: 実行が長すぎた run は **submit を試みずスキップ**。dense の重い埋め込みは **事前計算→dataset 化→提出kernelは高速ロードのみ**にする。
- → 本段の embedder 判定は **submit できた gte-small(LB 0.835) と基準 TF-IDF(0.829) のみ**で行う（e5/bge は val のみ・LB 欠測）。

## g-ronimo 較正（本段の主目的）

| 比較軸 | 順位 |
|---|---|
| g-ronimo val | gte (0.5628) > tfidf (0.5583) > e5 (0.5570) > bge (0.5559) |
| official val (MAP@3) | e5 (0.975) > tfidf = gte = bge (0.9625) |
| official recall@5 | bge (0.875) > gte (0.850) > tfidf = e5 (0.825) |
| LB Public（着地分）| gte 0.835 > tfidf 0.829（e5/bge PENDING）|

- **3指標がてんでバラバラ**: g-ronimo は gte 推し、official-MAP@3 は e5 推し、official-recall は bge 推し。**embedder 変更は指標間で一貫した勝者を作らない**＝効果が小さくノイズに埋もれている兆候。
- g-ronimo は **gte>tfidf は当てた**（LB も gte>tfidf）が、official 最高の **e5 を最下位評価** → やはり off-distribution。
- **e5/bge の LB がこの較正の決め手**（Kaggle 障害で PENDING）。e5 LB が高ければ official-MAP@3 が正しく g-ronimo は信用不可、e5 LB が gte/tfidf 並みなら「dense は high-cost low-return」が確定。→ **LB 着地後に確定記入**。

## 仮説の検証状況（暫定）
- 「dense が recall↑で精度↑」→ **部分的**。e5 は official で最高だが g-ronimo・proxy recall では伸びず。gte は TF-IDF と同等。**明確な大勝ちは無く LB 待ち**。

## 所見（確定 2026-06-08）

**結論: embedder = TF-IDF 据え置き**（dense への変更を採用しない）。
- **gte-small（提出できた唯一の dense）は LB で TF-IDF と同等**（Public 0.835 vs 0.829・Private 0.847 vs 0.851）＝dense にしても LB は上がらない。
- **e5/bge は LB 取得不可**（実行 623/707分で Kaggle が失敗扱い、submit=400 恒久）。e5 の official 0.975 は SE±0.017 で約0.7SE＝**ノイズ内**かつ**g-ronimo は e5 を最下位評価**＝「e5 が真に良い」証拠は弱い。LB で確認できない以上、採用根拠にできない。
- **dense 768 は in-kernel 埋め込み 10〜12h で実行破綻**＝反復にも最終構成にも実用的でない（採るなら埋め込み事前計算の再設計が前提で、見込み薄のため非実施）。
- **仮説「dense が recall↑で精度↑」は本タスクでは支持されず**: 本番(STEM)は既に retrieval-miss=0・recall@5=0.825 と検索が足りており、dense の言い換え救済が効く余地が小さい（被覆律速の g-ronimo でしか dense の差が出ない＝off-distribution）。
- → **次段 03_04 reranker 以降も base retrieval は TF-IDF（token256, top-50 プール）**で進める。

> 較正の収穫: g-ronimo は gte>tfidf は当てたが e5 を誤評価 → **g-ronimo は embedder でも全面信用はできない**。retrieval 系の最終判定は引き続き公式40+LB を主審にする。

> 真の gold-passage recall で見れば dense が有利な可能性は残る（proxy recall は語彙一致ベースで dense 過小評価）が、LB が上がらない以上、本コンペでの実利は無いと判断。

## 関連
- [[../../knowledge/03/cycle03_6_rag_param_optimization]] — 03_03 の計画（5列表の出所）
- [[03_02_measurement_and_maxlen]] — 引き継いだ既定（chunk=token256 / max_len、二重val 方法論）
- `report/03_score_report.md` — Cycle 03 スコア正本
