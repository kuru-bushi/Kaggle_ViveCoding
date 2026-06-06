# Cycle 03 後半 — RAG パラメータ最適化 計画書（03_03〜）

## この文書の概要（最初に読む）

**何の計画か**: reader を m2 単独に固定したまま、RAG（retrieval）のパラメータを 1 つずつ調整して LB（本番）精度を積む、03_03 以降の段階計画。現在の最良は **token256 / max_len 1024 = Public 0.847 / Private 0.863**（03_02）。ここからの上積みを狙う。

**進め方（ユーザー決定 2026-06-06）= LB アンカー方式 + 毎回 submit**:
- **val（公式40 + g-ronimo大val）は各 push のログから submit 不要で読める** → ダメな候補をふるい落とし・仮説を作る役。
- **勝者の決定は LB**。`submit` してスコアを出す（5/日枠）。03_02 で「±0.01〜0.02 の小効果は val では判定できず LB だけ正解」と実証済みなので、**最終判定は必ず LB**。
- **g-ronimo は LB 予測 0勝2敗**（chunk=盲目・max_len=符号誤り）→ **03_03 embedder で1回 LB 較正に通すまで自動操縦させない**。

**ゴール（大命題）**: token256/max_len1024 から retrieval 側だけで精度を積めるか。本番(STEM)で効くのは **precision/ranking 系（reranker・embedder）か coverage 系（corpus）か**を切り分ける。

**GraphRAG**: Cycle 03 では **skip**（コーパスに無い事実は足せず本番のボトルネックを外す。[[../13_rag_vs_graphrag_decision_guide]] 参照）。**導入検討は Cycle 04** で行う。

設計の出所＝[[cycle03_2_rag_ablation_list]]（重要度ランキング）。直前の確定結果＝[[../../report/03/03_02_measurement_and_maxlen]]。

最終更新: 2026-06-06（計画確定・03_03 着手前）

---

## 用語・前提

- **push**（無制限・GPU 週30hのみ消費）: Kaggle T4 で実行し **val スコアをログ出力**（submit 不要で val が読める）。
- **submit**（希少・5本/日）: 出力 csv を LB 採点。**勝者候補の決着に使う**。⚠️ submit が**実際に採点されるか毎回確認**（03_01 は COMPLETE でも無得点だった）。
- **公式 val=40**（STEM・本番に近いがノイズ ±0.027）/ **g-ronimo 大val=5389**（一般雑学・ノイズ ±0.003 だが分布ズレ・retrieval-miss 44%）。
- 固定: reader=m2 単独、学習は公式160のみ（g-ronimo は eval 専用）、chunk=token256、**反復は max_len 512（速い）・最終候補のみ 1024（2.6×）**。

## 段階ロードマップ（固定フォーマット §7-bis）

| NN | レバー | 調整パラメータ（変数・水準） | 仮説 | 証明したいこと |
|---|---|---|---|---|
| **03_03** | embedder (C1) | **埋め込みモデル**: TF-IDF(基準) / gte-small / e5-base / bge-base | dense は語彙ミスマッチ（言い換え・同義語）を救い recall↑。特に g-ronimo の被覆 floor を押し上げる。ただし本番(STEM)は既に recall@5=0.825 で上げ幅は小さいかも | ①dense は g-ronimo recall を TF-IDF より上げるか ②**その改善が公式40+LB に転移するか＝g-ronimo の較正ゲート**（転移しなければ以降 g-ronimo を信用しない）。審判=g-ronimo+公式40 でふるい→**LB で決定** |
| **03_04** | reranker (D1) | **reranker 有無 + pool**: 無し / bge-reranker-v2-m3（pool top-30/50/100→上位） | 本番は recall@50=0.90 と pool は良いのに recall@5=0.825＝上位5に入りきらない根拠がある。cross-encoder が上位へ押し上げ reader-miss も緩和。**precision系＝本番ボトルネック直撃の本命** | reranker で公式40 の recall@5 / reader-miss / MAP@3 が改善するか。審判=**公式40+LB**（g-ronimo は pool recall0.28 で限定）。理論支持強→**悪化しなければ採用** |
| **03_05** | hybrid (C2/C3) | **検索方式 + sparse種別**: dense単独 / sparse単独 / **RRF融合**、BM25 vs TF-IDF | sparse=固有名詞/数値、dense=言い換え、で**失敗モードが相補的**→RRF 融合は単独より recall↑ | RRF が dense単独・sparse単独より recall/MAP@3 を上げるか（相補性）。審判=g-ronimo+公式40→**LB 確認**。**上回らなければ単独採用** |
| **03_06** | top-k (E1) | **top_k**: 2 / 3 / 5 / 10 / 20 | 少=根拠不足/多=ノイズ希釈。03_02 で「後半 chunk は希釈気味」を観測→**top-5 はやや多く減らせる**可能性 | k の最適点。⚠️ **val 解像不能の見込み**→公式40 で当たり付け・**LB で決定**。理論（希釈）から「減らして悪化しなければ減らす」（推論も速化） |
| **03_07** | corpus (F1) ※効果が見込めれば | **検索コーパス**: 現行 all-paraphs / Wikipedia-20230801 / +cdeotte | コーパス拡張で「コーパスに無い事実」が減り retrieval-miss↓。**ただし本番は既に retrieval-miss=0**→本番への効きは小さい懸念 | 拡張が**公式40/LB** の retrieval-miss/MAP@3 を下げるか＝coverage が本番の律速か否か。審判=**LB**。g-ronimo↓でも LB 不動なら深追いしない |

> **最後に**: 勝ち構成を全部入れた最終 run を **max_len 1024** で1本 → LB で確定。

## 実行の運用（GPU 予算・日次サイクル）

- **GPU 30h/週が唯一の有限資源**。512 で 1 run ≈ 55分 → **5本/日 ≈ 4.6h/日 ＝ 週5〜6日が上限**。1024 仕上げは 2.6×。
- **embedder は二段構え**（dense は 2.1M 埋め込みに時間）: ①各 embedder で **FAISS index を1回構築→Kaggle dataset/kernel output 化**（再利用）→ ②ablation run は index を load するだけ。
- **日次**: 候補を 2〜5 本 push → ログから val を読む（submit 消費なし）→ 候補を **submit して LB**（採点確認）→ 結果で次段へ。
- **submit 予算は段階ごとに可変（ユーザー指示 2026-06-06）**: より検討が必要な段階は submit を増やす（5/日枠内）。特に **val で解像できないレバー（top-k(E1) のように細かく振りたいもの）は LB を多投して決める**。逆に val で決着する段階は submit を絞る。各段で何本 submit したかを記録に残す。
- **report は submit 完了ごとに作成（ユーザー指示 2026-06-06）**: 各段の結果は `report/03/03_NN_*.md` に 1 実験 1 ファイルで、**§7-bis の5列表（該当行）を再掲**して記録。LB 着地で順次追記。

## 推奨パラメータ概要（★計画完了時に §7-ter で記入する — 現時点プレースホルダ）

> 03_03〜03_07 を走り終えたら、ここに**採用すべき最終パラメータ一覧（測定/理論の別つき）**と、**誤答4分類で切り分けた「どの失敗にどのレバーが効いたか」**を記入する。現時点の暫定:

| パラメータ | 暫定採用値 | 根拠（測定/理論） | 状態 |
|---|---|---|---|
| chunk | token256 | LB 測定（03_02, +0.009） | 確定 |
| max_len | 最終 1024 / 反復 512 | LB 測定（03_02, +0.018） | 確定 |
| embedder | （03_03 で決定） | — | 未 |
| reranker | （03_04 で決定） | — | 未 |
| 検索方式(hybrid) | （03_05 で決定） | — | 未 |
| top-k | （03_06 で決定） | — | 未 |
| corpus | （03_07 で決定 or 据え置き） | — | 未 |

**問題切り分け（誤答4分類→効くレバー）**:
- retrieval-miss（コーパスに無い/引けない）→ corpus(F1) / embedder(C1)
- rank-miss（pool に在るが top-k 外）→ reranker(D1) / top-k(E1)
- reader-miss（根拠ありで誤答）→ reader 側（本Cycle m2 固定で範囲外・Cycle04+）
- 希釈（context 過多）→ top-k 削減(E1)

## 関連
- [[cycle03_2_rag_ablation_list]] — 検討項目の重要度ランキング（本計画の出所）
- [[../../report/03/03_02_measurement_and_maxlen]] — 直前の確定（chunk/max_len + 測定方法論）
- [[../13_rag_vs_graphrag_decision_guide]] — GraphRAG を Cycle03 で skip する根拠
- [[cycle03_5_0302_run]] — 二重val ハーネス実装（03_03 以降も使い回す）
