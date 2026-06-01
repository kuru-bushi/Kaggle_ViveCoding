# Cycle 03 / 実験 03_01 — chunk size ablation

> **目的（RAG の検討）**: 検索 DB を**どの粒度で chunk 化するのが最適か**を、reader を m2 単独に固定して val MAP@3 / recall / 誤答分類で測る。
> 設計＝[[../../knowledge/03/cycle03_2_rag_ablation_list]] の B1。push 記録＝[[../../knowledge/03/cycle03_4_chunk_ablation_run]]。Cycle 03 全体のスコア index は `report/03_score_report.md`。
> 対応: 本実験 = **03_01**（= B1）。次の context 長 = 03_02、以降 03_03…。

最終更新: 2026-06-01

---

## ⚠️ 結論：各データセットに対する適切な chunk size は **まだ確定できていない**

ユーザー指摘のとおり、本 03_01 の結果だけでは「**各データセットの最適 chunk size**」を確定したとは言えない。**現時点で言える/言えないこと**を区別して明記する。

### 言えること（相対的に頑健）
- **過分割（sentence）は retrieval を壊す**: recall@5 が 0.825 → **0.500** に急落、retrieval-miss 3。これは retrieval 層の測定で、reader の val ノイズに依らないため比較的頑健な信号。
- 機序の質的差は確か: sentence の失敗 = *retrieval-miss*（引けない）、paragraph の失敗 = *reader-miss*（引けるが読めない）。

### 言えないこと（確定不可）
- **「token256 が最適」とは断定できない**: val=40 の MAP@3 平均の標準誤差は **~±0.05〜0.06**（per-question スコア std ~0.4 / √40 ≈ 0.063。当初の「±0.025＝1問」は楽観すぎた）。token256(0.9375) vs sentence(0.9208) の差 0.017、vs paragraph(0.9042) の差 0.033 は **いずれも SE 以下** → **3 者とも reader レベルでは統計的に区別できない**。
- **「各データセット」を語れない**: テストした検索 DB は **`mbanaei/all-paraphs-parsed-expanded` の 1 個のみ**。他コーパスでの最適粒度は未測定なので「データセット別」の表は 1 行しか埋まらず、その 1 行も暫定。
- **recall は proxy**（正解選択肢の内容語が chunk に 60%以上含まれるか）であって真の gold-passage recall ではない → 絶対値は信用しない。
- **LB 未取得**（val↔LB ギャップ不明。Cycle 01 では val が +0.08〜0.11 楽観的だった）。
- **context 予算による交絡**: 本実験は `CONTEXT_MAX_CHARS=1800` / `max_len=512` 固定。token256 chunk(~1,200字)では **reader に届くのは実質 top-1〜1.5 chunk 分**で、大きい chunk(paragraph)ほど truncate されやすい。**「paragraph が低い」のは chunk size のせいか truncate のせいか分離できていない**。

→ **現状の正しい要約**: 「**小さすぎる(sentence)と retrieval が落ちる**ことは確か。中〜大の優劣は val ノイズ・予算交絡・proxy・LB 不在で**未確定**」。

---

## 何を試せば「各データセットの最適 chunk」が分かるか（確定のための実験計画）

| # | 試すこと | 何が解決するか | コスト |
|---|---|---|---|
| 1 | **val を 5-fold(val=200)化 ← 最優先** | SE ~±0.06 → ~±0.028 に縮小。**これ無しでは以降の ablation（top-k ±0.01-0.02 等）は全部ノイズ未満で結論不能**。よって「someday」でなく**次の 03_02 に同梱すべき最重要手**。| 中（学習 5×）|
| 2 | **context 予算交絡を除去 + chunk 再比較**（`max_len`=1024 等・`CONTEXT_MAX_CHARS` 連動に上げ、その予算で **token256 vs paragraph を再走**）| 「paragraph が低い」が chunk size のせいか truncate のせいかを分離。**予算を上げるだけで paragraph を再比較しないと 03_01 の中心的未解決問題が閉じない** | 低 |
| 3 | **真の gold-passage recall** を測る（50 問に正解根拠 Wikipedia 段落を手動 or GPT で注釈）| proxy でなく本物の recall@k で chunk 粒度を評価 | 中（注釈）|
| 4 | **LB で確認**（最良 1〜2 chunk を submit）| val↔LB の順位整合を確認（Cycle02 系初の LB）| submit 枠 |
| 5 | **chunk 格子を細かく + overlap**（128/192/256/384 token × overlap{0,64}）| 「中粒度のどこが頂点か」を解像度を上げて特定（days は (60,2)〜(150,6) を sweep）| 中 |
| 6 | **コーパスを増やして各々で再 sweep**（例: Wikipedia-20230801 / cdeotte 60k）| 初めて「**データセット別**の最適 chunk」を表に書ける。DB ごとに最適粒度は変わりうる | 高 |

→ **最優先の 1〜2**（5-fold で noise を消す・context 予算交絡を外す）をやれば、「このコーパスでの最適 chunk」は確定に近づく。「各データセット別」を埋めるには 6（複数コーパス）が必要。

---

## 実測（参考・1 データセット・val=40・proxy recall）

検索 DB = `mbanaei/all-paraphs-parsed-expanded`（2,101,279 段落）。reader=m2 単独、TF-IDF top-5、max_len 512、80/20 split(val=40, SEED=42)。chunk 以外は全モード固定。

| chunk mode | #chunks | val MAP@3 | Top1 | Top3 | MRR | recall@5 | recall@50 | retr-miss | reader-miss | submit(LB待ち) |
|---|---|---|---|---|---|---|---|---|---|---|
| sentence（小）| 9.60M | 0.9208 | 0.900 | 0.950 | 0.932 | **0.500** | 0.600 | **3** | 0 | 53214323 |
| token256（中）| 2.35M | **0.9375** | 0.875 | 1.000 | 0.938 | 0.825 | 0.900 | 0 | 4 | 53214329 |
| paragraph（大）| 2.10M | 0.9042 | 0.875 | 0.950 | 0.917 | 0.825 | **0.925** | 0 | **5** | 53215723 |

> 暫定採用: 次の ablation の既定 chunk は **token256**（最も妥当だが上記のとおり未確定）。確定は上の実験計画 1/2（+必要なら 5）後に更新する。

---

## データセット別 最適 chunk size 表（暫定・1 行のみ）

| 検索 DB | 暫定最適 chunk | 確度 | 備考 |
|---|---|---|---|
| `mbanaei/all-paraphs-parsed-expanded` | token256（~256token） | **低（要 5-fold + 予算交絡除去 + LB）** | sentence が retrieval を壊すのは確か。中 vs 大は未確定 |
| （将来追加コーパス）| — | — | 追加したらコーパスごとに chunk sweep を再実行（上表 #6）|

---

## 関連
- [[../../knowledge/03/cycle03_2_rag_ablation_list]] — 本実験 = B1。優先度ランキング
- [[../../knowledge/03/cycle03_4_chunk_ablation_run]] — push/実行記録・トラブル
- `report/03_score_report.md` — Cycle 03 スコア index（Step 0 + 各実験へのリンク）
- 次: `report/03/03_02_*`（context 長, E2。本実験の予算交絡を外す役割も兼ねる）
</content>
