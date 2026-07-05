"""
Cycle 04 / 04_ENS — ensemble test 提出（条件付き）

目的: 04_R2b（確率 ensemble）/ 04_DA1（データ拡張）の結果に基づき、
  最良構成で test 200問を end-to-end 実行し submission.csv を生成。
  LB で現ベスト 03_04b (0.855/0.871) を超えるか確認。

構成: R2b/DA1 の結果次第で以下のいずれか（または組合せ）:
  A) 確率 ensemble (m2 + Qwen per-option 確率平均)
  B) データ拡張 m2 (cdeotte ~5000問で学習した m2)
  C) A + B の組合せ
  → 構成確定後にスクリプトを完成させる（本ファイルはスケルトン）。

パイプライン: TF-IDF top-50 → bge-reranker(q=prompt) → top-5 → reader → submission.csv
  max_len=1024（本番構成）。

EXECUTION: Kaggle T4 ~2-3h。submit あり。
Author: Claude Code (with kuru-bushi)

STATUS: SKELETON — R2b/DA1 の結果待ち。構成確定後に実装を完成させる。
"""
raise NotImplementedError(
    "04_ENS は skeleton です。04_R2b / 04_DA1 の結果に基づき構成を確定してから実装してください。"
)
