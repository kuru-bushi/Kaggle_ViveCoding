"""
Cycle 04 / 04_01 — ModernBERT 配線チェック（最小・CPU・重み不要・数秒）

目的: 04_01 reader 本番(GPU fine-tune ~2.5h)の前に、**Kaggle 環境の transformers が
  ModernBERT を解釈できるか**を安く確認する（GPU 枠ゼロ）。
  ModernBERT は transformers>=4.48 が必要。no-internet で pip 不可なので、足りなければ
  ModernBERT は却下し、stronger DeBERTa / Qwen 等にフォールバックする判断材料にする。

確認項目:
  1) transformers / torch のバージョン
  2) ModernBert* クラスの有無（特に ModernBertForMultipleChoice）
  3) AutoModelForMultipleChoice の mapping に modernbert が登録されているか
  → ForMultipleChoice が無ければ ModernBertModel + 自前 MCQ ヘッドが必要（追加実装）と分かる。

NO GPU / NO INTERNET / NO DATASET（インストール済 transformers を見るだけ）。
Author: Claude Code (with kuru-bushi)
"""
import sys


def main():
    print("=== 04_01 ModernBERT wiring-check ===", flush=True)
    print(f"python {sys.version.split()[0]}", flush=True)
    import torch
    import transformers
    print(f"transformers {transformers.__version__}", flush=True)
    print(f"torch {torch.__version__}", flush=True)

    # ModernBERT が transformers>=4.48 で入ったか
    from packaging import version
    ok_ver = version.parse(transformers.__version__) >= version.parse("4.48.0")
    print(f"transformers>=4.48 (ModernBERT 対応): {ok_ver}", flush=True)

    # クラス有無
    for cls in ["ModernBertModel", "ModernBertConfig", "ModernBertForSequenceClassification",
                "ModernBertForMultipleChoice", "ModernBertForMaskedLM", "ModernBertForTokenClassification"]:
        has = hasattr(transformers, cls)
        print(f"  {'OK ' if has else 'NO '} transformers.{cls}", flush=True)

    # Auto mapping への登録
    try:
        from transformers.models.auto.modeling_auto import (
            MODEL_FOR_MULTIPLE_CHOICE_MAPPING_NAMES,
            MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES,
        )
        print(f"  modernbert in MULTIPLE_CHOICE mapping: {'modernbert' in MODEL_FOR_MULTIPLE_CHOICE_MAPPING_NAMES}", flush=True)
        print(f"  modernbert in SEQ_CLASSIFICATION mapping: {'modernbert' in MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES}", flush=True)
    except Exception as e:
        print(f"  (mapping check failed: {e})", flush=True)

    # 結論
    print("\n>>> 判定:", flush=True)
    if not ok_ver:
        print("  FAIL: transformers が古く ModernBERT 非対応 → ModernBERT 却下、DeBERTa強化/Qwen にフォールバック", flush=True)
    elif hasattr(transformers, "ModernBertForMultipleChoice"):
        print("  PASS: ForMultipleChoice あり → AutoModelForMultipleChoice で drop-in 可（04_01 本番へ）", flush=True)
    else:
        print("  PARTIAL: ModernBERT 対応だが ForMultipleChoice 無し → ModernBertModel + 自前 MCQ ヘッドを実装して 04_01 本番へ", flush=True)


if __name__ == "__main__":
    main()
