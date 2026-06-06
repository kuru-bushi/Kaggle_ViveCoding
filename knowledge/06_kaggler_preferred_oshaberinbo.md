# 06. 5th place — Preferred おしゃべりんぼう (hybrid retrieval + 3-stage cascade)

## 概要

- 「hybrid retrieval + 難易度別カスケード」型。Sparse + Dense × 段階推論（簡単→Mistral 7B / 難問→Llama 2 70B）で 5 位
- cascade は効くが複雑性とのトレードオフがある（本プロジェクト Cycle02 で cascade は最下位だった件と照合せよ）
- 流れ: アーキテクチャ → 主要テクニック → スコア → 批評（複雑性のトレードオフ・現代的代替）

## アーキテクチャ

質問+選択肢を hybrid retrieval（BM25 + dense）で context 化し、まず Mistral 7B で即答、自信が無い設問のみ Llama 2 70B に回す難易度別カスケードで Top-3 を出す全体像を示す。

```mermaid
flowchart LR
    Q[Question + 5 Options] --> R[Hybrid Retrieval]
    R --> RS[Pyserini BM25]
    R --> RD[Dense embedding<br/>sentence + paragraph]
    RS --> CAND[Candidate Chunks]
    RD --> CAND
    CAND --> CTX[Context]
    CTX --> ST1[Stage 1: Mistral 7B<br/>QLoRA 4bit]
    Q --> ST1
    ST1 -->|confident| ANS1[Final Pred]
    ST1 -->|uncertain| ST2[Stage 2: Llama 2 70B<br/>QLoRA 4bit + xFormers]
    CTX --> ST2
    Q --> ST2
    ST2 --> ANS2[Final Pred]
    ANS1 --> Top3[Top-3 Submission]
    ANS2 --> Top3
```

## 主要テクニック

hybrid retrieval で精度の高い context を作り、難易度別の 3-stage cascade で計算コストを抑えつつ難問だけ 70B に集中させる、が技術の核。70B を T4×2 に載せるための量子化・attention 最適化が前提になる。

- **Pyserini BM25 + dense embedding** の sparse/dense hybrid
- **3-stage 推論 cascade**:
  - 簡単な設問は Mistral 7B で即答
  - 難しい設問のみ Llama 2 70B に回す
  - （3 stage の中間は ensemble の合議制と推定）
- **QLoRA 4-bit + xFormers memory-efficient attention** で 70B を Kaggle T4×2 に押し込み
- **non-instruction-tuned base** を fine-tune（instruction-tuned より自由度高い）

## 使用モデル / データ

retriever は sparse(BM25) と dense(embedding) の 2 系統、scorer は容量の異なる 2 つの LM（7B/70B）を難易度で使い分ける構成。

- Retriever: Pyserini (BM25) + dense embedding (詳細モデル名は writeup 参照)
- Scorer: Mistral 7B (QLoRA) + Llama 2 70B (QLoRA, non-instruct base)

## スコア

cascade + hybrid retrieval の構成で Private LB 上位（5 位）に到達した。

- Private LB: 0.92+ 帯（5 位）

## 独自の工夫

他解法との差分は、cascade の stage 境界を明確に切ったことと、instruct でない base モデルを選んだ判断にある。

1. **3-stage cascade** — podpall に類似だが、stage 境界が明確
2. **non-instruction base** を選ぶ判断 — instruct fine-tune は MCQ にとってノイズになり得る
3. xFormers + QLoRA の組合せで 70B を Notebook 内に格納

## 参考リンク

一次情報（writeup 本文）の所在。詳細モデル名や cascade 境界の閾値はここを参照。

- [Preferred おしゃべりんぼう 5th place writeup (Kaggle Discussion)](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion)

## 2026 年視点での批評

cascade と base モデル fine-tune の思想は 2026 でも有効だが、構成の複雑性（カスケード判定・70B 押し込み）は当時の制約由来で、現代は別手段で簡素化できる。本プロジェクト Cycle02 で cascade が最下位だった件は、この複雑性のトレードオフ（判定ロジックが弱いと逆効果）を示す照合点になる。

- ✅ **今でも有効**: Cascade routing と「base モデルを fine-tune」戦略は 2026 でも有効。xFormers は Flash Attention 3 に置き換わり、QLoRA は unsloth 経由で 5x 高速化。
- ⚠️ **当時の制約**: Llama 2 70B / Mistral 7B は基準モデルとして古い。4bit QLoRA は精度劣化が無視できなかった。
- 🔄 **現代の置き換え**:
  - Mistral 7B + Llama 2 70B → **Qwen 3 4B (easy) + DeepSeek V3 / Llama 4 Maverick (hard)** — MoE で実効パラメータが小さい
  - Pyserini → そのまま使えるが、**Vespa / Qdrant** の方が production 向き
  - dense embedding → **BGE-M3 (multilingual) / NV-Embed-v2 (高精度)**
  - QLoRA → **DoRA / GaLore / PiSSA** で精度損失低減
  - cascade 判定 → **entropy / verbalized confidence** で自動化、または small router LM
- 💡 **学べる教訓**: Cascade はサービング時のコスト最適化として 2026 で完全に主流化。Kaggle で先取りしていた。
