# 03. 2nd place — @solokin (Solo, BM25 + DeBERTa + Mistral hybrid)

## 概要

- ソロ参戦。古典的 BM25 + DeBERTa reranker + Mistral の multi-class 分類アンサンブルで 2 位
- 巨大 LLM に頼らない軽量寄り構成でも上位に届く（設計の素直さが勝因）
- 流れ: アーキテクチャ → 各テクニックの寄与 → 2026 視点の置き換え

## アーキテクチャ

retrieve（BM25）→ rerank（DeBERTa）→ scoring（DeBERTa + Mistral の 5-way 分類）→ XGBRanker でブレンドの直列パイプライン。各段が役割を分担し、最後に Top-3 を出力する。

```mermaid
flowchart LR
    Q[Question + 5 Options] --> R[Apache Lucene<br/>BM25]
    W[Wikipedia 20230601.en<br/>sentence-level overlapping chunks] --> R
    R --> CAND[Top-N Chunks]
    CAND --> RR[DeBERTa v3 Reranker]
    RR --> CTX[Top Context]
    CTX --> D[DeBERTa v3 multi-class<br/>5-way head]
    CTX --> M[Mistral 7B multi-class<br/>5-way head]
    Q --> D
    Q --> M
    D --> X[XGBRanker mixer]
    M --> X
    X --> Top3[Top-3 Submission]
```

## 主要テクニック

勝因は単一の派手な技ではなく、retrieval・rerank・scoring・blending の各段を地道に磨いた積み重ね。以下が寄与の大きい要素。

- **Wikipedia sentence-level chunking** + overlap: 細かい単位で index、recall を底上げ
- **Apache Lucene の BM-25** をフルパワーで利用（pyserini ではなく Lucene 直）
- **DeBERTa v3 reranker** で retrieve 結果を semantic で再順位付け
- **Scoring 側は 5-way multi-class 分類** (A-E のいずれかを直接出力)
- **DeBERTa と Mistral の出力を XGBRanker でブレンド** → LR や mean より精度的に有利
- データは「標準的な augmentation source より大きい curated dataset」を用意

## 使用モデル / データ

使ったモデルは reranker・scorer・mixer の 3 役で、いずれも当時としては中量級。巨大 LLM は使っていない。

- Reranker: DeBERTa v3 (large 推定)
- Scorer: DeBERTa v3 (multi-class head) + Mistral 7B (multi-class head)
- Mixer: XGBRanker
- コーパス: Wikipedia 20230601.en

## スコア

軽量寄り構成ながら Private LB 上位（2 位）に達した、が要点。

- Private LB: 0.93+ 帯（2 位）

## 独自の工夫

他解法と差を生んだ設計判断は次の 3 点。役割分離と学習済み blending が効いている。

1. **古典 BM25 を侮らない** — Lucene を真面目にチューニングすれば dense と互角
2. **Reranker と Scorer の役割分離** — 役目が違うモデルを直列に重ねる
3. **XGBRanker for output mixing** — 単純平均ではなく学習した順位ロスで blending

## 参考リンク

一次情報は下記 writeup（要 Kaggle ログイン）。

- [2nd place writeup (Kaggle Discussion)](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion) （要 Kaggle ログイン）

## 2026 年視点での批評

設計思想（hybrid retrieval + 役割分離）は 2026 でも有効だが、個々のモデルは現代版に置き換えるべき、が結論。

- ✅ **今でも有効**: 「sparse + dense + rerank」の hybrid retrieval は 2026 でも最強パターン。Lucene/OpenSearch も生き残っている。
- ⚠️ **当時の制約**: Mistral 7B は基準モデルとしては古い。XGBRanker mixing は学習データが少ないと過学習する。
- 🔄 **現代の置き換え**:
  - DeBERTa v3 reranker → **bge-reranker-v2-m3** や **Cohere Rerank 3** （後者は API 必要）
  - Mistral 7B → **Mistral Large 2 / Qwen 3 7B-Instruct**
  - XGBRanker mixer → **stacking with light LightGBM** or 直接 LLM judge
  - sentence-level BM25 → 同じ思想で **late-interaction (ColBERT v2)** に乗り換える価値あり
- 💡 **学べる教訓**: ソロでもメダル取れる = 計算資源より「設計の素直さ」と「データの質」。
