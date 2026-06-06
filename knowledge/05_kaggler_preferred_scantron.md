# 05. 4th place — Preferred Scantron (lightweight DeBERTa, no billion-param LM)

## 概要

- billion-param LLM を使わず DeBERTa v3 Large (300M) のみ + 強 retrieval/rerank で 70B 級と渡り合い 4 位
- 軽量構成の設計要点は Elasticsearch + 多手法 rerank と長 context の効き
- reader=DeBERTa 単独の**本プロジェクトに最も近い参照**
- 流れ: アーキ → 主要テクニック → 独自工夫 → 2026 視点の置き換え

## アーキテクチャ

Elasticsearch で候補文を引き、3 種の rerank で並べ替えた長 context を DeBERTa 単独に通して Top-3 を出す、retriever→rerank→reader の素直な 1 本道。

```mermaid
flowchart LR
    Q[Question + 5 Options] --> R[Elasticsearch<br/>sentence-wise keyword]
    W[Wikipedia] --> R
    R --> C[Top-N Candidates]
    C --> RR1[ES Score]
    C --> RR2[Edit Distance]
    C --> RR3[Semantic Search]
    RR1 --> M[Multi-method Rerank Merge]
    RR2 --> M
    RR3 --> M
    M --> CTX["Long Context<br/>(up to 1280 tokens)"]
    CTX --> D["DeBERTa v3 Large<br/>(~300M)"]
    Q --> D
    D --> Top3[Top-3 Submission]
```

## 主要テクニック

上位の差は reader 規模ではなく retrieval/rerank の質と context 長で生まれる、というのがこの構成の主張。なかでも token 長拡張が単独で最も効いた。

- **Elasticsearch** で sentence 単位 keyword 検索
- **3 種類の rerank score** (ES, Edit distance, semantic) を統合
- **Token 長を 512 → 1280** に拡張するだけで Public LB が大きく改善
- **DeBERTa v3 Large のみ** — 重量級 LLM を使わない潔さ
- 追加データ: `@radek1` の question subset で fine-tune
- 検証として Llama 2 7B でゼロショット比較 (DeBERTa の優位を確認)

## 使用モデル / データ

構成要素は retriever・scorer・追加データの 3 つだけで、いずれも入手容易・再現容易。

- Retriever: Elasticsearch
- Scorer: DeBERTa v3 Large (300M)
- 追加データ: radek1 subset

## スコア

軽量 reader 単独でも Private LB 上位帯に到達しており、仮説を支持する結果。

- Private LB: 0.92+ 帯（4 位）

## 独自の工夫

「小モデル × 長 context」という逆張りと、編集距離を rerank に混ぜる工夫が、巨大 LM 不要の再現容易性を担保している。

1. **モデル小型 × context 長最大化** という逆張り
2. Edit distance を rerank に組み込む（typo・固有名詞ゆれに強い）
3. **「巨大 LM 不要」を証明** したことが最大の貢献（再現容易性）

## 参考リンク

writeup 原本（4th place）。

- [Preferred Scantron 4th place writeup (Kaggle Discussion)](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion)

## 2026 年視点での批評

中核原則「context 長 >> モデルサイズ」は 2026 でも有効で、各構成要素を現代版に置き換えれば再現性・性能ともに延命できる、というのが結論。

- ✅ **今でも有効**: 「context 長 >> モデルサイズ」の原則は 2026 でも生きる。特に MCQ や short-answer task では。Elasticsearch + 多重 rerank も再現性が高く、production 適性も高い。
- ⚠️ **当時の制約**: DeBERTa v3 の最大 context は 大きくても数 K まで。Token 1280 が当時の実用上限だった。
- 🔄 **現代の置き換え**:
  - DeBERTa v3 Large → **ModernBERT** (8K context, 2025) や **DeBERTa v4** (推測), **NV-Embed-v2 のエンコーダ部分**
  - Elasticsearch → そのまま使えるが **OpenSearch + neural retrieval plugin** か **Qdrant + ColBERT v2**
  - context 1280 → ModernBERT で **8K-32K context** が現実的
  - Llama 2 7B zero-shot 比較 → 2026 では Qwen 3 4B/8B zero-shot がベースライン
- 💡 **学べる教訓**: 「巨大モデル盲信」は誤り。タスク特化型の小モデル + 良い context の方が運用も精度も上回ることが多い。**2026 でも MCQ なら DeBERTa 系 + 良 context が依然 SOTA 級**。
