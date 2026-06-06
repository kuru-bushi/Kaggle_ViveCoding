# 04. 3rd place — @podpall (huge pipeline with multiple LMs and dual 70B)

## 概要

- 「多モデル巨大パイプライン」型。Kaggle Notebook 制限内に **小規模 LM 多数 + 70B 2 個** を押し込んだ離れ業で 3 位
- 効果は高いが再現コストが極大（無料 T4 では非現実的）
- 流れ: アーキテクチャ → 主要テクニック → 使用モデル → スコア → 批評（再現コストと現代的代替）

## アーキテクチャ

retrieval で大量の context 候補を作り、小規模 LM 多数と 70B ×2 に並列で流して階層 ensemble で Top-3 を出す全体像を示す。各モデルは Question+Options と context を共通入力に取る。

```mermaid
flowchart LR
    Q[Question + 5 Options] --> R[Multi-strategy Retrieval]
    W[Wikipedia] --> R
    R --> CTX[Multi-context candidates]
    CTX --> S1[Small LM #1]
    CTX --> S2[Small LM #2]
    CTX --> S3[Small LM #N]
    CTX --> L1[70B Model A]
    CTX --> L2[70B Model B]
    Q --> S1
    Q --> S2
    Q --> S3
    Q --> L1
    Q --> L2
    S1 --> E[Hierarchical Ensemble]
    S2 --> E
    S3 --> E
    L1 --> E
    L2 --> E
    E --> Top3[Top-3 Submission]
```

> 詳細な内部構造は writeup の核となる部分で、現状の二次情報からは完全な再構成は不能。

## 主要テクニック

小規模 LM で大半の設問を低コストに決着させ、希少な 70B 2 個を難問に温存する「段階適用」が核。これを 9h 制限に収めるための量子化・バッチ最適化が前提になる。

- **大量の context 候補生成** (BM25 + dense + 別の retrieval method)
- **小規模 LM (DeBERTa など) で大量・低コスト推論** → 大部分の設問はここで決着
- **70B モデル 2 個を「難問」専用** に温存
- **9h Kaggle 制限**を満たすため、量子化 + 推論バッチ最適化が必須

## 使用モデル / データ

小規模 DeBERTa 系を複数と 70B クラスを 2 個、いずれも 4bit/8bit 量子化 + flash attention で T4 メモリに押し込んでいる。この構成自体が無料 T4 では再現困難な「離れ業」の正体。

- 小規模: 複数（DeBERTa 系と思われる）
- 大規模: 70B クラス ×2 (Llama 2 70B / 別系統)
- 推論時は 4bit/8bit 量子化 + flash attention

## スコア

巨大パイプラインが上位に届くという仮説を支持する結果（3 位）。二次情報のため val 等の内訳は不明で、ここでは到達帯のみ記録する。

- Private LB: 0.92+ 帯（3 位）

## 独自の工夫

「全設問に同一モデル」ではなく難易度で適用先を変える点と、多モデル統合による分散低減が効いている。

1. **小規模 + 大規模の段階的・選択的適用** — 全設問に 70B を当てるのは無理だが、難問だけならフィットする
2. **多モデルの統合**による分散低減

## 参考リンク

writeup の核心（内部構造）は二次情報からは再構成しきれないため、一次ソースへのリンクのみ示す。

- [3rd place writeup (podpall)](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/podpall-3rd-place-solution-update-code-links)

## 2026 年視点での批評

難易度ルーティングという発想は今も有効だが、70B dense + 4bit という再現コスト面は陳腐化しており、現代の代替（MoE 大モデル・高精度量子化・自動 gating）に置き換わると整理する。

- ✅ **今でも有効**: 「easy/hard 分岐 routing」は 2026 の adaptive inference / cascade serving の原型。LLM routing (RouteLLM, Martian) として研究領域化。
- ⚠️ **当時の制約**: 4bit Llama 2 70B は不安定で精度劣化が大きかった。Kaggle Notebook の T4 ×2 はメモリ厳しすぎた。
- 🔄 **現代の置き換え**:
  - Llama 2 70B → **DeepSeek V3 (671B MoE, active 37B)** や **Llama 4 Maverick (400B MoE)** — もはや 70B dense は中途半端
  - 量子化 → **AWQ / GPTQ / EXL2 + Marlin kernel** で精度損失を最小化
  - cascade routing → **uncertainty-based gating** (entropy threshold) で自動化可能
  - 小規模モデル → **Qwen 3 4B** が当時 Llama 2 70B と互角のベンチ多数
- 💡 **学べる教訓**: 「全設問に同じモデル」発想は時代遅れ。難易度ベースルーティングは 2026 のサービング設計でも標準。
