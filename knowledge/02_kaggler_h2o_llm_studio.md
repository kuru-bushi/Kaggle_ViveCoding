# 02. 1st place — Team H2O LLM Studio (RAG + LLM ensemble)

## 概要

- H2O.ai 公式チーム。RAG × LoRA-finetuned 中規模 LLM ×6 個 (7B×5 + 13B×1) のアンサンブルで 1 位
- 計算資源を潤沢に積んだ「重い」構成 — 本プロジェクト (無料 T4・small data) では一部しか再現できない
- 流れ: アーキ → 主要テクニック → 使用モデル/データ → 独自の工夫 → 2026 年視点での批評

## アーキテクチャ

Question + 5 選択肢を RAG で文脈付けし、その共通文脈を 6 個の LoRA-finetuned LLM に流して平均する全体像を示す。retrieval → 6 モデル並列推論 → ensemble average → top-3 の一本道。

```mermaid
flowchart LR
    Q[Question + 5 Options] --> R[Retrieval]
    W[Multiple Wikipedia dumps] --> E[MTEB-leaderboard Embeddings<br/>title+chunk concat]
    E --> R
    R -->|cosine sim torch.matmul| K[Top-K chunks]
    K --> CTX[Context]
    CTX --> M1[Llama2 7B LoRA #1]
    CTX --> M2[Llama2 7B LoRA #2]
    CTX --> M3[Llama2 7B LoRA #3]
    CTX --> M4[Llama2 7B LoRA #4]
    CTX --> M5[Llama2 7B LoRA #5]
    CTX --> M6[Llama2 13B LoRA]
    M1 --> Avg[Ensemble Avg]
    M2 --> Avg
    M3 --> Avg
    M4 --> Avg
    M5 --> Avg
    M6 --> Avg
    Avg --> Top3[Top-3 Submission]
```

## 主要テクニック

1 位を成り立たせた要素を retrieval・scoring 形式・学習効率・推論高速化・データの観点で列挙する。特に KV cache 再利用は Kaggle 9h 制限突破に決定的だった点が肝。

- **Retrieval**: 複数の Wikipedia ダンプ + MTEB leaderboard 上位の embedding モデル数種を使い分け。title + chunk を **結合してから embedding** することで title weight を底上げ。
- **Scoring 形式**: 二値分類「Context が与えられたとき、この選択肢は正解か?」を 5 選択肢それぞれに対して LLM ロジットで判定。
- **LoRA 線形層のみ fine-tune**: 計算効率が極めて高い。
- **`past_key_values` cache**: context と question 部分は同一なので KV cache を保持して各選択肢の推論を高速化。Kaggle 9h 制限突破に決定的。
- **データ**: 公開された `radek1` の **GPT-3.5 生成 6.5k サンプル**を主に学習。
- **モデル多様性**: Llama 2 7B を5個（異なるシード/embedding/context 件数）+ 13B 1個。

## 使用モデル / データ

reasoning・retrieval・訓練データの 3 系統で何を使ったかを整理する。いずれも当時の公開資産 (Llama 2 / MTEB / radek1 6.5k) に依存している。

- Reasoning: **Llama 2 7B ×5 + 13B ×1**, LoRA 部分のみ学習
- Retrieval: MTEB top 系 embedding（具体名は writeup 参照）
- 訓練: `radek1` 6.5k GPT-3.5 dataset + 関連公開

## スコア

最終的に到達した Private LB の水準を示す (1 位帯)。

- Private LB: 0.93+ 帯（1 位）

## 独自の工夫

他チームと差を付けた 3 つの工夫 (KV cache 再利用・embedding の title concat・素朴な average ensemble) を抜き出す。いずれも「再現可能な部分」の候補。

1. **KV cache reuse** で context+question を 1 回だけエンコード → 5 選択肢の推論コストを 1/5 に
2. Embedding の **title concat** trick
3. **多様なシード/モデルの素朴な average** で十分強い ensemble を構築

## 参考リンク

- [Team H2O LLM Studio 1st place writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/team-h2o-llm-studio-1st-place-solution)
- [H2O LLM Studio (open source)](https://github.com/h2oai/h2o-llmstudio)

## 2026 年視点での批評

2026 年時点で「今でも有効な部分 / 当時の制約 / 現代の置き換え / 学べる教訓」を切り分け、本プロジェクトでの再現可否判断の材料にする。手法の枠組みは有効だが、当時のモデル選定は陳腐化している点が結論。

- ✅ **今でも有効**: KV cache 再利用は 2026 でも有効（vLLM / SGLang は自動でやってくれる）。Embedding の title weighting 工夫も依然有効。RAG 自体の枠組みもそのまま。
- ⚠️ **当時の制約**: Llama 2 7B/13B は今や弱い。LoRA も unsloth / DoRA / GaLore で 2-5x 高速化。9h 制限内で 70B は厳しかったが、今は Qwen 3 32B / Llama 4 Scout 17B-MoE がフィット。
- 🔄 **現代の置き換え**:
  - Llama 2 7B ×5 → **Qwen 3 8B または Llama 4 Scout** ×3〜5（同じ計算量で精度が遥かに上）
  - Llama 2 13B → **DeepSeek V3 reasoning モード** または **Claude Haiku 4.5 API**（Kaggle 制限外ならば）
  - MTEB embeddings → **BGE-M3 / NV-Embed-v2 / Voyage-3** (multilingual+long context)
  - 二値分類スコア化 → **直接 LLM に top-3 を答えさせる prompting** + reasoning tokens
  - 6.5k 学習データ → GPT-5 / Claude Opus 4.7 で **100k+ の高品質 synthetic** が現実的
- 💡 **学べる教訓**: 「context 品質 × ensemble 多様性」の組合せ最適化は普遍。逆に「単一の最強モデル」依存は脆い。
