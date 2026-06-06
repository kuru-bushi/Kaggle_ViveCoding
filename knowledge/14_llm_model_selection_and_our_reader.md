# 14. LLM モデル選定基準 — 一般基準 + 本プロジェクトの reader の課題と改善

> プロのエンジニア視点で「LLM（広義）をどう選ぶか」の判断基準を整理し、**本 Kaggle タスクで使っている reader（DeBERTa-v3-large の MCQ 分類器）**の課題と改善余地を、手元の実数に基づいて具体化した Cycle 横断の参照ドキュメント。
> 関連: [[13_rag_vs_graphrag_decision_guide]]（retrieval 側の選定）, [[03/cycle03_2_rag_ablation_list]], [[01_overview_trends]], [[search/08_rag_ensemble_design_and_selection]]。
> 最重要の前提: **本プロジェクトの「LLM」は生成 LLM ではなく、encoder-only の選択肢分類器**（§1）。選定基準もそこから決まる。

最終更新: 2026-06-01

---

## 0. 結論（3 行）

1. **モデル選定はまず「タスクの型」で決まる**。本タスクは「5 択から 1 つ選ぶ」分類 → **生成 LLM ではなく encoder の MCQ ヘッド（`AutoModelForMultipleChoice`）が正解**。実際 m1/m2/m3 は全て DeBERTa-v3-large。
2. **現 reader の課題は 3 つ**: (a) context 長 512 がボトルネック、(b) tokenizer が数値・記号・固有名詞で情報を落とす、(c) parametric knowledge が薄く RAG 依存（plain m1 = 0.40 → +RAG = 0.85）。
3. **改善の打ち手**: encoder 路線なら ModernBERT(8k 長 context) / reranker 併用 / context 長↑、生成路線なら 7–8B を LoRA で MCQ 化。ただし **Kaggle 制約（T4 16GB・internet OFF・Code Competition）が選択肢を強く縛る**。

---

## 1. 大前提: 「生成 LLM の選定」と「MCQ reader の選定」は別物

| | 生成 LLM（decoder, GPT/Llama/Qwen 等） | MCQ reader（encoder, 本プロジェクト） |
|---|---|---|
| 出力 | 自由文（トークン列を生成） | **5 択の各選択肢に対するスコア → argmax / 上位 3** |
| 代表アーキ | decoder-only Transformer | encoder-only（BERT/DeBERTa） + MultipleChoice ヘッド |
| 本タスクでの使い方 | （使っていない。使うなら reranker や擬似ラベル生成側） | **質問+選択肢+RAG context を入れ、選択肢ごとに 0/1 を当てる分類器** |
| 何で精度が決まるか | 事前知識 + 推論能力 + プロンプト | **RAG が引いた context の質 × encoder の読解** |

> 本プロジェクトの reader は具体的に:
> - m1 = `microsoft/deberta-v3-large`
> - m2 = `OpenAssistant/reward-model-deberta-v3-large-v2`（最強 single, Cycle01 Private 0.714）
> - m3 = `deepset/deberta-v3-large-squad2`
>
> いずれも **`AutoModelForMultipleChoice` + MAX_LEN=512（03_02 で 1024 を比較中）**。「LLM Science Exam」という名前だが、解く側は生成 LLM ではなく **encoder 分類器**である点を取り違えない。

---

## 2. LLM / reader 選定の一般基準（プロのチェックリスト）

設計時にこの順で篩にかける。**上ほど効く（下流の選択を縛る）**。

| # | 基準 | 問い | 本タスクでの答え |
|---|---|---|---|
| 1 | **タスクの型** | 生成か分類か抽出か | 分類（5 択）→ encoder MCQ |
| 2 | **ライセンス** | 商用/コンペ規約で使えるか | DeBERTa(MIT 系) OK。コンペは公開重み可 |
| 3 | **実行環境の制約** | メモリ・推論時間・オフライン | **Kaggle T4 16GB / internet OFF / Code Competition の実行時間上限**（コンペ規定。重みは Dataset 同梱が必須） |
| 4 | **context 長** | 入力に必要な長さを収容できるか | RAG context を足すと 512 では不足ぎみ（§3）→ 1024/8k を検討 |
| 5 | **サイズ vs レイテンシ** | 精度とコスト/速度の釣り合い | large(0.4B) は T4 で実用。7–8B は量子化必須で重い |
| 6 | **fine-tune 可能性** | 学習データ規模で適合できるか | 公式 train 200 行は小。large encoder は少データで強い（7–8B は LoRA 前提） |
| 7 | **ドメイン適合** | そのドメインの事前学習があるか | squad2(m3)=QA 適合、reward-model(m2)=選好で頑健 → **多様性が ensemble に効く** |
| 8 | **エコシステム** | 重み配布・推論ライブラリ・実績 | DeBERTa-v3-large は本コンペ上位の事実上の標準（[[01_overview_trends]]） |

> **Kaggle 特有の縛り（§3 と §5 で再強調）**: internet OFF なので「API で大型 LLM を呼ぶ」は不可。重みは **Kaggle Dataset に固めて Notebook に attach**。よって「最高性能の巨大モデル」ではなく「**T4 に載り・実行時間内に推論が終わり・Dataset 化できる**」が現実的上限を決める。これは [[13_rag_vs_graphrag_decision_guide]] §6 で Graph RAG を退けたのと同じ「制約から逆算する」判断。

---

## 3. 本プロジェクトの reader の課題（手元の実数に基づく）

> 現 reader（DeBERTa-v3-large MCQ）の弱点は 4 つ（RAG 全面依存・context 長 512・tokenizer の数値/記号取りこぼし・val=40 の分散）。いずれも「reader を替えれば直る」のではなく retrieval 側 or 測定側の問題で、§4 の打ち手はそこを突く。

### 課題 A: parametric knowledge が薄く、RAG context に全面依存
- **実数**: closed-book の plain m1 ≈ **0.40**、RAG context を入れると ≈ **0.85**（[[../task_board]] / Cycle02 学び）。Step 0 の純 RAG 効果 = **+0.1167**（max_len 512 統制, [[03/cycle03_2_rag_ablation_list]] A1）。
- **意味**: encoder 自身は科学知識をほとんど“覚えていない”。**context の質がそのまま天井**。→ モデルを替えるより **retrieval recall@k（A2）を上げる方が ROI が高い**局面。

### 課題 B: context 長 512 がボトルネック
- **実数**: 03_02 で **512 ↔ 1024** を比較中（E2）。4th place は「512→1024→1280 で steady gain」。
- **意味**: top-5 段落を 1800 字に詰めて 512 に収めると、根拠文が末尾で切れて落ちる。**長文化は安く効く**が diminishing return がある。

### 課題 C: tokenizer が数値・記号・固有名詞で情報を落とす
- **具体例（R3 由来）**: *"When was radium discovered?"* のような**年代・数値設問**、数式記号を含む設問、選択肢間の編集距離が小さい設問（正解 "covalent bond" vs distractor "polar covalent bond"）で落ちやすい。
- **意味**: dense 埋め込みだけだと固有名詞・数値の完全一致を逃す → **sparse(BM25) 併用 hybrid(C3)** と **reranker(D1)** で root cause を緩和（[[13_rag_vs_graphrag_decision_guide]] と同じ「sparse を混ぜる」結論）。

### 課題 D: 単体モデルの分散（val=40 では区別不能）
- **実数**: 公式 val=40 の実 SE ≈ **±0.027〜0.04**（[[03/cycle03_2_rag_ablation_list]] の std 補正）。chunk gap 0.033 は有意でない。
- **意味**: 「どの reader/設定が良いか」を val=40 だけで決めると**ノイズに踊らされる** → g-ronimo 大 val(5389, SE±0.003) で高解像ランキング、という 03_02 の二重 val ハーネスは正しい設計。

---

## 4. もっと良くするには（打ち手を ROI 順に）

> 大原則は [[13_rag_vs_graphrag_decision_guide]] と同じ: **reader を豪華にする前に retrieval の天井（recall@k）を上げ切る**。reader 交換は天井を上げない（context が同じなら読解先も同じ）。

| 優先 | 打ち手 | 効く課題 | 期待 | コスト | 状態 |
|---|---|---|---|---|---|
| ★★★ | **retrieval recall@k 計測 → 改善**（chunk B1 / embedder C1: TF-IDF→gte-small / reranker D1: bge-reranker-v2-m3） | A,C | retrieval 天井↑が最大 ROI | 中 | 03_03〜05 予定 |
| ★★★ | **context 長 512→1024**（E2） | B | +0.01〜0.03 | 低 | 03_02 で比較中 |
| ★★ | **ensemble の多様性維持**（m1/m2/m3 は事前学習が違う＝誤りが相関しにくい。記事 weight 忠実コピーは弱モデル過大評価で逆効果 — Cycle02 学び） | D | 単体分散の平滑化 | 低 | Cycle04 で復帰予定 |
| ★★ | **二重 val ハーネスで設定選択**（公式40 + g-ronimo大val） | D | 測定器のノイズ除去 | 中 | 03_02 で構築 |
| ★ | **ModernBERT(8k 長 context) へ更新**（[[../task_board]] Cycle05） | B | 長 context で根拠を切らない | 中 | Cycle05 検討 |
| ★ | **生成 7–8B(Qwen3 等) を LoRA で MCQ 化** | A,C | 事前知識↑だが T4 量子化で重い | 高 | Cycle05 検討・要費用対効果 |

> **やってはいけない過剰設計**: (1) Graph RAG 化（§13 で否定）、(2) 巨大生成 LLM をフルで載せる（T4 16GB・実行時間で破綻）、(3) cascade のような多段複雑化（Cycle02 で cascade 0.875 < ens 0.933 と実証＝**複雑さ≠精度**）。**「単純な構成で recall を上げ、ensemble で分散を均す」が本タスクの王道**。

---

## 5. 選定の意思決定フロー（本タスク版）

```
Q1. 出力は自由文が要るか？
     └ No（5択分類）→ encoder MCQ（DeBERTa系）。生成LLMは不要。 ← 本タスクはここ
Q2. T4 16GB に載り、実行時間内に推論が終わるか？
     └ large encoder(0.4B) → 余裕。 / 7-8B生成 → 量子化(4bit)+LoRA必須・要時間検証。
Q3. internet OFF で重みを Dataset 化できるか？
     └ できないモデルは選べない（API呼び出し不可）。
Q4. 精度が頭打ち。reader を替える？ context を直す？
     └ まず recall@k を測る → 低ければ retrieval(chunk/embedder/reranker)を先に直す。
        recall が高いのに落ちる（reader-miss）→ そこで初めて context長↑ / モデル更新 / ensemble。
Q5. どの設定が良いか判定できるか？
     └ val=40 はSE±0.03で区別不能 → g-ronimo大val(±0.003)で相対順位、公式40で方向確認、最終のみLB。
```

---

## 6. 出典 / 根拠

- 本プロジェクト実数: [[../task_board]], [[03/cycle03_2_rag_ablation_list]]（A1/A2/B1/C1/D1/E2, std 補正）, [[02/cycle02_9_why_rag_ensemble_works]], `report/03/03_01_chunk_size.md`
- 上位解法での DeBERTa-v3-large MCQ の標準性: [[01_overview_trends]], [[search/01_rag_top_solutions_survey]]
- ensemble 設計・モデル選定: [[search/08_rag_ensemble_design_and_selection]]
- retrieval 側の選定（素の RAG が正解・Graph RAG は過剰）: [[13_rag_vs_graphrag_decision_guide]]
- Anthropic「単純さ優先」設計原則: [Building Effective AI Agents](https://www.anthropic.com/research/building-effective-agents)
- ModernBERT 8k context / 近代化候補: [[../task_board]] Cycle05
</content>
