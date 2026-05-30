# Cycle 02 案①: days 7th place 構成の忠実レプリカ（reference target）

> **位置付け**: 元記事 [days 7th place solution](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/days-7th-place-solution) の**最終構成をそのまま写し取った参照系**。本プロジェクトで一気に実装する一サイクル成果物ではなく、**到達目標（north star）と「正確な事実」の保管**が目的。実際に Cycle 02 で着手するのは案③（RAG）→ 案②（既存モデルで ensemble）→ 本案①（LLM 追加）の順。
>
> **このシリーズ（Cycle 02 の3案）**:
> - **案①（本ファイル）** = 記事の忠実レプリカ（全 11 モデル）
> - 案② [[cycle02_6_cycle01_models_days_ensemble]] = Cycle 01 の 3 DeBERTa で記事構成の ensemble を組む（**今すぐ出せる版**）
> - 案③ [[cycle02_7_rag_improved]] = 記事の RAG を 2026 視点で改善（**最もレバレッジが高い・他案の前提**）
>
> **ビルド順序**: 案③（retrieval）→ 案②（既存モデル×context の ensemble）→ 案①（LLM を足す）。
>
> 一次情報の取得手段は [[12_web_fetch_jina_reader]]（`r.jina.ai` Reader 経由で全文取得、2026-05-30）。

最終更新: 2026-05-30

---

## 0. 記事構成の全体像（図 + 本文の一次情報）

```
              ┌── 4 つの context（検索ソース）─────────────┐
 Wikipedia-20230801   MB 270K+TF-IDF   MB 270K+ST   Cohere+TF-IDF
              └──────────────┬──────────────────────────┘
                             │ context 注入
        ┌────────────────────▼────────────────────────────┐
 1st stage  DeBERTa-V3 large ×1  ── max prob > 0.95 で確定 → 残りを次段へ
 2nd stage  DeBERTa-V3 large ×1  ── max prob > 0.9  で確定 → 残りを次段へ
 3rd stage  DeBERTa-V3 large ×6  ── max prob > 0.7  で確定 → 残りを次段へ
 4th stage  LLM ×3               ── 残った難問のみ LLM で推論
        └──────────────────────┬──────────────────────────┘
                  weighted average（LLM に高 weight）→ final prediction
   累積モデル数:   1 → 2 → 8 → 11
   最終: Public 0.931 / Private 0.925
```

### ⚠️ cascade は「精度」ではなく「9h 制約」対策である（最重要の誤解防止）

記事の本文に明記:「LLM は推論が遅い。**まず DeBERTa で簡単な問題（max prob が高い）を確定し、難問だけ LLM に回す**ことで推論時間を削り、9 時間制限内に 3 つの LLM を詰め込めた」。

つまり 1st/2nd/3rd/4th の max-prob ゲートは **時間節約のための足切り**であって、それ自体が精度を上げる仕組みではない。
→ **我々の T4×2 / RTX 3080 環境で、より少数・小型のモデルで組む場合、cascade は不要かもしれない**。全モデルを flat に `weighted mean+max` する方が単純で同等になりうる。cascade は「9h を超えそうになったら導入する最適化」と捉える（[[cycle02_6_cycle01_models_days_ensemble]] §cascade の判断 参照）。

---

## 1. Retrieval（4 つの context ソース）

記事は単一 retriever ではなく、**4 種の異なる検索結果を別々の context として用意**し、モデル×context の組合せで多様性を作っている。

| # | context ソース | 検索方式 | 詳細 |
|---|---|---|---|
| C1 | **Wikipedia-20230801**（bwandowando、6.67M 記事。jjinho 20230701 の 6.27M より多い） | article retrieve（dense）→ sentence retrieve（sparse）の **2 段** | article 側: 全文を **256 token chunk** に分割し **gte-small** で embedding。sentence 側: **TF-IDF**。`sectionize_documents` を改良 |
| C2 | **MB 270K + TF-IDF** | sparse | [mbanaei の 270K notebook](https://www.kaggle.com/code/mbanaei/86-2-with-only-270k-articles) の手法 |
| C3 | **MB 270K + sentence-transformer** | dense | **gte-small**, `max_seq_length=512` |
| C4 | **Cohere en-wiki + TF-IDF** | paragraph 単位の sparse | 仮説「**選択肢に出る固有名詞は dense より sparse/paragraph 検索が効く**」。BERT tokenizer/vocab で TF-IDF（最初の 10M 段落で vectorizer 学習）、`sparse_dot_topn` で sparse KNN、各設問 top-5 段落 |

> **重要な事実訂正**: 記事に **cirrussearch は出てこない**。本プロジェクトの `dataset_improvements.md` / `wikipedia_retrieval_plan.md` が前提にしていた「cirrussearch 切替」は記事と食い違う（別解法との混同と推測）。記事準拠なら **Wikipedia-20230801 (bwandowando)**。RAG 改善の詳細は [[cycle02_7_rag_improved]]。

---

## 2. Models

### 2-1. DeBERTa-V3 large（4 構成を学習 → 8 推論）

[cdeotte の open-book notebook](https://www.kaggle.com/code/cdeotte/how-to-train-open-book-model-part-1) ベースで以下 4 つを学習:

| 記事内ラベル | base model | max_length |
|---|---|---|
| v1 | `microsoft/deberta-v3-large` | 512 |
| v2 | `microsoft/deberta-v3-large` | 512 |
| v3 | `deepset/deberta-v3-large-squad2` | 512 |
| （無印） | `microsoft/deberta-v3-large` | 1024 |

> **注意**: 記事の DeBERTa リストに **OpenAssistant reward（我々の m2）は無い**。記事の "reward modeling" は **LLM 側**（Mistral RM）で使われている。我々の m2 はその DeBERTa 版に相当し、案②ではこれを意図的に流用する（[[cycle02_6_cycle01_models_days_ensemble]] §意図的逸脱）。

### 2-2. LLM（QLoRA、2 方式）

- **CausalLM**: `AutoModelForCausalLM` + trl `SFTTrainer`、QLoRA、選択肢 shuffle が少し効いた。出力は A–E の 1 文字、`max_new_tokens=1`、[A,B,C,D,E] トークンの logit を softmax して各選択肢確率にする。
  - prompt:
    ```
    ### Input: <context>

    ### System: Answer the following multiple choice question by giving the most appropriate response. Answer should be one among [A, B, C, D, E]. Use the input text above as a reference for your answers if needed.### Question: <prompt>
    A) <option A>
    B) <option B>
    C) <option C>
    D) <option D>
    E) <option E>

    ### Answer:
    ```
- **CausalLM Reward Modeling**: trl `RewardTrainer` を改造して CausalLM を reward 学習。入力 `<context> #### <prompt> #### <option> ####`、正解=chosen / 他=rejected、次の "yes" トークンの予測値を logit として比較。`AutoModelForSequenceClassification` 非対応の LLM も RM 学習でき、通常 CausalLM と混ぜて多様性を増やせる。

### 2-3. LLM 単独スコア（context = Wikipedia-20230801）

| Model | Type | Private LB | Public LB |
|---|---|---|---|
| Mistral-7B-v0.1 | CausalLM | 0.874 | 0.868 |
| Mistral-7B-OpenOrca | CausalLM | 0.882 | 0.876 |
| **Mistral-7B-v0.1** | **CausalLM Reward Modeling** | **0.897** | **0.888** |
| Mistral-7B-OpenOrca | CausalLM Reward Modeling | 0.896 | 0.888 |
| OpenOrca-Platypus2-13B | CausalLM | 0.872 | 0.880 |
| Llama2-chat-AYT-13B | CausalLM | 0.872 | 0.875 |

→ **単独 LLM ですでに Public 0.87–0.89**。DeBERTa 単独（context 込みでも ~0.8 級）を大きく上回る。**精度の主役は LLM reader**。

### 2-4. Validation（記事の CV 設計）

- 最初は train.csv を val に使ったが **CV ~0.99 で飽和**し CV/LB 相関が測れなくなった
- → **ChatGPT で約 3000 問の追加 MCQ を生成**（[130K STEM 記事](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/425106) を入力）し新 val とした
- これで CV/LB がそこそこ相関し、**最終 ensemble のモデル組合せ・重みはこの val の map@3 で決めた**

---

## 3. 最終 ensemble の重み表（11 モデル・記事の verbatim）

> これは**スクレイピングで取れた最高価値の成果物**。誰も再導出できないので原文のまま保管する。weight は val map@3 で決定、LLM に高い weight。

| # | Model | Context | Stage | Weight |
|---|---|---|---|---|
| 1 | DeBERTa-V3 large (max_length=512), v1 | Wikipedia-20230801 | 1st | 1.0 |
| 2 | DeBERTa-V3 large (max_length=512), v1 | MB 270K + TF-IDF | 2nd | 1.0 |
| 3 | DeBERTa-V3 large (max_length=512), v2 | Wikipedia-20230801 | 3rd | 0.5 |
| 4 | DeBERTa-V3 large (max_length=512), v2 | MB 270K + sentence-transformer | 3rd | 0.5 |
| 5 | DeBERTa-V3 large (max_length=1024) | Wikipedia-20230801 | 3rd | 0.5 |
| 6 | DeBERTa-V3 large (max_length=1024) | MB 270K + sentence-transformer | 3rd | 0.5 |
| 7 | DeBERTa-V3 large (max_length=512), v3 | Cohere TF-IDF | 3rd | 0.5 |
| 8 | DeBERTa-V3 large (max_length=512), v3 | MB 270K + TF-IDF | 3rd | 0.5 |
| 9 | Mistral-7B-v0.1, CausalLM Reward Modeling | Wikipedia-20230801 | 4th | 1.25 |
| 10 | Mistral-7B-v0.1, CausalLM Reward Modeling | MB 270K + TF-IDF | 4th | 1.5 |
| 11 | OpenOrca-Platypus2-13B, CausalLM | Wikipedia-20230801 | 4th | 1.25 |

- **8 DeBERTa + 3 LLM = 11**。同じ学習済モデルを**異なる context で複数回使う**のが肝（例: v1 を Wikipedia と MB 270K の 2 context で = エントリ 1,2）。
- 「11 モデル」は 11 個の別物ではなく、**4 学習済 DeBERTa + 2 学習済 LLM を context × stage で展開**した結果。
- **最終 Public 0.931 / Private 0.925**。

---

## 4. 効かなかったこと（記事の "Not worked"）

- ChatGPT で大量の question を作って **train を増やす**のはスコア低下（※ val 生成は別途有効だった）
- 公開 notebook の CV/LB 相関構築（cdeotte の 300 行 + test 200）は相関せず
- より複雑な TTA
- モデル本体の精度改善（「retrieval が本質」と判断し深追いせず）

---

## 5. 本プロジェクトでの現実性（RTX 3080 10GB / Kaggle T4×2）

- **位置付け = reference target（一サイクル成果物ではない）**。
- LLM 学習: **7B QLoRA は RTX 3080 10GB で学習可**（4bit + grad checkpoint）。**13B は要工夫**（OpenOrca-Platypus2-13B は厳しい → 7B で代替）。
- 推論: **3 LLM を Kaggle 9h に収める制約こそ cascade が存在する理由**。我々が少数モデルで組むなら cascade を省ける可能性が高い。
- 4 context（特に Cohere の数千万段落 sparse KNN）は前処理が重い → 我々は **1–2 context に縮約**して始める（案③）。
- **結論**: 本案①は「正確な事実の保管 + 到達目標」。実装は案③→案②→（余力があれば）LLM 追加で段階的に近づける。

## 6. 関連

- [[cycle02_6_cycle01_models_days_ensemble]] — 既存 3 DeBERTa で**今すぐ**組む ensemble（本案①の縮約・実行版）
- [[cycle02_7_rag_improved]] — 記事 RAG の改善（本案①の retrieval 層を 2026 化）
- [[cycle02_4_model_plan]] — Cycle 02 の従来全体方針（cirrussearch 前提は本案①で訂正）
- [[wikipedia_retrieval_plan]] / [[dataset_improvements]] — 旧 retrieval 計画（cirrussearch 前提、本案で上書き）
- `knowledge/01/baseline_proposal.md` — Cycle 01 で参照した days 派生案（簡略版）
- `knowledge/search/01_rag_top_solutions_survey.md` — 上位解法サーベイ
- 一次情報全文: `data/tmp/days_jina.txt`（`r.jina.ai` 取得、[[12_web_fetch_jina_reader]]）
