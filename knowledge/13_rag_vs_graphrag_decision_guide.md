# 13. RAG と Graph RAG — メリット/デメリットと「どちらを選ぶか」の判断基準

> プロのエンジニア視点で、**素の RAG（vector / sparse retrieval）** と **Graph RAG（知識グラフを噛ませる RAG）** を比較し、システム設計時の選択基準・うまくいく/いかない条件・Anthropic の公式指針の有無をまとめた Cycle 横断の参照ドキュメント。
> 関連: [[search/04_rag_build_and_iterate]]（層別評価・1変更1実験）, [[search/05_rag_essential_knowledge_landscape]], [[03/cycle03_2_rag_ablation_list]]（本プロジェクトの RAG ablation）。
> 本プロジェクトへの結論を先に: **本 Kaggle タスクは素の RAG が正解で、Graph RAG は過剰設計**（理由は §6）。

最終更新: 2026-06-01

---

## 0. 結論（忙しい人向け 3 行）

1. **素の RAG = 1 つの事実を 1 か所から引く「局所検索」**。速く・安く・スケールする。本プロジェクトの「科学 MCQ の根拠段落を引く」はこれで十分。
2. **Graph RAG = 実体（entity）と関係（edge）を明示モデル化**して「A→B→C と辿る多段推論」「コーパス全体を俯瞰する集約クエリ」を可能にする。代わりに **index 構築が高コスト（LLM で全 chunk から関係抽出）**。
3. **判断基準は「問いが関係を辿るか／全体を集約するか」**。Yes なら Graph RAG（または hybrid）、No なら素の RAG。**Anthropic は両者を比較したフローチャートを出していない**（§5）。

---

## 1. 用語の整理（同じ土俵に乗せる）

| 用語 | 検索の単位 | 何で「近い」を測るか | 例えるなら |
|---|---|---|---|
| **素の RAG（vector）** | text chunk | 埋め込みベクトルの cos 類似度 | 図書館で「似た言い回しのページ」を引く |
| **素の RAG（sparse: TF-IDF/BM25）** | text chunk | 単語の重なり（語の希少度重み） | 索引で「その単語を含むページ」を引く |
| **Graph RAG** | entity（節）+ relation（辺）+ community（節のまとまり） | グラフ上の経路・近傍・コミュニティ要約 | 人物相関図を辿って「誰と誰がどう繋がるか」を答える |

> **重要**: Graph RAG は「ベクトル検索の上位互換」ではない。**問いの型が違えば最適な道具が違う**だけ。素の RAG が解けない問いを Graph RAG が解き、その逆もある（§3）。

---

## 2. メリット / デメリット 対照表

> 両者の強み/弱みは表裏一体（素の RAG が苦手な「多段・集約」が Graph RAG の主戦場、Graph RAG が苦手な「単一事実を安く大量に」が素の RAG の主戦場）。下の 2 表をその対称性で読む。

### 2-1. 素の RAG（vector / sparse）

| | 内容 |
|---|---|
| ✅ **メリット** | ・**実装が軽い・安い**（埋め込み or TF-IDF を作るだけ、LLM 抽出パイプライン不要）<br>・**スケールする**（数百万 chunk でも FAISS/転置索引で ms オーダー）<br>・**単一事実の検索に強い**（「会社の返金規定は？」を 1 段で引く）<br>・sparse は**固有名詞・数値・記号の完全一致**に強い（`"radium 1898"` をそのまま当てる） |
| ⚠️ **デメリット** | ・**多段関係クエリに弱い**（「A は C と組織 B を介してどう繋がる？」を 3 回の独立検索に分解し、繋ぎ合わせを LLM の運任せにする）<br>・**全体集約クエリに弱い**（「このコーパスの主要テーマは？」← top-k 個の chunk しか見ないので“森を見ず木を見る”）<br>・**retrieval recall が天井**（正解根拠が top-k に入らなければ reader をいくら強化しても無駄 → 本プロジェクト [[03/cycle03_2_rag_ablation_list]] の **A2 recall@k** が核心） |

### 2-2. Graph RAG

| | 内容 |
|---|---|
| ✅ **メリット** | ・**多段（multi-hop）推論**: 辺を A→B→C と辿る。ベクトル検索が「3 回の別々な類似検索」にするところを、グラフは経路として 1 本で辿れる<br>・**全体集約 / 俯瞰要約**: community（節のまとまり）の要約を持つので「データセット全体のテーマ」を答えられる（Microsoft GraphRAG の global search）<br>・**関係の説明可能性**: なぜその答えかを「経路」で説明できる（不正検知、診療経路、サプライチェーン多階層分析） |
| ⚠️ **デメリット** | ・**index 構築が高コスト**: 全 chunk に LLM を呼んで entity/relation 抽出 → community 検出 → 要約生成。**10 万 chunk 規模で数百万トークン・構築は数時間〜数日**<br>・**global search のクエリコストがコーパス規模に比例**（全 community を舐める）<br>・**抽出品質に全体が依存**（entity 抽出をミスると関係も壊れる）<br>・**過剰設計のリスク**: 単一事実検索しか来ないのにグラフを組むと、コストだけ増えて精度は上がらない |

> **コスト緩和の最新動向（2024 末〜2026）**: Microsoft は素の GraphRAG の高コストに対し **LazyGraphRAG**（index を遅延化し、global search の**約 4% のコスト**で同等以上の品質）と **DRIFT search**（local と global を combine）を出している。「Graph RAG = 必ず高コスト」は 2024 の話で、選択肢は広がっている。

---

## 3. どんな時にうまくいって、どんな時にうまくいかないか

**判断の軸は「retrieval 構成の優劣」ではなく「問い（query）の型」**。具体例で示す。

### 素の RAG が**うまくいく**問い（→ Graph RAG は不要・過剰）
- 単一事実: *"What is the company's refund policy?"* / *"When was radium discovered?"* — 1 段で 1 chunk を引けば足りる。
- 言い換え一致: 質問と本文が別表現でも近い意味（vector が拾う）。
- 完全一致が効く: 固有名詞・年代・数式記号（sparse/BM25 が拾う）。
- → **本プロジェクトの科学 MCQ はここ**。「ある 1 文の局所事実」を問う設問が大半（[[03/cycle03_2_rag_ablation_list]] §B1）。

### 素の RAG が**うまくいかない**問い（→ Graph RAG / hybrid の出番）
- **多段関係**: *"Person A は Event B を通じて Organization C とどう繋がるか"* — vector は 3 つの独立検索にしてしまい、経路の完全性を保証できない。
- **全体集約 / 俯瞰**: *"このレポート群の主要な対立軸は何か"* — top-k chunk では全体像が出ない。
- **関係そのものが答え**: 不正検知（口座→送金→口座の連鎖）、診療経路、部品の多階層トレース。

### Graph RAG が**うまくいかない**ケース（過剰設計の典型）
- 来る問いが**単一事実ばかり**なのにグラフを組む → index コストだけ膨らみ精度は素の RAG と同等（複数ベンダーが「単一文書の 1 fact を引くのに知識グラフは要らない」と明言）。
- **コーパスが小さい**（数百ページ）→ そもそも RAG 自体が不要なことが多い（§5 Anthropic の 200k トークン則）。
- **entity 抽出が難しいドメイン**（曖昧・口語・ノイズが多い）→ グラフが歪み、かえって悪化。

### 2025–2026 の実務コンセンサス: **hybrid**
- 「ゼロから作り直さない。既存の vector 基盤の**上に**グラフ機能を重ねる」が定石。
- 典型構成: **vector で広く拾い、graph で関係を検証/補完**。約 150–200ms のオーケストレーション overhead を許容して **15–25% の精度向上**、という実務報告。
- 本プロジェクト文脈での hybrid は別物（sparse+dense の RRF 融合 = [[03/cycle03_2_rag_ablation_list]] C3）で、これは「グラフ hybrid」ではなく「2 つの retriever の融合」。混同しない。

---

## 4. システム設計時の判断フロー（この順で自問する）

```
Q1. 知識ベースは小さい？（概ね <200k tokens ≒ 500ページ）
     └ Yes → そもそも RAG 不要。全部プロンプトに入れる（+prompt caching）。【Anthropicの指針, §5】
     └ No  ↓
Q2. 来る問いの型は？
     ├ 単一事実 / 局所検索が大半         → 素の RAG（vector or sparse、まずは安い方）
     ├ 固有名詞・数値・完全一致が重要      → sparse(BM25/TF-IDF) を必ず混ぜる（hybrid RRF）
     ├ 多段の関係を辿る / 全体を集約する   → Graph RAG を検討
     └ 上記が混在                       → vector + graph の hybrid（vectorで広く→graphで関係検証）
Q3. Graph RAG を選ぶなら、コストは見合う？
     ├ index 構築 = 全chunk×LLM抽出。10万chunkで数百万tokens・数時間〜数日
     ├ 高すぎる → LazyGraphRAG / DRIFT でコストを 1/25 程度に圧縮できないか
     └ それでも合わない → vector + 上位 reranker で precision を稼ぐ方が安い
Q4. どの構成でも最初に測るのは retrieval recall@k（=天井）。
     └ recall が低いなら、graph化より先に chunk/embedder/reranker を直す。
```

> **設計の鉄則（Anthropic の "Building Effective Agents" と同じ精神）**: **一番単純な構成から始め、単純な方が劣ると実証できた時だけ複雑さを足す**。Graph RAG は「複雑さを足す」側。足す前に「素の RAG の recall を上げ切ったか？」を必ず確認する。

---

## 5. Anthropic はフローチャートを出しているか？ → **No（明確な否定）**

**結論: Anthropic は「RAG vs Graph RAG」を比較したフローチャートも、GraphRAG/知識グラフに言及した文書も出していない。** 公式の「Contextual Retrieval」記事は embeddings / BM25 / contextual 化 / reranking のみを扱い、**GraphRAG・knowledge graph への言及はゼロ**（一次資料で確認）。

Anthropic の意思決定指針は「RAG か Graph か」ではなく**別のレンズ**から来ている。比較を“迂回”していると理解するのが正確:

| Anthropic の公式アーティファクト | 何を言っているか | 本テーマへの含意 |
|---|---|---|
| **Building Effective Agents** | 「最も単純な解から始め、必要な時だけ複雑さを足す。多くの用途は **retrieval + in-context examples 付きの単発 LLM 呼び出しで十分**」。workflow（予測可能・定型）と agent（柔軟・モデル駆動）の使い分けフロー図はある | **これは RAG-vs-Graph のフロー図ではない**。が「単純さ優先」という判断原則そのもの。Graph RAG を足す前の歯止めとして使える |
| **Contextual Retrieval**（記事） | RAG の精度改善は **chunk に文脈を前置してから埋め込む**こと。失敗率削減: Contextual Embeddings **−35%** / +Contextual BM25 **−49%** / +Reranking **−67%**。さらに「知識ベースが **<200k tokens（≒500ページ）なら RAG 自体不要、全部プロンプトに入れろ**（prompt caching が前提）」 | Anthropic の RAG 改善の主眼は **グラフ化ではなく「文脈付き chunk + sparse 併用 + reranker」**。本プロジェクトの ablation 順（chunk→embedder→reranker, [[03/cycle03_2_rag_ablation_list]]）と方向が一致 |
| **Agentic search**（Claude Code） | Claude Code では従来の embeddings+vector DB の RAG パイプラインを**捨て**、grep/glob/file read で**モデル自身が反復探索する agentic search に置換**したら「圧勝した」 | 「どの retrieval アーキか」より**「エージェントに探索の自律性を与える」方が効く**領域がある、という第 3 の立場。グラフとは別軸 |

→ **報告すべき要点**: 「Anthropic に RAG vs Graph RAG のフローチャートを期待しても無い。Anthropic の貢献は (a) “単純さ優先”の設計原則、(b) Contextual Retrieval という RAG の精度改善レシピ、(c) agentic search という代替パラダイム、の 3 つ。GraphRAG は主に **Microsoft Research**（"From Local to Global: A Graph RAG Approach…" 2024、および LazyGraphRAG/DRIFT）の領域」。

---

## 6. 本プロジェクト（Kaggle LLM Science Exam）への適用 — なぜ素の RAG が正解か

| 観点 | 本タスクの実態 | 判定 |
|---|---|---|
| 問いの型 | 科学 MCQ。**「ある 1 文の局所事実」を問う**設問が大半（例: *"Which particle mediates the electromagnetic force?"* → 1 段落で決まる） | **単一事実検索** → 素の RAG |
| 多段関係は要るか | 「A→B→C を辿る」関係推論は**出てこない** | Graph RAG の主戦場ではない |
| 全体集約は要るか | 「コーパス全体のテーマ」を問う設問は**無い** | global search 不要 |
| 現構成 | **sparse TF-IDF → DeBERTa MCQ encoder**（[[02/cycle02_9_why_rag_ensemble_works]]）。dense(gte-small)・reranker は ablation 予定（C1/D1） | 王道。改善は graph 化でなく recall@k 底上げ |
| 失敗モード | **retrieval recall が天井**（A2）。固有名詞・数値設問の取りこぼし（R3 の「数値・年代を問う設問で落ちる」）→ sparse 併用 hybrid(C3) と reranker(D1) で対処 | グラフではなく retriever 改善で解く |

**結論**: Graph RAG を入れても本タスクの精度は上がらず、index コスト（全 chunk × LLM 抽出）だけ増える = **過剰設計**。正しいエンジニアリング判断は「素の sparse/dense RAG を維持し、recall@k を §A2 で測り、chunk(B1)/embedder(C1)/reranker(D1) で天井を上げる」こと。これは Anthropic の Contextual Retrieval（contextual chunk + BM25 + reranker）が示す方向とも一致する。

> 逆に Graph RAG が本プロジェクトで活きる仮想シナリオを 1 つ挙げるなら: 「複数の論文をまたいで因果連鎖（X が Y を引き起こし Y が Z を…）を辿って答える」型の設問が大量に来る場合。だが本コンペの設問分布はそうではない。

---

## 7. 出典

- [GraphRAG vs. Vector RAG: The Architecture Decision Teams Make Too Late (TianPan.co)](https://tianpan.co/blog/2026-04-19-graphrag-vs-vector-rag-architecture-decision)
- [Graph RAG vs vector RAG — 3 differences, pros and cons (Instaclustr)](https://www.instaclustr.com/education/retrieval-augmented-generation/graph-rag-vs-vector-rag-3-differences-pros-and-cons-and-how-to-choose/)
- [GraphRAG vs Vector RAG: Pros, Cons & Hybrid Use Cases (Medium / QuarkAndCode)](https://medium.com/@QuarkAndCode/graphrag-vs-vector-rag-pros-cons-hybrid-rag-use-cases-c6e92b3615d5)
- [GraphRAG Costs Explained (Microsoft Community Hub)](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/graphrag-costs-explained-what-you-need-to-know/4207978)
- [LazyGraphRAG sets a new standard for quality and cost (Microsoft Research)](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/)
- [Introducing DRIFT search (Microsoft Research)](https://www.microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency/)
- [Anthropic — Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)
- [Anthropic — Building Effective AI Agents](https://www.anthropic.com/research/building-effective-agents)
- [Anthropic Replaced Their RAG Pipeline with Agentic Search (robertheubanks.substack)](https://robertheubanks.substack.com/p/anthropic-replaced-their-rag-pipeline)
</content>
</invoke>
