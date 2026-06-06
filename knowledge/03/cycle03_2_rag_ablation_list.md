# Cycle 03: RAG 検討項目の網羅リスト（ablation チェックリスト）

> reader を **m2（= Cycle 01 で使った `OpenAssistant/reward-model-deberta-v3-large-v2`）単独に固定**した上で、RAG（retrieval）の各要素を 1 つずつ動かして val MAP@3 への効果を測る。全体方針は [[cycle03_1_plan]]、通読用の解説は [[cycle03_3_rag_settings_story]]。
> **読み方**: まず §0 の**重要度ランキング**で「どれが効くか・どの順でやるか」をつかむ → §A〜§F の詳細表で各 ablation の実験設計（変数/固定/指標）を見る。各行 = 1 ablation、「変数」だけ動かし「固定」は据え置く（1 変更 1 実験、`knowledge/search/04` §7 原則5）。
> **判定**: val=40 では Δ ≤ 0.025（1 問分）は有意でないと扱う。重要項目は val=200（5-fold）で再確認。

最終更新: 2026-05-31（§0 重要度ランキング追加・A1/B1 詳細化）

---

## 0. 重要度ランキング（これが一番大事 — 上から効く）

### 重要度の付け方（透明性のため明示）
**重要度 ★ = 期待効果サイズ × 基盤性（他の判断を左右するか）× 証拠の強さ**。
- 「期待 ΔMAP@3」は他コンペ/上位解法/本プロジェクト実測からの**目安**（val=40 のノイズ ±0.025 と比較して読む）。
- 「基盤性」が高い項目（診断系）は、スコアを直接動かさなくても**他の全 ablation の前提**になるため ★ を高くしている。

### ティア別ランキング

#### ★★★★★ 最重要（これ無しに他を語れない・必ず最初）
| 順 | ID | 項目 | 期待 ΔMAP@3（根拠） | なぜ最重要か | コスト | 依存 |
|---|---|---|---|---|---|---|
| 1 | **A1** | **RAG 有無（純効果）** | **+0.08〜+0.13**（Cycle02 は +0.137 だが max_len 混入。純効果はやや小さい見込み）| **本サイクルの核心問い「RAG は有用か」そのもの**。全 ablation の基準線(0点)。ユーザー指名①| 低(2 run) | なし |
| 2 | **A2** | **retrieval recall@k 計測** | 直接の Δ は無し（診断）| **retrieval の天井を測る**。recall が低ければ reader も reranker も無駄＝**下流の全判断がこの数字に従う**| 低 | なし |

#### ★★★★ 重要（効果サイズ大 or 羅針盤）
| 順 | ID | 項目 | 期待 ΔMAP@3（根拠） | なぜ重要か | コスト | 依存 |
|---|---|---|---|---|---|---|
| 3 | **B1** | **chunk 長（ジャンクサイズ）** | **±0.02〜0.05**（days は (60,2)〜(150,6) を sweep し LB best で選定）| **ユーザー指名②**。chunk は retrieval recall を直接左右する最上流の設計。§B-詳細 参照 | 中(再chunk+再index) | A2 の計測系 |
| 4 | C1 | embedder（TF-IDF→dense）| ±0.03（Lizhecheng02: gte-small 0.851 vs bge-small 0.822）| 効果サイズの実証あり。言い換え設問を dense が救う。盲信はしない | 中 | Dataset 化 |
| 5 | D1 | reranker（bge-reranker-v2-m3）| +0.01〜0.03（上位 2/4/6 位が採用）| **記事 7 位の最大の空白**＝上位との差別化要素 | 中 | A2(top-50 recall が高い前提)・Dataset 化 |
| 6 | A3 | 誤答 4 分類（ASD/誤答解析）| 診断（Δ無し）| **次に効く層を決める羅針盤**（retrieval-miss なら C/F、reader-miss なら E）| 中(手分析) | P1 が一巡した後 |

#### ★★★ 中（安い・最適点探し）
| 順 | ID | 項目 | 期待 ΔMAP@3 | なぜ | コスト |
|---|---|---|---|---|---|
| 7 | E2 | context 長 / max_length | +0.01〜0.03（4th place 512→1280 steady gain）| 安く steady に効く。diminishing return で止める | 低 |
| 8 | E1 | top-k（注入 chunk 数）| ±0.01〜0.02 | 少=根拠不足/多=ノイズの最適点 | 低 |
| 9 | C3 | hybrid（sparse+dense RRF）| +0.01〜0.02 | sparse と dense の失敗モード補完 | 中 |
| 10 | A4 | train/test context 整合 | 崩すと効果消失（大）| 既に整合済なので「崩したら幾ら落ちるか」の検証 | 低 |
| 11 | F1 | コーパス入替（→Wikipedia-20230801）| ±0.02〜0.05 | 数値欠落の少なさ次第。ただし高コスト | 高 |

#### ★★ 以下 低（余力 / 既実装 / 効果小）
| ID | 項目 | メモ |
|---|---|---|
| B2 | chunk overlap | days は 3 sentence。±0.01 程度 |
| B3 | title/section 前置 | **既に `02_rag_ensemble.py` で実装済**（search_text 連結）。確認のみ |
| C2 | sparse 種別（BM25）| TF-IDF で十分な可能性。±小 |
| C4 | query 構成（q / q+5択 / per-option）| per-option は 5× コストで上限↑ |
| D2 | reranker 投入 top-k | D1 が効いてから微調整 |
| E3 | context 順序 / dedup | 重複段落除去。枠の節約 |
| E4 | context フォーマット | DeBERTa の提示形式感度。効果小 |
| F2 | 複数コーパス併用 | 1st place 流。再現性 trade-off、高コスト |

> **要するに**: まず **A1（RAGは効くか）と A2（retrievalの天井）** で土台を作り、次に**ユーザー指名の B1（chunk size）** と効果サイズ大の C1/D1 に投資、E系の安い最適化を挟み、A3 誤答分類で残りの優先を決める。F（corpus）は高コストなので最後。

---

### 🔍 A1 詳細 — RAG 有無（純効果）※ユーザー指名①
- **これが Cycle 03 の出発点**。Cycle 02 の +0.1375 は max_len 256→512 と retrieval 投入を**同時にやった合算**なので、純 retrieval 効果ではない（[[cycle03_1_plan]] §2）。
- **設計（1 変数のみ）**: reader=m2、**max_len=512 固定**、corpus/top-5 固定で、context の有無だけ変える 2 run。
  - s0-off = closed-book（context 無し、max_len 512）← Cycle01 の closed-book を max_len 統制で測り直し
  - s0-on = TF-IDF top-5 context（既存 `kaggle/02_rag_m2_only/` が val 0.9042）
  - **純 RAG 効果 = s0-on − s0-off**。
- **読み方の例**: s0-off が 0.80、s0-on が 0.90 なら純効果 +0.10。もし s0-off が既に 0.88 まで上がっていたら「Cycle02 の +0.137 の半分は max_len 長文化の効果だった」と判明する。
- 現状: s0-off kernel を push 済・実行待ち（`task_board.md` 中断点）。

### 🔍 B1 詳細 — chunk 長（ジャンクサイズ）※ユーザー指名②
- **chunk = 検索のヒット単位**。大きいと 1 chunk に複数事実が混ざり検索が薄まる／小さいと文脈不足。科学 MCQ は「ある 1 文の局所事実」を問うことが多く、**短め chunk が有利**という仮説（days も 90word/256token を採用）。
- **注意（我々のパイプライン固有）**: 現状コーパス `all-paraphs-parsed-expanded` は**既に段落単位**で、f1 はそれを再分割せず top-5 段落を 1800 字に切って使っている。chunk size を振るには **コーパスを再分割（re-chunk）して index を作り直す**必要がある。
- **sweep する格子（変数）**: `chunk長 × overlap` を days の探索に倣って
  - sentence 単位 / 90 word(3sent overlap) / 256 token / 段落そのまま(=現状) の 4 水準をまず比較。
  - 効けば (60,2)〜(150,6) の細格子へ（days の探索範囲）。
- **固定**: embedder(まず TF-IDF)、top-k、reader=m2、max_len。
- **指標**: まず **recall@k（A2 の計測系）で「正解根拠がどの chunk 長で最も top-k に入るか」**を見て、その後 val MAP@3 で reader 込みの効果を確認（2 段で見ると「retrieval が良くなったのか reader が活かせたのか」を切り分けられる）。
- **判定例**: 段落(現状) recall@5=0.70 → 256token で 0.80 に上がれば chunk 短縮が retrieval を改善した証拠。val もついてくるか確認。

---

## A. 純効果・診断（まず土台を作る）

| # | 検討項目 | 変数 | 固定 | 指標 | 仮説 / 狙い | P |
|---|---|---|---|---|---|---|
| A1 | **RAG on/off**（純 retrieval 効果）| context 有 / 無 | reader=m2, **max_len=512**, corpus, top-5 | val MAP@3 | Cycle 02 の +0.1375 から max_len 効果を除いた**正味の retrieval Δ**を確定（[[cycle03_1_plan]] §2 Step0）| **P0** |
| A2 | **retrieval recall@k 計測**（層別評価）| k=5/10/30/50 | retrieval 構成 | recall@k | 「正解の根拠段落が top-k に入る率」。reader を通す前に retrieval 単体の質を測る。recall が低ければ reader をいくら強くしても天井（`knowledge/search/04` §6）| **P0** |
| A3 | **誤答 4 分類（ASD/誤答解析）** | — | 最良構成の誤答 | 件数分布 | 各誤答を **retrieval-miss / rerank-miss / reader-miss / unanswerable** に分類し「次に効く層」を特定（`knowledge/search/04` §6.3）| **P1** |
| A4 | **train/test context 整合性チェック** | 学習時 context 有/無（推論は常に有）| reader=m2 | val MAP@3 | 推論だけ context を入れて学習に入れないと distribution shift で効果消失。整合の重要度を実測（`knowledge/search/04` 原則4）| P1 |

---

## B. chunk（ジャンクサイズ）— 検索単位の設計

| # | 検討項目 | 変数 | 固定 | 指標 | 仮説 / 狙い | P |
|---|---|---|---|---|---|---|
| B1 | **chunk 長**（ジャンクサイズ）| 90word / 256token / sentence / paragraph | embedder, top-k, reader | recall@k, val | 短文 chunk は局所事実に強く検索精度↑、長文は文脈は豊富だが薄まる。科学 MCQ は局所事実が多い仮説（days は 90word/256tok）| **P1** |
| B2 | **chunk overlap** | overlap 0 / 1sent / 3sent | chunk 長, 他 | recall@k | 境界跨ぎの事実取りこぼし防止。days は 3 sentence overlap | P2 |
| B3 | **chunk への title/section 前置** | text のみ / "title. section. text" | 他 | recall@k | sparse retrieval に固有名詞の手掛かりを与える（既存 `02_rag_ensemble.py` は search_text で連結済）| P2 |

---

## C. retrieval 本体（embedder / sparse / hybrid）

| # | 検討項目 | 変数 | 固定 | 指標 | 仮説 / 狙い | P |
|---|---|---|---|---|---|---|
| C1 | **embedder 入替**（dense）| TF-IDF（基準）/ gte-small / e5-base / bge-base | chunk, top-k, reader | recall@k, val | 本コンペ自前知見では **gte-small が最良級**（Lizhecheng02: 0.851 vs bge 0.822）。盲信せず ablation（[[../02/cycle02_7_rag_improved]] humility note）| **P1** |
| C2 | **sparse の種類** | TF-IDF / BM25 | embedder=同, reader | recall@k, val | BM25 は短query×短chunkで精度↑（2nd/4th place 採用）| P2 |
| C3 | **hybrid（sparse+dense）fusion** | dense単独 / sparse単独 / **RRF 融合** | chunk, reader | recall@k, val | sparse=固有名詞/数値、dense=言い換え、で補完。RRF(k=60) は weight 不要で堅牢（`knowledge/search/04` 原則2、実装 [[../02/cycle02_8_rag_v2_improved_spec.md]] §3）| **P1** |
| C4 | **query 構成** | question のみ / question+5択連結 / 選択肢ごとに別query | retrieval, reader | recall@k, val | 5択を query に混ぜると正解側 chunk を引きやすい一方ノイズも増える。per-option は精度上限↑だが 5× コスト | P2 |

---

## D. reranker（記事に無い・効果サイズ大の本命）

| # | 検討項目 | 変数 | 固定 | 指標 | 仮説 / 狙い | P |
|---|---|---|---|---|---|---|
| D1 | **reranker 有無** | 無し / **bge-reranker-v2-m3** で top-50→top-10 | retrieval, reader | val MAP@3 | recall を上流(top-50)で広く、precision を下流(reranker)で絞る。上位 2nd/4th/6th が明示 reranker、記事 7位は不在＝**最大の空白**（[[../02/cycle02_7_rag_improved]] 改善A）| **P1** |
| D2 | **reranker への投入 top-k** | top-30/50/100 → top-10 | reranker=同 | val | 上流 recall と reranker コストの trade-off | P2 |

---

## E. context 注入（reader への渡し方）

| # | 検討項目 | 変数 | 固定 | 指標 | 仮説 / 狙い | P |
|---|---|---|---|---|---|---|
| E1 | **top-k（注入 chunk 数）** | k=3 / 5 / 10 / 20 | retrieval, reader | val MAP@3 | 少なすぎ=根拠不足、多すぎ=ノイズ/attention希薄化（long-context劣化, arXiv 2510.05381）。最適点を探す | **P1** |
| E2 | **reader max_length / context 長** | 512 / 768 / 1024 | top-k, reader | val MAP@3 | 4th place「512→1024→1280 で steady gain」。ただし diminishing return を見て止める（`knowledge/search/04` 原則3）| **P1** |
| E3 | **context 順序 / dedup** | retrieve順 / score降順 / 重複段落除去 | 他 | val | 重複・近接重複段落が枠を食うのを防ぐ | P2 |
| E4 | **context フォーマット** | `[CTX]..[Q]..[A]` / プレーン連結 / 区切りトークン | 他 | val | DeBERTa への提示形式の感度 | P2 |

---

## F. corpus（コーパス）

| # | 検討項目 | 変数 | 固定 | 指標 | 仮説 / 狙い | P |
|---|---|---|---|---|---|---|
| F1 | **コーパス入替** | MB `all-paraphs-parsed-expanded`(2.1M) / Wikipedia-20230801(bwandowando 6.67M) | retrieval, reader | recall@k, val | 記事の実コーパスは Wikipedia-20230801。数値欠落の少ない方が recall↑の仮説（[[../02/cycle02_7_rag_improved]] 改善D）| P2 |
| F2 | **複数コーパス併用** | 単一 / 2 種を別 context | 他 | val | 1st place は多 dump 併用。再現性 trade-off（必須ではない）| P2 |

---

## 精度を上げるための実行順（03_NN マッピング・確定版）

> 原則: **①測定器を先に整える（noise を期待Δ未満に）→ ②安い reader 側 → ③効果サイズ大の retrieval 本体 → ④余力**。これは「やる順」で、各項目の重要度自体は §0 を見る。
> 背景（数値補正 2026-06-01）: 当初「val=40 SE~±0.06（per-question std 0.4）」としていたが、**std≈0.4 は MAP@3 が [0,1] 有界・平均0.9 では数学的に不可能**（max std≈0.3）。03_01 の `analysis_*.csv` から計算した**真の std は 0.17〜0.27 → 公式 val=40 の実 SE は ±0.027〜0.04**（想定の約半分）。それでも chunk gap 0.033 は SE_diff≈0.05 未満＝**やはり区別不能**なので「先に noise を潰す」結論は不変。
> **測定方法の決定（ユーザー 2026-06-01）**: 5-fold（公式200・5×GPU）ではなく、**単一train + 二重val のハイブリッド**を採用 — 公式 val=40（gold分布アンカー, ±0.027）+ **g-ronimo 大val 5389（一般Wikipedia, SE~±0.003, 高解像ランキング）**。g-ronimo で相対順位→公式40で方向確認→最終のみLB。GPU 1×/config（5-foldの5×を回避）。

| 順 | 実験 | 変える param（§記号）| 状態 | なぜこの順か |
|---|---|---|---|---|
| **03_01** | chunk size | B1（sentence/256token/paragraph）| ✅ 実施・**暫定**（`report/03/03_01`）| 検索単位の当たりを掴む。最適は未確定 |
| **03_02** | **測定地固め + max_len(E2) + chunk再比較(B1決着)** | **二重val化(公式40+g-ronimo大val) ＋ E2(max_len 512↔1024) ＋ token256 vs paragraph を予算↑で再走** | 🔵 **次（詰め込み版・ユーザー指示で3つ同梱）**| 測定器を強化しつつ、その上で max_len と chunk 交絡を同時に閉じる。基盤は独立サイクルにせず 03_02 に内包 |
| 03_03 | top-k 注入数 | E1（k=3/5/10/20）| ⬜ | reader 側で安い。※±0.01-0.02 は g-ronimo 大val(±0.003)でこそ解像可 |
| 03_04 | embedder | C1（TF-IDF→gte-small）| ⬜ | **効果サイズ最大(±0.03)**・recall 底上げ。要 gte-small Dataset |
| 03_05 | reranker | D1（bge-reranker-v2-m3, top-50→上位）| ⬜ | reader-miss を「最良 chunk を先頭」で直接緩和。要 reranker Dataset |
| 03_06+ | hybrid / overlap / query / corpus | C3 / B2 / C4 / F1 | ⬜ | 余力。**A3 誤答4分類**の示唆（retrieval-miss か reader-miss か）で優先決定 |

- すべて **reader=m2 単独固定・1 変更 1 実験**。**03_02 で作る二重 val ハーネスを 03_03 以降も使い回す**（reader 学習は公式160のみ・g-ronimo は eval 専用）。
- A2(recall@k) と A3(誤答4分類) は各 run の出力に同梱済（評価系を流用）→ 専用 run は不要、各実験で同時取得。
- **実行ポリシー（CLAUDE.md §3-bis）**: 学習・推論は 100% Kaggle T4（push 先）。ローカル GPU 学習禁止、ローカルは数秒ドライラン（py_compile / 出力列チェック）のみ。結果は Kaggle Notebook ログ + `analysis_*.csv` から取る。

> 各 ablation の結果（val Δ・recall・所見）は `report/03/03_NN_*.md` に 1 実験 1 ファイルで記録。「効かなかった」も必ず残す（`knowledge/search/04` §7.2）。

---

## 関連
- [[cycle03_1_plan]] — Cycle 03 全体計画（reader 単純化の根拠・Step0・完了定義）
- [[../02/cycle02_8_rag_v2_improved_spec.md]] — dense/hybrid/reranker の具体実装（C1/C3/D1 の実装はここ）
- [[../02/cycle02_9_why_rag_ensemble_works.md]] — Cycle 02 で RAG が効いた理由（仮説の出発点）
- `knowledge/search/04_rag_build_and_iterate.md` — 層別評価・誤答 4 分類・1変更1実験の原典
- `knowledge/search/02_rag_accuracy_quantitative_impact.md` — 各 lever の定量効果幅
</content>
