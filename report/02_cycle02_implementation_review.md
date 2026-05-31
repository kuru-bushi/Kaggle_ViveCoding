# Cycle 02 実装レビュー — RAG 投入と記事構成アンサンブルの振り返り

> **このファイルの役割**: Cycle 02 で何を・なぜ・どう実装し、どこでつまずき、何を学んだかを
> **後から振り返って再現・再開できる粒度**で 1 本に集約した振り返り文書。図中心・意思決定中心。
> - スコアの正本 → [[02_score_report.md]]
> - 「なぜ精度が上がるか / RAG 評価」の理論 → [[../knowledge/02/cycle02_9_why_rag_ensemble_works.md]]
> - 3 案の設計詳細 → `knowledge/02/cycle02_{5,6,7}_*.md`
> - 一次情報（記事全文）→ `data/tmp/days_jina.txt`（[[../knowledge/12_web_fetch_jina_reader.md]] で取得）
>
> ⚠️ **重要な前提**: Cycle 02 は **Kaggle T4 で実行（push）まで完了したが、LB へ submit はしていない**。
> 数値はすべて **val MAP@3（公式 train 200 行の 80/20 hold-out, val=40, SEED=42）**。LB は未取得。

最終更新: 2026-05-31

---

## 0. 30 秒サマリ

- **やったこと**: Cycle 01 の closed-book アンサンブル（val 0.7958）に **RAG（TF-IDF retrieval で Wikipedia STEM 段落を context 注入）** を足した。
- **結果（val）**: 3 構成を実装 → **f1 ensemble 0.9333** / g1 m2単独 0.9042 / 案① cascade 0.8750。
- **最大の学び**: **RAG が精度向上の主因**（+0.1375）。一方 **「複雑さ ≠ 精度」**——最も複雑な記事忠実 cascade が最下位だった。
- **次**: Cycle 03 で reader を m2 単独に単純化し、RAG を系統的 ablation（`knowledge/03/`）。

---

## 1. 出発点と目的

### 1-1. Cycle 01 の到達点（closed-book）

```
Cycle 01: retrieval なし（モデルの暗記だけで 5 択を解く）
  m1 microsoft plain      val 0.4042   Public 0.388
  m2 OpenAssistant reward  val 0.7958   Public 0.682   ← 最強
  m3 deepset squad2        val 0.6458   Public 0.592
  ensemble (mean+max)      val 0.7958   Public 0.684   ← ボード最良
```

ボトルネック（Cycle 01 R3 で特定）: **固有名詞・年代・数値・定義を問う設問**。モデルの重みに無い知識は当てられない。

### 1-2. Cycle 02 の目的

> days 7th place 解法（Public 0.931）をベースに、**retrieval を入れて上限を引き上げる**。

記事を `r.jina.ai` 経由で全文再取得して判明した、**手元ナレッジの誤り**を先に訂正した:

| 項目 | 旧ナレッジ（誤） | 記事の実際（正） |
|---|---|---|
| コーパス | cirrussearch | **Wikipedia-20230801 + MB 270K + Cohere**（cirrussearch は出てこない） |
| 構成 | DeBERTa 固定 | **8 DeBERTa + 3 LLM = 11、4-stage cascade** |
| 精度の主役 | retrieval | retrieval **かつ** LLM reader |

→ この訂正を踏まえ、Cycle 02 を **3 つの案**に整理した（§2）。

---

## 2. 戦略 — なぜ 3 案にしたか（意思決定の中心）

記事の最終構成（11 モデル cascade）は重い（LLM 学習が必要）。**いきなり全部は作らず、依存関係と実装コストで 3 段に分解**した。

```
       記事の最終形 = 11 モデル 4-stage cascade (Public 0.931)
                          │
        ┌─────────────────┼──────────────────┐
        ▼                 ▼                  ▼
   案③ RAG基盤        案② 既存3モデル        案① 記事忠実
   (retrieval)         ensemble             cascade
   = context生成       = reader+集計         = 全部入り
        │                 │                  │
   他案の前提 ◄───依存────┤                  │
                          │   ◄───LLMをm1/m2/m3に置換───┘
                          ▼
                  「今すぐ Cycle01 を超える」最短路
```

### 意思決定 1: なぜ TF-IDF コーパスは `mbanaei/all-paraphs-parsed-expanded`（270K STEM）か

- 記事の "MB 270K + TF-IDF" と**同一手法・同一コーパス**。
- 6.67M の Wikipedia-20230801 full より**圧倒的に軽い**（549MB、Kaggle Dataset マウントで Notebook 内完結、ローカル DL 不要）。
- 「急ぎ・最小・ローカル GPU を使わない」という制約に最適。

### 意思決定 2: なぜ reader を新規 LLM でなく Cycle 01 の m1/m2/m3 にしたか

- **新規学習ゼロ**で済む（m1/m2/m3 は学習済 Kaggle Dataset を流用）。
- 記事の 4th stage LLM 3 つを **m1/m2/m3 に置換**すれば、LLM 学習なしで 4-stage 構造を再現できる（ユーザー指示 2026-05-31）。
- → 案①が「重くて後回し」から「今すぐ実装可能」に変わった。

### 意思決定 3: なぜ「学習・推論は 100% Kaggle」に徹したか

- Code Competition は push するとコードが **Kaggle T4 上で学習・推論**し submission.csv を生成する。**ローカル GPU で学習する必要がそもそも無い**。
- ローカル GPU 学習は WSL2 I/O 制約で非常に遅い。**push は 1 日制限が無い**（消費は GPU 週 30h のみ）ので、配線確認も Kaggle 上で何度でもできる。
- → CLAUDE.md §3-bis / §4-0 に明文化（この Cycle の運用ルール確立が成果の 1 つ）。

---

## 3. 実装したパイプライン（図）

### 3-1. 共通の RAG パイプライン（全案共通の前段）

```
┌─────────────────────── オフライン的前処理（Notebook 先頭で 1 回）─────────────────────┐
│                                                                                      │
│  mbanaei/all-paraphs-parsed-expanded                                                 │
│  (270K STEM 記事 → 2,101,279 段落, cols: title/section/text)                          │
│        │                                                                             │
│        ▼  search_text = title + ". " + section + ". " + text                          │
│  TfidfVectorizer(stop_words=en, ngram=(1,2), max_features=2M).fit()  ── ~530s         │
│        │                                                                             │
│        ▼  (2,101,279 × 2,000,000) 疎行列                                              │
└────────┼─────────────────────────────────────────────────────────────────────────┘
         │
         │   各設問（train 160 + val 40 + test 200 = 400 query）
         │   query = prompt + " " + A + B + C + D + E
         ▼
  q_mat @ corpus_mat.T  → 各 query の段落類似度（疎）→ 上位を取得  ── ~550s
         │
         ▼
  context = 上位段落の text を連結（最大 1800 字）
         │
         ▼  ★ train にも test にも context を付与（train-test consistency）
  text_a = "{context} {prompt}",  text_b = 各選択肢
         │
         ▼
  AutoModelForMultipleChoice（DeBERTa-v3-large, max_len 512, fp16, T4）
         │
         ▼  5 択 softmax 確率
   各案の集計（§3-2 / §3-3）→ top-3 → submission.csv
```

**核心の設計判断**: context を**学習時にも注入**。推論時だけ渡すと reader が context を読めず効果ゼロになる（`knowledge/search/04` 原則4）。これが効果の出た核心。

### 3-2. f1 ensemble（案②）/ g1 m2単独 の構成

```
        context 付き入力（top-5 段落）
                 │
    ┌────────────┼────────────┐
    ▼            ▼            ▼
  m1 microsoft  m2 OpenAssist  m3 squad2     ← 各々 train.csv で fine-tune (3 epoch)
    │            │            │
  softmax      softmax      softmax          ← 各 (n_test, 5)
    └────────────┼────────────┘
                 ▼
   score(id,opt) = mean_models(P) + max_models(P)    ← days 7th-place の集計
                 ▼
            top-3 → submission.csv             … これが f1 ensemble (val 0.9333)

   g1 m2単独 = 上図の m2 だけを使う（集計なし）     … val 0.9042
```

- **mean 項**=分散を下げる、**max 項**=どれか 1 モデルの強い確信を拾う。
- g1 は f1 の部分集合（同じ m2 を単独で読むだけ）。1 回の設計で 2 提出を兼ねる狙い。

### 3-3. 案① cascade（記事の 4-stage 忠実再現、LLM→m1/m2/m3 置換）

記事の「11 スロット = モデル × context」を、我々の「3 モデル × TF-IDF top-20 を 4 つの TTA view に分割」で再現:

```
 retrieve top-20 段落 →  4 つの TTA view に分割（記事の TTA と同じ発想）
   view A = 段落[0:5]            （上位 5）
   view B = 段落[0] + [5:10]      （首位 + 6-10位）
   view C = 段落[0] + [10:15]
   view D = 段落[0] + [15:20]

┌──── 11 スロット（記事の重み表のモデル列を m1/m2/m3 に対応）────────────────┐
│ slot model/view stage weight   記事の対応行         実測 val(per-slot)      │
│  1   m1/A      1st   1.0    DeBERTa v1            0.4125  ← 1st が最弱(!)   │
│  2   m1/B      2nd   1.0    DeBERTa v1            0.3375                    │
│  3   m1/A      3rd   0.5    DeBERTa v2            0.4125                    │
│  4   m1/C      3rd   0.5    DeBERTa v2            0.3708                    │
│  5   m3/A      3rd   0.5    DeBERTa 1024          0.9000                    │
│  6   m3/C      3rd   0.5    DeBERTa 1024          0.8708                    │
│  7   m3/D      3rd   0.5    DeBERTa v3            0.8292                    │
│  8   m3/B      3rd   0.5    DeBERTa v3            0.8292                    │
│  9   m1/A      4th   1.25   Mistral-RM ←置換      0.4125                    │
│ 10   m2/B      4th   1.5    Mistral-RM ←置換      0.8750                    │
│ 11   m3/A      4th   1.25   OpenOrca13B ←置換     0.9000                    │
└──────────────────────────────────────────────────────────────────────────┘

 cascade ゲート（記事: max prob で難問だけ後段へ）:
   1st  ─ raw softmax max > 0.95 なら確定 ─┐ 超えなければ
   2nd  ─ raw softmax max > 0.90 なら確定 ─┤ 次stageへ
   3rd  ─ raw softmax max > 0.70 なら確定 ─┤
   4th  ─ 残った難問すべて                 ─┘
   各問は確定時点までの累積 weighted(mean+max) を最終スコアに採用
```

**実測の結末**: 全 40 問が 4th まで素通り（`finalized: {4th: 40}`）→ **cascade 0.8750 = flat 0.8750**。理由は §5。

---

## 4. 試行錯誤の時系列（つまずきと対処）

```
 [1] f1/g1 実装 ─ 既存 ensemble Notebook に retrieval を追加
      │  ローカル配線 smoke（GPUあり, synthetic corpus, 1step）… 0.8min OK
      ▼
 [2] f1 push v1 ─ Kaggle T4 ─ 42.4min ─ val 0.9333 ✅
 [3] g1 push v1 ─ Kaggle T4 ─ 22.5min ─ val 0.9042 ✅
      │
      ▼
 [4] 案① cascade 実装 ─ 11 slot, 4-stage
      │  ローカル smoke を max_len=96 で実行 → Truncation error
      │   ⚠️偽陽性: 96 が短すぎて only_first が option を残せなかっただけ。
      │            本番 512 では出ない。「縮めすぎ smoke のエラーは本番バグと限らない」
      ▼
 [5] cascade push v1 ─ ❌ OOM（m3 学習直前）
      │   原因: 3 trainer を同時にメモリ保持していた
      │   対処: 「1 モデル学習 → 全 view 予測 → 解放」に変更（GPU に常に 1 モデル）
      ▼
 [6] cascade push v2 ─ 46.7min ─ val 0.8833、だが finalized:{4th:40}
      │   発見: cascade ゲートが全く発火していない（cascade=flat）
      │   原因A: ゲート判定を weighted blend で行っていた（記事は raw softmax）← 実装バグ
      │   対処: ゲートを raw per-stage softmax max で判定に修正 + per-slot val ログ追加
      ▼
 [7] cascade push v3 ─ 47.7min ─ val 0.8750、やはり finalized:{4th:40}
          結論: ゲートバグは直ったが、**それでも発火しない**。
                原因B（構造的）: 1st stage が m1/A(microsoft, val 0.41)。
                raw softmax max が 0.95 に届かない → 全問素通り。§5
```

> 配線確認はすべて **push（Kaggle 上実行）** で行い、submit の 1 日枠は 1 度も消費していない。push に回数制限が無いからこそ取れた動き。

---

## 5. 最大の知見 — 「複雑さ ≠ 精度」がなぜ起きたか

### 5-1. 実測の階段

```
 val MAP@3
 0.9333 ┤ ███████████████ f1 ensemble（3モデル mean+max）       ← 最良
 0.9042 ┤ █████████████   g1 m2単独
 0.8750 ┤ ████████████    案① cascade（11 slot, 最も複雑）       ← 最下位(!)
 0.7958 ┤ █████████       (参照) Cycle01 closed-book ensemble
        └──────────────────────────────────────────────
        最も単純な mean+max が、最も複雑な cascade に勝った
```

### 5-2. なぜ記事忠実 cascade が負けたか（バグではなく構造）

記事の weight 表を忠実コピーした結果、**累積 weight が実力と逆**になった:

```
 モデル        実力(val)   cascade累積weight    あるべき方向
 m1 microsoft   0.41        4.25 ←最大          小さくすべき
 m3 squad2      0.90        3.25               中
 m2 OpenAssist  0.90        1.50 ←最小          大きくすべき
                            ↑ 最弱に最大、最強に最小（逆転）
```

- 動かぬ証拠: **cascade 0.8750 < 最良単体 0.90**。アンサンブルが構成メンバー最良を下回る = weight が逆。
- **なぜ記事では機能したか**: 記事の 8 DeBERTa は全部 val 0.78–0.88（数千行学習）で**実力が揃っていた**。weight 差があっても破綻しない。我々の 3 モデルは 0.41〜0.90 と**実力差が大きすぎ**、忠実な weight 配分が弱モデルを過大評価した。
- ゲート不発も同根: 1st stage に最弱 microsoft が来る → raw softmax が 0.95 に届かず全問素通り。記事は 1st に有能なモデルを置いていた。

### 5-3. 一行の教訓

> **上位解法の「構造」は移植できるが、「ハイパラ（weight・閾値・stage 配置）」は自分のモデル実力プロファイルに合わせて再調整が要る。盲目的コピーは弱モデル過大評価を生む。**

---

## 6. RAG 評価のまとめ（詳細は knowledge/02/cycle02_9）

```
 closed-book → open-book の val 変化（同一モデル・同一分割）
 m1 microsoft  0.40 ──────────────► 0.85   Δ +0.45  ★最大（知識ゼロreaderに知識を外挿）
 m2 OpenAssist 0.80 ──────► 0.90          Δ +0.11
 m3 squad2     0.65 ──X──► 0.32          Δ −0.33  (fp16 grad_norm=inf の学習不安定。RAGのせいではない)
 ensemble      0.80 ──────────► 0.93     Δ +0.14
```

- **RAG が主因**: plain microsoft の +0.45 が最も純粋な証拠（context = 知識の外挿）。
- ⚠️ **厳密には純 retrieval 効果ではない**: f1 は max_len も 256→512 に同時変更。純化には「同 max_len で closed-book」比較が要る → **Cycle 03 の Step 0**。
- **RAG の弱点**: ① squad2 が context 長 512 + fp16 で学習不安定（grad_norm=inf, run ごとにランダム発生）② TF-IDF は言い換えに弱い（dense/reranker で改善余地 → 案③）。

---

## 7. 成果物の所在（再開用インデックス）

| 種類 | パス | 中身 |
|---|---|---|
| 提出 Notebook f1 | `kaggle/02_rag_ensemble/` | 3モデル mean+max（val 0.9333） |
| 提出 Notebook g1 | `kaggle/02_rag_m2_only/` | m2単独（val 0.9042） |
| 提出 Notebook 案① | `kaggle/02_days_cascade/` | 11 slot cascade（val 0.8750, v3） |
| スコア正本 | `report/02_score_report.md` | val 実数 + cascade 診断 + R1–R5 |
| RAG 理論評価 | `knowledge/02/cycle02_9_why_rag_ensemble_works.md` | なぜ精度が上がるか |
| 3 案設計 | `knowledge/02/cycle02_{5,6,7}_*.md` | 案①/②/③の詳細 |
| 実行ログ | `data/tmp/k02_{ens,m2,casc}/*.log` | Kaggle T4 raw ログ |
| 記事一次情報 | `data/tmp/days_jina.txt` | days 7th writeup 全文 |

> **未実施**: LB submit（自主 1/日の希少枠を温存）。submit すれば val↔LB ギャップ（Cycle 01 では val が +0.08〜0.11 楽観）を確定できる。

---

## 8. Cycle 03 への申し送り

1. **reader を m2 単独に単純化**（cascade/ensemble の複雑さは精度に寄与せず。m2単独 0.904 が ensemble 0.933 に肉薄）。
2. **純 RAG 効果の確定**（Step 0）: max_len=512 で context on/off を比較し、retrieval 単独 Δ を純化。
3. **retrieval 強化**（案③ `cycle02_7`）: TF-IDF → dense(gte-small) + hybrid + bge-reranker。
4. **squad2 の学習安定化** or **squad2 を外す**判断（fp16 grad_norm=inf 対策）。
5. **初の LB 取得**: val 0.93 が LB でどこまで出るか（val=40 ノイズ + Public 難設問偏在の影響を測る）。
6. 詳細計画: `knowledge/03/cycle03_1_plan.md` / ablation リスト: `knowledge/03/cycle03_2_rag_ablation_list.md`

## 関連
- [[02_score_report.md]] / [[../knowledge/02/cycle02_9_why_rag_ensemble_works.md]]
- `knowledge/02/cycle02_{5,6,7}_*.md`（3 案設計）
- [[../knowledge/12_web_fetch_jina_reader.md]]（記事取得手段）
- `CLAUDE.md` §3-bis（Kaggle 学習徹底）/ §4-0（push と submit の使い分け）
