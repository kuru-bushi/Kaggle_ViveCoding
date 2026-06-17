# 04_00 — 診断（失敗モード × 確信度マージン）

## 概要（最初に読む）

**何の文書か**: Cycle04 の分岐を決めるための診断。現ベスト 03_04b パイプライン（TF-IDF→reranker→top5→m2@512）を再走し、問題ごとに失敗モード（検索漏れ/上位漏れ/読解ミス）と確信度マージンを出力。計画 [[../../knowledge/04/cycle04_1_selfroute_plan]]。

**結論（04_00→04_00b で確定）**: ①**official-40 は飽和**（誤答1問＝診断不能）。②そこで **04_00b で非飽和な STEM val（cdeotte held-out 2000）を整備**＝measurement-first 成功。③**coverage を統制した in-corpus サブセットで読解ミスが誤答の67%＝最大** → **本命レバーは「強い reader」**（long-context は上位漏れ33%で副次）。④全体の検索漏れ63%は g-ronimo 同型の coverage-gap アーティファクトで、LB=0.87 が高い以上 **host には非転移＝corpus は据え置き**。**Cycle04 の adjudicator = cdeotte in-corpus サブセット（相対ランキング用・勝者は LB 確認）**。

最終更新: 2026-06-17（04_00b で本命=reader 確定）。

---

## 結果（kernel `llm-science-exam-04-00-diagnostic`, wall 140分, GPU, submit なし）

| val | MAP@3 | n | correct | 読解ミス | 上位漏れ | 検索漏れ |
|---|---|---|---|---|---|---|
| **official-40**（STEM・LB相当分布） | 0.9875 | 40 | 39 | 0 | **1** | 0 |
| **g-ronimo**（一般雑学・分布外） | 0.5650 | 5389 | 2220 | 500 | 304 | **2365** |

**低確信×誤答（本丸）**:
- official: n=1（上位漏れ 1）← **1問では何も決まらない**。
- g-ronimo: n=1267（検索漏れ 905=71% / 読解ミス 224 / 上位漏れ 138）← 検索漏れ主体だが**分布外**。

## 考察（型に沿って・批判的に）

- **設定基準**: 03_04b を max_len 512 で再走（診断は軽く）。失敗モード3分類＋ margin(top1−top2)。proxy=語彙一致 recall。
- **事前の言える化（予測）**: 低確信誤答が 上位漏れ→long-context / 読解ミス→強reader / 検索漏れ→corpus、のどれ主体かで Cycle04 を分岐する、だった。
- **事後考察（断定回避＝情報不足の型）**:
  1. **official-40 は飽和**: 誤答1問（しかも rank-miss）。n=40・MAP0.9875 では失敗モード分布の SE が大きすぎ、**「上位漏れ主因(1/1)」は統計的に無意味**。
  2. **g-ronimo は分布外**: 検索漏れ75% は「STEM コーパスが一般雑学を被覆しない」既知のアーティファクト（memory `project_gronimo_bigval_offdistribution`）。**STEM テストの律速には転移しない**。
  3. **唯一の確かな示唆**: STEM proxy 上で **reader-miss=0・retrieval-miss=0**。→ 「ModernBERT が m2 より賢い」式の reader 世代差（04_01a）と corpus（04_07）は **proxy 上の伸びしろがゼロ**。proxy 上で動かせるのは **上位漏れ(rank-miss)=long-context** だけ。
  4. **最大の未解明＝val↔LB ギャップ**: official 0.9875 ≫ LB 0.871（−0.117）。**飽和した official-40 はこの損失を一切捉えていない**。我々は LB の誤答内訳を見られていない。
- **重要な含意（計画への影響）**: 「reader が次の本命」という当初仮説は **proxy 上では支持されない**（reader-miss=0）。さらに **long-context を試すには ModernBERT 等の長文 reader が必須**（m2=deberta は ~1024 上限）＝**04_01a(reader swap) は 04_01b(深い context) の前提条件で、両者は独立レバーでなく結合**。ModernBERT の価値は「賢さ」ではなく「**長い context を入れる乗り物**」。
- **情報不足→次に必要なもの**: 飽和していない **harder な STEM val** が無いと proxy で律速を診断できない。または **LB を審判にするしかない**。

---

## 04_00b — harder STEM val（cdeotte held-out 2000）結果と本命レバー確定（2026-06-17）

> measurement-first（ユーザー決定）: 飽和していない STEM val を整備。cdeotte/60k-data-with-context-v2 から official-200 重複を除外し held-out 2000問で 03_04b を回した（kernel `04-00b-hardval`, wall 66分・GPU・submit無）。

| val | MAP@3 | 飽和 | 読解ミス | 上位漏れ | 検索漏れ |
|---|---|---|---|---|---|
| official-40 | 0.9875 | 飽和（誤答1） | 0 | 1 | 0 |
| **cdeotte-2000** | **0.6216** | **非飽和（誤答1047）** | 260 | 128 | 659 |

**in-corpus サブセット（検索漏れ659を除く gold が引けている1341問＝host 相当の誤答空間）**:
- 正解 953（71%）／ **読解ミス 260（誤答の67%）→ 強い reader** ／ 上位漏れ 128（誤答の33%）→ long-context。

### 考察（型・3 val 統合・批判的）

- **非飽和な物差しを獲得**: cdeotte-2000 は誤答1047件＝official-40(誤答1) より段違いに高解像。reader 候補の**相対ランキングが可能**になった。
- **絶対値は LB 非較正**: cdeotte 0.62 ≪ LB 0.87。全体の検索漏れ63%は g-ronimo(75%) と同型の **coverage-gap アーティファクト**（広い STEM 話題が 270K 厳選コーパスに無い）。**LB=0.87 が高い＝host は十分カバーされ検索漏れ律速でない** → cdeotte/g-ronimo の検索漏れは host に転移しない（corpus は LB の打ち手でない＝Cycle03 と一致）。
- **本命確定（情報が揃った）**: coverage を統制した in-corpus サブセットでは **読解ミスが最大（67%）**。official-40 飽和では見えなかったが、**非飽和データで「reader が本命」を初めて支持**。long-context（上位漏れ33%）は副次。proxy は paraphrase 被覆を検索漏れに誤計上する向き＝**真の読解ミスはさらに多い可能性**（reader 本命をさらに補強）。
- **断定の限界**: cdeotte は in-corpus でも 71%正答 ＜ LB 87%＝host より難。**絶対較正は LB に劣る → 相対ランキング用に使い、勝者は LB で最終確認**。

### Cycle04 への確定的含意（adjudicator と本命レバー）

1. **adjudicator = cdeotte-2000 の in-corpus サブセット（gold_in_top50=1 の1341問）**。非飽和・STEM・host 相当の誤答空間（読解/上位漏れ）を測れる。reader 候補の相対ランキングに使用、勝者のみ LB。
2. **本命レバー = 強い reader（読解ミス67%直撃）** → 04_01a reader swap は「長文の乗り物」だけでなく**読解力そのものが正当化**された。long-context（04_01b, 上位漏れ33%）は副次。
3. **corpus は据え置き**（検索漏れは coverage-gap アーティファクトで host LB に非転移）。

## 関連
- [[../../knowledge/04/cycle04_1_selfroute_plan]] — Cycle04 計画（本診断で adjudicator と本命レバーを確定）
- `data/tmp/04_00b_out/` — cdeotte/official per-question 診断 CSV
- memory `project_gronimo_bigval_offdistribution` — 広域 STEM val の検索漏れは coverage-gap 由来で host 非転移
