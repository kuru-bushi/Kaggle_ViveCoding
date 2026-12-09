# Cycle 04 — 有名 routing 手法の比較（1週間計画）

## 1. 目的と概要（最初に読む）

**何の計画か**: 「有名な routing（質問ごとに安い段／高い段を振り分ける）手法をいくつか試す」1週間ロードマップ。reader 強化（04_01）で「素の encoder 差し替えは 160 問データ希少で m2 を超えられない」と確定 → 打開策として **fine-tune 不要の生成 LLM（Qwen）を long-context reader として立て**、m2-short と Qwen-long を **routing で使い分ける**ことで現ベスト 0.871 超を狙う。

**なぜ routing か（機序）**: 04_00b 診断で cdeotte in-corpus 誤答の **67%=読解ミス・33%=上位漏れ**。読解ミスは「強い reader（Qwen）」、上位漏れは「深い context（long）」で救える可能性。ただし全問 long にすると易問が**希釈**で悪化しうる → 「難問だけ Qwen-long に回す」routing が効く余地がある。これを**有名手法の振り分けルールで比較**する。

**結論（方針）**: **Qwen を疎通（Day1）→ Qwen-long の per-q を1本取得（Day2-3）→ m2-short(既存) と組合せ routing 3手法を offline 比較（Day4）→ GPU 余りで深さ/量子化を厚く（Day5）→ 最良を test submit（Day6）→ まとめ（Day7）**。retrieval は Cycle03 確定の TF-IDF→bge-reranker(q=prompt) を据え置き。

**advisor 反映（2026-06-20）の最重要3点**:
1. **ゲートは「m2 全体超え」ではなく相補性**: routing が効くのは「Qwen が難問サブセット（低 margin / gold not in top5）で m2 に勝つ」とき。全体で勝つ必要はない（全体で勝つなら全問 Qwen にすればよく routing 不要）。撤退判定を「m2 全体超え」で書くと routing が効くケースを誤って捨てる。
2. **最初の push は安価な Qwen 疎通に縮める**: 週の最大リスクは routing 比較でなく **Qwen-7B-4bit が T4 kernel で動くか**。数問の wiring-check で潰してから full run。
3. **routing 3手法はほぼ offline**: 信号は既存 per-q CSV（`margin`/`top1_prob`/`gold_in_top5/50`）で振れる。GPU 予算は「routing 比較」でなく **Qwen run** に乗る。

最終更新: 2026-06-20（新規作成・advisor レビュー反映）。

---

## 2. 用語集

- **routing（ルーティング）**: 質問ごとに「安い段（m2-short）／高い段（Qwen-long）」のどちらで解くか振り分けること。
- **m2-short アーム**: 現行 reader（OpenAssistant reward-deberta-v3-large）× top5@512。**既存**（per-q = `data/tmp/04_00b_out/diag_cdeotte_hardval.csv`、cdeotte 2000）。
- **Qwen-long アーム**: 生成 LLM Qwen（4-bit 量子化）× 深い context（top20@4k 等）。**本計画で新規取得**。
- **相補性（complementarity）**: 2 つの reader が「違う問題で勝つ」性質。routing の価値はここにある（全体優越ではない）。
- **confidence margin**: MCQ で top1 と top2 の確率差（無次元 0〜1、大きいほど自信）。
- **answerable 判定**: 生成 LLM に「今の文脈で答えられるか」を自己申告させる信号（Self-Route の核）。
- **per-option likelihood scoring**: 自由生成のパースでなく、5 選択肢それぞれの尤度 P(option) を計算してスコア化する MCQ 解法。MAP@3 が安定し margin/confidence も同 pass で取れる（advisor 推奨）。
- **adjudicator（審判）**: 相対ランキング用の手元 val。本 Cycle = **cdeotte in-corpus サブセット（gold_in_top50=1 の 1341 問）**。official-40 は飽和、g-ronimo は分布外なので相対比較に使わない。絶対値は LB 非較正（in-corpus 71% ＜ LB 87%）→ 勝者は LB 確認。
- **MAP@3**: コンペ公式指標（無次元 0〜1・大きいほど良い）。

---

## 3. 試す「有名 routing 手法」（信号の比較）

各問を m2-short / Qwen-long に振り分ける**決定ルール**を、有名研究から信号だけ借りて比較する（論文は自由記述向けなので丸ごとは移植しない＝1変更1実験）。**信号は既存 per-q で振れるので routing 比較自体は offline**。

| 手法 | 振り分け信号 | 出典（要出典確認） | 取得元 |
|---|---|---|---|
| **Adaptive-RAG**（confidence） | m2 の confidence margin が低い問を Qwen-long へ | Jeong+ 2024, arXiv 2403.14403 | 既存 per-q `margin`/`top1_prob` |
| **CRAG**（retrieval evaluator） | 検索品質が低い問（gold not in top5・rerank score 低）を Qwen-long へ | Yan+ 2024, arXiv 2401.15884 | 既存 per-q `gold_in_top5/50` + rerank score |
| **Self-Route**（answerable） | Qwen 自身が「unanswerable」と申告した問を long へ | Li+ 2024（元動機=コスト削減） | **Qwen run の同 pass で answerable を吐かせる** |

**比較対象（baseline・上限）**: ①全問 m2-short（現行）②全問 Qwen-long（uniform）③**oracle**（各問で正解した方を採る＝routing 上限）。oracle と uniform の差が「routing の伸びしろ」、各手法が oracle にどれだけ迫るかで優劣。

---

## 4. ロードマップ（§7-bis 固定フォーマット・7列）

| NN | レバー | 調整パラメータ（変数・水準）＝チューニング列 | 仮説 | 証明したいこと | push数 | submit数 |
|---|---|---|---|---|---|---|
| **04_R0** | Qwen 疎通 | Qwen-7B-Instruct 4-bit を T4 kernel で **数問**ロード→per-option 尤度→answerable 出力 | bitsandbytes 4-bit が Kaggle torch2.10 で動く | **技術ゲート**: ロード・尤度スコア・answerable が parseable に出るか（full run 前の即死潰し）。審判=実行ログ | 1 | 0 |
| **04_R1** | Qwen-long アーム | reader=Qwen-long, context=top20@4k 固定。cdeotte2000+official40+g-ronimo の **per-q（correct/margin/answerable/gold_in_top5/50）** を出力 | 生成 LLM は少データ問題を回避し読解ミスを減らす | long アームの取得。**相補性ゲート**: 層別（低margin / gold not in top5）で Qwen-long が m2-short と**異なる勝ち方**をするか。審判=cdeotte in-corpus | 2 | 0 |
| **04_02** | 希釈チェック | m2-short vs Qwen-long を **易問/難問 別**に層別比較（04_R1 ログから・新規 run 不要） | long は難問で＋・易問で−（希釈）なら routing に意味 | 希釈が実在するか／相補性があるか。無く Qwen が全敗なら**撤退**。審判=cdeotte in-corpus 層別 | 0 | 0 |
| **04_R2** | routing 比較 | Adaptive-RAG(margin τ {.2,.35,.5,.65,.8} 掃引) / CRAG(retrieval gate) / Self-Route(answerable) ＋ oracle・uniform（**offline**） | 難問だけ long に回すと両 uniform 超 | どの routing が oracle に最も迫り uniform を超えるか。審判=cdeotte in-corpus→最良のみ LB | 0 | 0 |
| **04_R3** | GPU 余り活用 | 最良 routing で Qwen-long の **深さ {top5@1024, top50@8k}** ／ 量子化 {4bit, 8bit} を追加で振る | 深さ・量子化精度で long アームが強くなる余地 | 枠（30h）を使い切り long アームを出し切る（節約しすぎない）。審判=cdeotte in-corpus | 2 | 0 |
| **04_R4** | 最終 submit | 最良 routing 構成を **test 200 問で end-to-end**（m2+Qwen+routing を1 kernel で）→ submission.csv | routing が LB で 0.871 を超える | LB で現ベスト超えか。審判=**LB**（公式 Public/Private） | 2 | 2 |

**push/submit 合計（見積り）**: push **9**（1+2+0+0+2+2）/ submit **2**（最終 04_R4 のみ）。
- **submit 日割り**: Day1〜5 は submit 0（全て push で per-q を取り offline 比較）。**Day6（04_R4）に最良 1〜2 本のみ submit**（5/日 枠に余裕、自主1/日に注意し2本なら2日に分けるか同日Kaggle枠で）。

---

## 5. GPU 予算（週 30h・§7-quater 準拠）

各 push の想定 wall（T4・本プロジェクト実測ベース: 04_00b の m2×cdeotte2000 が 66分）と、Qwen-7B-4bit は deberta-large より 1問あたり重い点を加味した見積り。

| Day | 実験 | push | 想定 wall/本 | 小計 |
|---|---|---|---|---|
| Day1 | 04_R0 Qwen 疎通（数問） | 1 | ~0.3h | 0.3h |
| Day2-3 | 04_R1 Qwen-long full（debug+clean） | 2 | ~3.5h | 7.0h |
| Day4 | 04_02 / 04_R2（offline） | 0 | — | 0h |
| Day5 | 04_R3 深さ@8k / 8bit | 2 | ~4.5h | 9.0h |
| Day6 | 04_R4 test end-to-end | 2 | ~3.0h | 6.0h |
| **週合計** | | **7 GPU 本**(+R0) | | **~22.3h** |

- **30h 枠に対し残余 ~7.7h**。§7-quater「節約しすぎない」に従い、**Day5(04_R3) を弾性日**として残余を充てる: 余れば Qwen 量子化のもう1水準・context 深さの中間点・別 Qwen サイズ（3B/14B）を追加 push して検証を厚くする。
- **再利用で GPU 節約しつつ枠は埋める**: retrieval pool（top-50 reranked）を Day1 で dataset 化し、Qwen run は pool を load して retrieval/rerank をスキップ（各 run の数十分節約）。その分を深さ/量子化の追加水準に回す。
- 30h を超えそうなら Day5 の追加水準を枝刈り（診断が示す律速＝読解ミスに集中）。

---

## 6. 日次ロードマップ（条件分岐つき）

```
Day1  成果物完了(CLAUDE.md+本計画) ／ Qwen weights を Kaggle dataset 化(no-internet) ／
      retrieval pool(top-50 reranked) を dataset 化 ／ 04_R0 Qwen 疎通 push【ゲートa:技術】
        └─ 疎通NG → bitsandbytes/torch 非互換を調査・別量子化(awq/gptq)に切替 or Qwen 断念→①データ拡張へ
Day2-3 04_R1 Qwen-long full run（per-q: correct/margin/answerable/gold_in_top5/50）
        └─【ゲートb:相補性】層別で Qwen-long が難問で m2 に勝つ箇所があるか
             ├─ 相補性あり → Day4 へ
             └─ 全層で m2 が勝つ(相補性ゼロ) → routing 無価値 → 撤退（reader 戦略を①データ拡張に変更）
Day4  04_02 希釈チェック(offline) ＋ 04_R2 routing 3手法比較(offline, oracle/uniform 込)
        └─ 最良 routing を確定（oracle に最も迫り uniform 超のもの）
Day5  04_R3 GPU 余り活用: 最良 routing の Qwen-long 深さ@8k / 8bit を追加 push（枠を使い切る）
Day6  04_R4 最良構成を test end-to-end → submit（最良1本、余力で代替1本）【ゲート:LB 0.871 超か】
Day7  report/04 + score_report 更新（§7-bis 表再掲・R1-R5・§7-ter 推奨パラメータ概要）・採用判断
```

---

## 7. 各レバーの設定基準・予測（考察の型）

- **04_R0 Qwen 量子化**: 設定基準＝T4 16GB に 7B を載せるには 4-bit 必須（**要出典確認**＝Kaggle torch2.10 で bitsandbytes 動作を実機ログで確認）。予測: 疎通すれば full run、ダメなら awq/gptq か Qwen-3B へ縮小。
- **04_R1 context 深さ top20@4k**: 設定基準＝03_02「512→1024 で LB +0.018」（実測）＋ long-context の上位漏れ救済仮説。予測: m2-short が落とす「gold in top6-20」の問で Qwen-long が拾えば相補性が立つ。
- **04_R2 routing 信号**: 設定基準＝Adaptive-RAG=複雑度分類（margin で近似）／CRAG=retrieval 品質評価／Self-Route=answerable 自己申告（**いずれも要出典確認**）。予測: oracle 上限に最も迫る信号が勝つ。margin は m2 自身の自信なので「m2 が自信ない＝Qwen に回す」が素直に効くと予想。
- **批判的検証**: cdeotte in-corpus は SE があり小差はノイズ。最良 routing のみ LB で確認。論文・スコアの引用は実在確認まで「要出典確認」を外さない（memory `feedback-param-basis-and-consideration`）。

---

## 8. 推奨パラメータ概要（★Cycle04 完了時に §7-ter で記入 — プレースホルダ）

| パラメータ | 採用値 | 根拠（測定/理論） | 状態 |
|---|---|---|---|
| reader（high arm） | （04_R1 で決定: Qwen-7B / 3B / 14B） | — | 未 |
| routing 信号 | （04_R2 で決定: margin / retrieval / answerable / 無し） | — | 未 |
| routing 閾値 τ | （04_R2 で決定） | — | 未 |
| context 深さ（long arm） | （04_R1/R3 で決定: top20@4k / top50@8k） | — | 未 |
| retrieval | TF-IDF→bge-reranker(q=prompt)（Cycle03 継承） | 測定（Cycle03） | 確定（継承） |

## 関連
- [[cycle04_1_selfroute_plan]] — Cycle04 元計画（Self-Route 2 分解・本計画の前段）
- [[../../report/04/04_01_reader]] — 素の reader 差し替えが m2 超え不可（本計画の出発点）
- [[../../report/04/04_00_diagnostic]] — 読解ミス67%/上位漏れ33%・adjudicator=cdeotte in-corpus
- [[../14_llm_model_selection_and_our_reader]] — LLM/reader 選定基準
