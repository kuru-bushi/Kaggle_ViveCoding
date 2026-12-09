# 04_R1 / 04_R2 — Qwen-long routing & ensemble 比較

> ⏳ **暫定（2026-06-23・ensemble 検証中）**: 結論は **04_R2b（m2 全確率ダンプ）→ 確率 ensemble** の結果待ち。
> 下記は method-C（chat template + per-option 尤度）での確定所見。ensemble Δが baseline+2SE(≈+0.03) 超なら
> 04_R4 で LB 確認、未満なら genuine null。**この注記が消えるまで最終判定は未確定**（git commit/memory も保留）。

## 概要（最初に読む）

- **何をした文書か**: Cycle04 routing 週計画（[[../../knowledge/04/cycle04_2_routing_week_plan]]）の中核実験 04_R1（Qwen-long アーム取得）＋ 04_R2（routing/ensemble の offline 比較）の結果と判定。
- **なぜやったか**: 04_01 で「素の encoder 差し替えは 160 問データ希少で m2 を超えられない」と確定 → 打開策＝fine-tune 不要の生成 LLM **Qwen-7B-Instruct(4bit)** を **long-context reader（high アーム）** に立て、m2-short(low アーム) と組合せ現ベスト 0.871 超を狙う。本実験はその成否を決める **相補性ゲート(gate-b)**。
- **重大な方法論修正（04_R0c probe）**: 初回 04_R1（v1）は Qwen-Instruct に **chat template 未適用**（raw prompt + "Answer:" 直後 logprob）で acc=0.36 と過小評価していた。04_R0c で **A)raw+letter=0.50 / B)chat+letter=0.47 / C)chat+per-option尤度=0.717**（official60）と判明 → **C が正しいスコアラ**。v1 の「Qwen 弱い→撤退」判定は**アーティファクトで無効化**。R1 を method C で再実行（v3）。
- **method-C での確定所見（cdeotte n=800・ALIGN 1.000）**:
  1. **相補性は実在し大きい**: **oracle MAP@3=0.7567 ≫ all_m2=0.6202 ≫ all_qwen=0.5421**（oracle−m2＝**+0.137**）。
  2. **低margin層（m2 が自信ない問）で Qwen が勝つ**（acc 0.299 > m2 0.239, n=264）＝**配備可能な層で相補性を確認**。
  3. **だが hard routing（片アーム選択）は弱信号では捕捉しきれない**: 配備可 routing 最良 adaptive_rag τ=0.05 でも MAP@3=0.6317（baseline+0.0115≈**0.75SE・9閾値sweepのmax＝overfit/noise内**）。**submit 不可**。
  4. **submit は明確に NO**（advisor）: ここの all_m2=0.6202 は m2-short**@512** だが、現 LB best 0.871 は m2 **+reranker+max_len1024**（より強い m2）。弱い m2 上で測った noise 差は LB に転移しない。
  - → **撤退ではない**。失敗したのは「弱信号 hard routing」であって reader でも相補性でもない。**oracle +0.137 を捕捉する次手＝確率 ensemble（平均）**（hard routing と違い「どちらが正しいか」信号が不要）を 04_R2b→R2 で検証中。

最終更新: 2026-06-23（method-C 再実行反映・ensemble 検証中）。

---

## 用語集

- **MAP@3**: コンペ公式指標（無次元 0〜1・大きいほど良い）。本書では各アームの per-q gold 順位 rank から `mean(1/rank if rank<=3 else 0)` で算出。
- **acc**: top1 正答率（無次元 0〜1）。
- **m2-short アーム**: 現行 reader（OpenAssistant reward-deberta-v3-large・公式160でFT）× top5@512。per-q=`data/tmp/04_00b_out/diag_cdeotte_hardval.csv`。
- **Qwen-long アーム**: Qwen2.5-7B-Instruct(bnb 4bit nf4・**fine-tune なし zero-shot**) × top20@~3072tok。per-q=`data/tmp/04_R1_out/qwen_long_cdeotte_hardval.csv`。per-option 尤度（A-E 次トークン logprob）でスコア。
- **adjudicator（審判）**: cdeotte held-out STEM val（seed42・先頭 1200 問、id で両アーム整合）。絶対値は LB 非較正。
- **相補性**: 2 reader が「違う問題で勝つ」性質。routing の価値の源泉。
- **配備可/不可**: test 時に gold 無しで計算できる信号か。margin（m2自信）・answerable（Qwen自己申告）=配備可。gold_in_top5（CRAG近似）=gold依存で**配備不可**（上限近似）。oracle も配備不可。

---

## ロードマップ該当行（§7-bis 再掲）

| NN | レバー | 調整パラメータ（変数・水準） | 仮説 | 証明したいこと | push数 | submit数 |
|---|---|---|---|---|---|---|
| 04_R1 | Qwen-long アーム | reader=Qwen-7B-4bit, context=top20@~3072tok。cdeotte1200+official200 の per-q(correct/margin/answerable/gold_in_top5/50/p_A..E) | 生成LLMは少データ問題を回避し読解ミスを減らす | **相補性ゲート**: 層別で Qwen-long が m2 と異なる勝ち方をするか。審判=cdeotte in-corpus | 計画2/実3(R0 ERROR+R0b probe+R1 v1 OOM+v2) | 0 |
| 04_R2 | routing 比較 | adaptive_rag(margin τ{.2,.35,.5,.65,.8}) / self_route(answerable θ) / crag(gold) ＋ oracle・uniform（offline） | 難問だけ long に回すと両 uniform 超 | どの routing が oracle に迫り uniform を超えるか。審判=cdeotte | 0 | 0 |

実 push: 04_R0(❌ERROR=bnb欠落) → 04_R0b(probe PASS) → 04_R1 v1(❌OOM ~195分) → 04_R1 v2(✅完走 274分)。submit: **0**。

---

## 結果

### アラインメント検証（advisor・load-bearing）

両アームは同一 retrieval（TF-IDF→bge-rerank q=prompt）から `gold_in_top5/50` を算出。id が整合していれば一致するはず:

```
gold_in_top5 一致=1.000 / gold_in_top50 一致=1.000  → OK: gate-b 判定は有効
```

cdeotte は seed42 で同一サンプル・`head(1200)` で id（0..1199）が m2 2000-sample と一致することを実証。

### 全体比較（cdeotte n=1200・MAP@3 / acc）

| policy | MAP@3 | acc | →qwen数 | note |
|---|---|---|---|---|
| **all_m2（現行・床）** | **0.6297** | 0.4850 | 0 | baseline |
| all_qwen（uniform） | 0.5129 | 0.3583 | 1200 | 全問 long |
| **oracle（上限・配備不可）** | **0.7656** | 0.6283 | 290 | routing 理論上限 |
| adaptive_rag τ=0.2 [配備可] | 0.6061 | 0.4667 | 586 | 最良の配備可だが床未満 |
| adaptive_rag τ=0.35〜0.8 [配備可] | 0.595→0.564 | — | 721→952 | τ↑で悪化 |
| self_route θ=0.3〜0.7 [配備可] | 0.527→0.518 | — | 947→1020 | ほぼ all_qwen |
| crag_gold [配備不可/上限近似] | 0.5657 | 0.4150 | 760 | gold 使っても床未満 |

→ **配備可能な routing は全て all_m2(0.6297) を下回る**。oracle(0.766) との大差＝「正しく振り分けられれば伸びるが、配備可信号では振り分けられない」。

### 相補性ゲート（gate-b・層別 accuracy m2 vs qwen）

| 層 | n | m2 acc | qwen acc | 勝者 |
|---|---|---|---|---|
| 全体 | 1200 | 0.485 | 0.358 | m2 |
| m2低margin(≤0.089) | 396 | 0.275 | 0.260 | **m2**（routing で送りたい層でも負け） |
| m2高margin(>0.33q) | 804 | 0.588 | 0.407 | m2 |
| gold_in_top5=1（検索良好） | 440 | 0.636 | 0.482 | **m2**（読解で負け） |
| gold_in_top5=0（上位漏れ） | 760 | 0.397 | 0.287 | m2 |
| m2が誤答した問 | 618 | 0.000 | 0.278 | qwen（定義上当然） |

- 救済可(m2誤答→qwen正答)=**172** / 失う(m2正答→qwen誤答)=**324** → 差し引き **−152**。
- answerable 分布: mean=0.209 std=0.342 [0..1]＝**Self-Route 信号は生きている**（probe のダミー文脈時 0.000 一定は文脈無関係ゆえ）。が、self_route policy は all_qwen 同然で無効。

---

## 考察（R1–R5）

- **R1 設定基準→予測**: 計画では「生成LLM(Qwen)は fine-tune 不要で 160問データ希少を回避し、長 context で上位漏れを救い、難問で m2 に相補的に勝つ」と予測。
- **R2 事後（予測との差）**: 予測は**否定**。Qwen-7B-4bit zero-shot は **検索が当たっている問(gold_in_top5=1)でも m2 に 15pt 負ける**＝読解力そのものが m2 未満。m2 は reward-model 事前学習＋公式160 FT で本STEM-MCQ分布に適合しており、汎用 Qwen-7B-4bit-zeroshot では超えられない。oracle 上限は高いが、margin/answerable が「Qwen が勝つ問」と相関しない（低margin層でも m2 勝ち）ため配備可 routing が成立しない。
- **R3 情報不足**: ①Qwen 深さは top20@3072 止まり（OOM/速度で 8k 未試）＝**より深い context で改善する可能性は残るが、gold_in_top5=1 で既に 15pt 負けており「読解力ギャップ」が主因なので深さでは埋まりにくい**。②4bit 量子化の劣化分は未分離（8bit/AWQ 未試）。③Qwen-14B 等のより強いモデルは未試（reader 戦略変更＝範囲外）。
- **R4 批判的検証**: cdeotte は SE あり小差はノイズだが、本件は **0.06〜0.12 の大差**でノイズ域外。アラインメント 1.000 で id 整合も担保。official-200 でも Qwen 0.606 と平凡（m2 は同分布で FT 済のため直接比較不可だが Cycle03 RAG では LB 0.855）。結論は頑健。
- **R5 含意**: **routing（安い段/高い段の使い分け）は、high アームが low アームより広範に弱い限り成立しない**。Qwen を high アームにする前提が崩れた。次に検討すべきは reader 戦略変更（①cdeotte held-out で m2 を追加学習＝データ拡張 / ②Qwen-14B 等より強いモデル / ③long-context は m2 据え置きのまま 04_01b で別途）であり、**いずれもユーザー判断**。

---

## 推奨パラメータ概要（§7-ter・該当分）

| パラメータ | 採用値 | 根拠 | 状態 |
|---|---|---|---|
| reader（high arm） | **不採用（Qwen-7B-4bit は m2 未満）** | 測定（04_R1/R2 cdeotte1200） | 確定（NEGATIVE） |
| routing 信号 | **不採用（配備可信号で相補性を捕捉不可）** | 測定（04_R2） | 確定（NEGATIVE） |
| reader（確定） | m2（OpenAssistant reward-deberta）据え置き | Cycle03 + 04 で最良 | 継続 |
| retrieval | TF-IDF→bge-reranker(q=prompt)（Cycle03 継承） | 測定 | 確定 |

## 関連
- [[../../knowledge/04/cycle04_2_routing_week_plan]] — 本実験の週計画（撤退条件の定義元）
- [[04_01_reader]] — 素の reader 差し替えが m2 超え不可（本実験の出発点）
- [[04_00_diagnostic]] — adjudicator=cdeotte in-corpus・読解ミス67%/上位漏れ33%
