# Task Board — Kaggle LLM Science Exam

> **このファイルは Claude が中断後に作業を再開するための単一の真実の源 (single source of truth)**。
> プロジェクト全体のロードマップ + 現サイクルの詳細計画 + 進捗 + 再開手順を集約する。
> 作業を進めるたびに必ず更新すること（Done に移す、In Progress を更新する）。
> 関連: 詳細規約は `CLAUDE.md`、Cycle 01 採用案は `knowledge/01/baseline_proposal.md`。

---

## 🎯 現在のフォーカス

**Cycle 04 — 有名 routing 比較の1週間計画 確定(2026-06-20)。reader=③Qwen(生成LLM)路線。診断ファースト・push 直前にユーザー承認。**

> **NEW 計画書 `knowledge/04/cycle04_2_routing_week_plan.md`**（advisor レビュー済）。04_01 で「素の encoder 差し替えは m2 超え不可」確定 → 打開策=fine-tune 不要の Qwen を long-context reader に立て、m2-short と Qwen-long を有名 routing 手法(Adaptive-RAG=margin / CRAG=retrieval品質 / Self-Route=answerable)で使い分け 0.871 超を狙う。
> - **ゲートは相補性**（advisor）: Qwen が難問サブセットで m2 に勝てば routing 価値あり（全体超え不要）。最初の push は安価な Qwen 疎通(04_R0)で配線リスクを潰す。routing 3手法はほぼ offline（既存 per-q CSV で振れる）→ GPU は Qwen run に寄せる。
> - **週予算**: push 9 / submit 2（最終 04_R4 のみ）/ GPU 見積 ~22h（30h 枠に ~8h 余裕→Day5 04_R3 を弾性日に充て節約しすぎない）。日次=Day1 疎通→Day2-3 Qwen-long→Day4 routing 比較(offline)→Day5 深さ/量子化→Day6 submit→Day7 まとめ。
> - **進行**: ✅Day1 成果物(CLAUDE.md §7-quater 追記・計画書) → 🟡 次=Qwen weights/retrieval pool の dataset 化 + 04_R0 Qwen 疎通 push（**ユーザー承認待ち**）。
> - **既存資産**: m2-short per-q = `data/tmp/04_00b_out/diag_cdeotte_hardval.csv`（cdeotte2000・margin/gold_in_top5/50 あり）。long アーム(Qwen)が未取得＝04_R1 の役割。adjudicator=cdeotte in-corpus 1341問。

### 🤖 自律 /loop モード（2026-06-22 ユーザー認可・セッション生存中のみ）

> ユーザーは「セッションを生かしたまま /loop で自動進行」を選択。ターミナルを閉じると停止。**push/submit を自律実行してよい**（下記ガードレール厳守）。
> - **push**: GPU 週30h 枠内なら**確認なしで自由に push**（無制限資源）。同時 GPU セッション上限=2本。配線確認は push で何度でも。
> - **submit（希少 5/日）**: **plan 通り 04_R4 の最良1本のみ自律 submit 可**（現ベスト 0.871 と比較）。それ以外の段階では submit しない。判断が曖昧（ゲート結果が境界・複数候補が拮抗）なら submit せず**ユーザー帰還待ち**にする。
> - **ゲート撤退**: 04_R0 NG→AWQ/3B 縮小して再 push。04_R1 で相補性ゼロ（全層 m2 勝ち）→ routing 撤退・ユーザー帰還待ち（reader 戦略変更は本人判断）。
> - **各 push/submit・ゲート判定ごとに task_board と report/04 を更新**（中断復元用）。loop 1周＝「kernel status 確認→完了なら結果評価し次アクション(push/offline分析/submit)→次 wakeup 予約」。pipeline 完了 or 撤退/曖昧で wakeup 予約を止める。
> - **進行ログ**: 04_R0(❌**ERROR**=gate-a NG) → 04_R0b(probe・**push済 RUNNING**) → R1(準備完了・probe PASS 後 push) → R2(offline) → R3 → R4(submit)。
> - **2026-06-22 自律進行 / gate-a NG 対処**: 04_R0 が `ImportError: bitsandbytes>=0.46.1 required` で失敗（Kaggle torch環境に bnb 無し・internet OFF で pip 不可）。**advisor 指針**: 量子化方式の切替(AWQ/GPTQ)も依存問題を回避しない／本命=**bnb wheel を dataset 経由 offline install**（R0/R1 コード変更ゼロ）。→ **04_R0b probe** を push（1回で切り分け: env表示→wheel install→import→7B-4bit 3問ロード、fallback ladder 内蔵）。wheel=`mohamedsadokaissaoui/bitsandbytes-0-49-2`(0.49.2) / `henryjavier/bitsandbytes-0-46-1`(0.46.1)、共に py3-none-manylinux_2_24。
> - **R1 反映済**: `install_bnb_offline()`（wheel を --no-index install）追加・`logits_to_keep=1`（全系列logits materialize 回避, advisor）・metadata に bnb wheel 2種追加。R1 = 04_00b の val/retrieval/diagnose ＋ R0 の Qwen スコアリング合成（m2 読まず 04_00b per-q を id join／cdeotte seed=42 同一サンプル／retrieval=03_04b 固定 top50→rerank・context のみ top20@~4k）。出力 `qwen_long_{cdeotte_hardval,official}.csv`。g-ronimo は分布外＋GPU 節約で除外。
> - **probe verdict 後の分岐**: bnb-4bit load OK → R1 を bnb のまま push ／ NG → 7B-AWQ(autoawq) を別 probe ／ 全滅 → 3B-fp16 last resort or Qwen 断念(=①データ拡張)を要判断。
> - **✅ 04_R0b PROBE PASS（2026-06-22）**: torch2.10.0+cu128/CUDA12.8/T4 15.6GB/transformers5.0.0。**bnb 0.49.2 wheel install+import OK → Qwen 7B-4bit ロード成功(33s, mem=5.6GB＝余裕大)・per-option 尤度が明瞭判別**。注意=probe の answerable=0.000 はダミー文脈ゆえ（R1 では実 retrieval で変動見込み、死んでも margin/CRAG routing は独立)。
> - **04_R1 v1 ❌ OOM（~195分・q800-1000付近で CUDA OOM 4.15GiB／断片化）**。ただし per-option 尤度=良好(rank=1正答)・**answerable は実文脈で変動(0.000/0.535)=Self-Route 信号生存**を確認。遅さも判明(~10s/問→2200問で~6h=12h washoutリスク)。
> - **🟢 04_R1 v2 push済・RUNNING（~3-4h）**: OOM/速度を両対処して再投入。修正=①`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`(断片化の直接策・advisor)②トークン長 `TOK_CAP=3072`(O(seq²)注意を~44%減・m2の512比6x=long維持)③50問ごと empty_cache ④**SCORE_N=1200**(先頭1200問のみ採点・id は m2 2000-sample と整合維持・~4hで12h上限に安全)⑤**200問ごと partial CSV 保存**(再クラッシュ耐性)。official-200 は standalone sanity(m2 split と非整合)。次の R3 で `attn_implementation="sdpa"` で深さ回復可(advisor)。
> - **✅ R2 にアラインメント検証追加(advisor・load-bearing)**: 両アームの gold_in_top5/50 一致率を strata 前に確認。<0.97 なら id ズレ/retrieval 非再現＝gate-b 判定**無効**。
> - **✅ 04_R1 v2 完走(274分)**: Qwen-long cdeotte1200 MAP@3=**0.5129**/acc0.358・official200 MAP@3=0.6058。**全 CSV 取得**。
> - **✅ 04_R2 実行(offline)**: ALIGN 1.000/1.000(判定有効)。oracle=0.766≫all_m2=0.630≫all_qwen=0.513。**配備可 routing 全て床(all_m2)未満**(最良 adaptive_rag τ=0.2=0.606)・全層 m2 勝ち・rescuable172<lost324。→ 一見 **routing 撤退**。`report/04/04_R1_routing.md`。
> - **🚨 撤退は保留＝chat template バグ疑い(advisor)**: Qwen2.5-**Instruct** に `apply_chat_template` 未適用で acc=0.36 は不自然(7B instruct MMLU~74%)。id0=distractorにp0.70・gold rank5末尾＝スコアリング非発火兆候。アラインメント1.000は id/retrieval しか保証せず Qwen アーム自体の妥当性は別。→ **04_R0c probe push済・RUNNING**(official60・context付・A:raw+letter[現行] vs B:chat+letter vs C:chat+optlik[intended] の acc 比較)。**跳ね(max(B,C)-A)≥0.10 ならバグ確定→R1 を修正再実行(R2無効)／<0.10 なら撤退確定**。
> - **🚨🚨 04_R0c VERDICT=chat template バグ確定（2026-06-23）**: official60 で **A)raw+letter(現行R1)=0.500 / B)chat+letter=0.467 / C)chat+per-option尤度(intended)=0.717**。跳ね +0.217≥0.10 → **R2 の「Qwen弱い→撤退」判定は無効**。Qwen は正しくスコアすれば強い reader。修正は chat template **かつ** per-option 全文尤度（B の letter だけでは不足）。
> - **🟢 04_R1 v3 push済・RUNNING（~4h, method C 再実行）**: advisor 指針=probe の `option_likelihood` を verbatim 移植(0.717固定・無改変)＋`attn_implementation=sdpa`(全forward高速化)＋answerable削除(同バグで無効・self_route最弱)＋`DO_OFFICIAL=0`＋`SCORE_N=800`(~370 in-corpus, method C は5forward/問で重い)。出力 `qwen_long_cdeotte_hardval.csv`(answerable列なし)。
> - **期待値較正(advisor)**: cdeotte は official より ~0.14 難 → method-C cdeotte は **~0.55-0.62 見込み=m2 0.63 の近く**。「公正な測定」であり勝ち保証ではない。**信頼できる null も正当な結果**。R2 は全 strata を**新規に**読み直す(「m2 全勝」形状を前提にしない)・ALIGN ~1.000 を再確認。
> - **❗確定まで git commit / memory 書込みしない（advisor）**。`report/04/04_R1_routing.md` は暫定注記付きで保持。
> - **✅ 04_R1 v3 完走(381分)＋R2 再判定(method C・ALIGN1.000)**: Qwen-long cdeotte800 MAP@3=0.5421/acc0.399（v1バグ版0.513から改善）。all_m2=0.6202/all_qwen=0.5421/**oracle=0.7567(+0.137 検証済み相補性)**。**低margin層(≤0.089)で qwen 勝ち(acc0.299>0.239)=配備可層で初の相補性**。配備可 routing 最良 adaptive_rag τ=0.05=0.6317 だが **+0.0115≈0.75SE・9閾値sweepのmax＝overfit/noise内→submit不可**。`report/04/04_R1_routing.md`。
> - **🔑 advisor 再方向づけ(2026-06-23)**: ①**submit 明確NO**（ここの all_m2 は m2-short@512 だが LB best 0.871 は m2+reranker+len1024＝より強い m2 上で測った noise 差は転移しない）②「routing null→撤退」と書くな（真の見出し=oracle +0.137 の相補性は実在・失敗は弱信号 hard routing）③**未検証の捕捉手段=ensemble(確率平均)**。hard routing は片アーム選択で情報を捨てる／平均は「どちらが正しいか」信号不要で相補性を捕捉（Cycle01/02 実績）。bar=baseline+2SE(≈+0.03)。
> - **🟢 04_R2b push済・RUNNING(~66min)**: 04_00b に p_A..p_E 保存追加＝m2 全5確率を同800idで取得。完了後 R2 の ensemble セクション(等重み mean 主・0.6/0.4補助・sweep max報告は禁止)で確率平均をテスト。
> - **submit: 0本**（保留中。現ベスト 03_04b 0.855/0.871。ensemble が +2SE 超なら 04_R4 で LB 確認、未満なら genuine null としてユーザー帰還待ち）。
> - **❗確定まで git commit / memory 書込みしない（advisor）**。
> - **✅ 04_R2 offline 分析 準備完了** `kaggle/04_R2_routing_offline/`（**push 不要・ローカル実行**）: m2 per-q(04_00b)と Qwen per-q を id join し oracle/uniform/adaptive_rag(τ掃引)/self_route(θ)/crag を MAP@3 比較＋相補性ゲート層別。**配備可否を明示**（margin/answerable=配備可、gold_in_top5=gold依存で配備不可=CRAG上限近似）。R1 完了後に実行。

---

**（旧）Cycle 04 — Self-Route 計画確定(2026-06-16)。診断ファースト。04_00 はユーザー理解後に実行（勝手に push しない）。**

> 計画書 `knowledge/04/cycle04_1_selfroute_plan.md`。Self-Route を (A)long-context reader〔本命〕+ (B)routing〔条件付き〕に分解。retrieval は Cycle03 確定の TF-IDF→bge-reranker(q=prompt) 据え置き。reader 本命=ModernBERT-large（要 MCQ head fine-tune・要出典確認）/ literal Self-Route 用に Qwen は条件付き。
> - **進め方**: 04_00 診断(失敗モード×確信度, push1) → 04_01a reader世代差(push2/sub1)・04_01b context深さ4水準(push4/sub2)・04_01c fine-tune grid(push2/sub1) → 04_02 希釈チェック(push0) →〔希釈ありなら〕04_03 routing(τ offline掃引, push1/sub2) → 最終確認(sub1)。**合計: 基本 push9/submit5、routingまで push10/submit7**。
> - **「調整は十分に」×「GPU週30h」両立**: retrieval pool を dataset 化し再利用／routing τ は offline 掃引(追加pushゼロ)／04_00 が示す律速レバーに集中(全grid機械回しせず枝刈り)／反復は浅く・最良のみ 8k 確定 → 実GPU ~15-20h/週目標。
> - **04_00 診断 完了(2026-06-17, wall140分)＝結果は「LB律速を断定不能」**（`report/04/04_00_diagnostic.md`）。official-40 飽和(誤答1問=上位漏れ・診断不能)／g-ronimo 検索漏れ75%だが分布外で非転移。唯一の示唆: STEM proxy 上で **reader-miss=0・retrieval-miss=0**＝強reader/corpus は proxy 伸びしろ0、動くのは上位漏れ=long-context のみ。**val↔LBギャップ(0.99 vs 0.871)を飽和val が捉えられず**。
> - **含意**: ①reader世代差(04_01a)は proxy 支持なし ②long-context 試行には ModernBERT が必須(m2は~1024上限)で 04_01a は 04_01b の前提＝結合 ③ModernBERT の価値は「賢さ」でなく「長context の乗り物」。
> - **measurement-first 成功(2026-06-17, 04_00b wall66分)**: cdeotte held-out 2000問で **非飽和な STEM val を獲得**（MAP@3=0.6216・誤答1047件）。`report/04/04_00_diagnostic.md`。
>   - **本命レバー確定=強い reader**: coverage 統制した in-corpus(1341問)で **読解ミス67%が最大**・上位漏れ33%。official-40 飽和で見えなかった信号を非飽和データで初支持。
>   - **adjudicator=cdeotte in-corpus サブセット**（相対ランキング用・勝者は LB 確認）。絶対値は LB 非較正(71% ＜ LB87%)。
>   - **corpus 据え置き**: 全体の検索漏れ63%は coverage-gap アーティファクト(g-ronimo同型)で host LB に非転移。
> - **04_01 wiring-check 完了(PASS)**: Kaggle env=transformers 5.0.0/torch2.10、**ModernBertForMultipleChoice 在・AutoModelForMultipleChoice drop-in 可**確認。
> - **04_01a reader swap 🟢 push済・実行中(GPU~2.5h)**: reader=ModernBERT-large(cdeotte/modernbert-large-cv938, model_type modernbert/8k 確認・別タスクFT済backbone=交絡注記) を context統制 top5@512 で cdeotte adjudicator にかけ m2 baseline(full 0.6216/in-corpus 0.698)を超えるか測る。submit無。
> - **m2 baseline(04_00b測定・同一retrieval)**: cdeotte full MAP@3=0.6216 / in-corpus(gold_in_top50,n=925)=0.6980。これが 04_01a の超えるべき値。
> - **04_01a 完了=ModernBERT-large(cv938) が m2 を大きく下回る**（cdeotte full 0.452 vs m2 0.622）。`report/04/04_01_reader.md`。だが **confound 下**（最有力=過小学習: 160問/eff16=30step・MCQ head ゼロ初期化／cv938 別タスクFT交絡／データ希少）で「reader 強化無効」とは言えない。official-val が epoch1→3 で 0.77→0.83→0.82 と頭打ち前。
> - **04_01c train-harder 完了=過小学習説 否定**: 10ep でも cdeotte full 0.483（m2 0.622）止まり・val 頭打ち・過学習。**根本原因=160問データ希少×reader事前学習差**（m2=reward-model事前学習で少データ高精度／ModernBERT generic は不足）。**素の reader 差し替えで m2 超えは不可**。`report/04/04_01_reader.md`。
> - **戦略的分岐（ユーザー判断待ち）**: ①学習データ拡張(cdeotte held-out で train) ②pristine base 確認 ③生成LLM Qwen(fine-tune不要で少データ回避) ④m2据え置き→long-context(04_01b)。
> - GPU: push受理=30h枠内。submit Cycle04 まだ0本。現ベスト=03_04b 0.855/0.871。

> 更新 2026-06-15: 計画書 `knowledge/03/cycle03_7_hybrid_corpus_plan.md` に沿い 03_05/03_07 を実行中。**push/submit 方針**: 全候補 push で val/recall を取り、submit は間引き点のみ。**考察の型**（設定基準→予測→事後→情報不足→批判的検証）を全 report に適用（memory `feedback-param-basis-and-consideration`）。
> - **03_05 hybrid (TF-IDF+gte RRF) = WASHOUT 確定・submit 0本**（`report/03/03_05_hybrid.md`）。ゲートA(recall only)は w=0.5 で第1段 r@5 +0.05 と PASS したが、**ゲートB で reranker を通すと改善消失・微減**（post-rerank r@5 公式−0.005/g-ronimo−0.0096、reader MAP@3 も微減）。機序＝reranker が順序を握り recall@50 も天井(0.94)なので第1段 dense 融合は冗長。gte 埋め込みは kernel output `gte_corpus_emb.npy`(1.8GB) に保存済。
> - **03_07 corpus (F1)**: ゲート=official recall@50 一本。STEM baseline 確定（公式 r@50=**0.945**, g-ronimo 0.283 / gate-A と整合）。**full-wiki(bwandowando 20230801, 17.87M chunk) は 3度 push して全て OOM**（v1 glob bug→v2 全texts保持 Killed→v3 streaming build でも 800万chunk で Killed。ngram(1,2) nnz≈400 で TF-IDF 行列 ~80GB > 30GB RAM＝materialize 方式は原理的に不可）。実測には streaming-retrieval 書き直しが必要。詳細 `report/03/03_07_corpus.md`。**期待値低**（STEM 0.945 で伸びしろ最大5.5%・希釈リスク・第1段は非律速[03_05]）。→ **ユーザー判断待ち（streaming 書き直して実測 vs Cycle03 締め）**。
> - **submit 集計**: 03_05=**0本**（washout）/ 03_07=**0本**（OOM 測定不能）。残り最終(1本)のみ。本日(06-15)submit枠=5/5 空き。**現ベスト確定=03_04b Public 0.855 / Private 0.871**。

### ⏭️ 再開したらまずこれ（WSL 再起動後の現状と確認事項）

> ⚠️ **WSL 再起動で全バックグラウンド監視/ジョブは消えている**（再開時に稼働中の Monitor は無い前提）。Kaggle 上の kernel 実行・submission は WSL と独立に進む。

**A. 再開時にまず実機照会するコマンド**
1. `~/.local/bin/uv run kaggle competitions submissions kaggle-llm-science-exam | head -8` で LB を確認:
   - **gte-small 診断再submit `53480183`（2026-06-08）の score**（PENDING だった）。
   - e5/bge が **載っていないこと**を確認（下記 B のとおり提出不可）。
2. `~/.local/bin/uv run kaggle kernels status <k>` は **status API が 500 障害中**なら使えない。完了確認は `kaggle kernels output <k> -p <dir>` で submission.csv が取れるか、で代用。

**B. 03_03 embedder の現状（report: `report/03/03_03_embedder.md` に詳細）**

| embedder | official MAP@3 | recall@5 | g-ronimo | wall | LB |
|---|---|---|---|---|---|
| TF-IDF(基準, 03_02流用) | 0.9625 | 0.825 | 0.5583 | 55分 | **Pub 0.829 / Pri 0.851** |
| gte-small | 0.9625 | 0.850 | **0.5628** | 104分 | **Pub 0.835 / Pri 0.847** |
| e5-base | **0.9750** | 0.825 | 0.5570 | 623分 | ❌**提出不可** |
| bge-base | 0.9625 | **0.875** | 0.5559 | 707分 | ❌**提出不可** |

- **🚨 e5/bge は LB 取得不可（確定）**: 2026-06-08 切り分けで gte 再submit成功・e5/bge submit=400。原因＝**実行が長すぎ(e5 623分/bge 707分≒12h上限)て Kaggle がセッションを正常完了と記録せず**。日次上限でも API障害でもない＝**リトライ/翌日でも通らない**。出力(submission.csv)は取得済だが提出できない。
- **dense in-kernel 埋め込み(2.35M)は 10〜12h で破綻**。dense をやるなら **埋め込み事前計算→Kaggle dataset化→提出kernelは index ロードのみで高速完了**の再設計が必須（今後の鉄則）。
- **embedder の暫定結論**: dense に一貫した勝者なし（g-ronimo=gte / official-MAP@3=e5 / recall=bge とバラバラ＝ノイズ内）。**gte(安価dense) は LB で TF-IDF と同等(0.835 vs 0.829)**。e5 の official 0.975 は +0.0125(~0.7SE)で**ノイズ内かつ LB 未確認**。

**C. 次に決めること（再開時の判断ポイント）**
- **embedder を確定する**: 推奨＝**TF-IDF 据え置き**（dense は LB 上積みが無く 768次元は実行不能級に重い／gte も TF-IDF 同等）。→ そのまま **03_04 reranker** へ。
  - 代替: e5 の official 0.975 を LB で確かめたいなら、**e5 を埋め込み事前計算方式で再実装して1本だけ高速 run→submit**。ただし期待は薄い(ノイズ/ g-ronimo は e5 を低評価)ので非推奨。
- **embedder 確定後、03_04 reranker から再開**（計画書 `knowledge/03/cycle03_6_rag_param_optimization.md` の順）:
  - 03_04 reranker(D1) → 03_05 hybrid(C3) → 03_06 top-k(E1, val解像不可→submit多め) → 03_07 corpus(F1) → 最終1024で1本LB。
  - reranker は **TF-IDF top-50 プールを bge-reranker-v2-m3 で再ランク→上位を reader へ**。base retrieval は TF-IDF（dense が勝たないので）。reranker 重みは公開 Kaggle dataset を探して使う。
  - 固定: reader=m2・学習は公式160のみ・chunk=token256・反復 max_len 512/最終 1024。

**D. 進め方・特例（memory にも記録済）**
- **LBアンカー方式 + 毎回 submit**（確認なし・特例認可）。**submit は日5本まで・上限なら翌日へ**（ユーザー 2026-06-08）。検討要な段階(top-k等)は submit 多め。
- **submit 完了ごとに report 作成**（`report/03/03_NN_*.md`、§7-bis の5列表を再掲）。
- Cycle03 は **LLM(reader=m2)固定・RAG のみ**。embedder 変更は RAG パラメータで LLM 変更ではない。

### これまでの確定結果（Cycle 01/02/03 サマリ）
- **🏆 現在の単一最高 = 03_04b reranker(q=prompt)+max_len1024 = Public 0.855 / Private 0.871**（ref 53593464, 2026-06-12）。旧最高 03_02 token256/len1024(no-reranker, 0.847/0.863)を両 LB で +0.008 更新。
  - **機序**: reranker は max_len512 では効かない(0.840<0.847)が、**max_len1024 とセットで初めて最高**。reranker が運ぶ有用 passage を reader が 1024 token で読み切れて効く。rerank クエリは query=prompt(質問のみ)が必須(query=full は逆効果 0.791)。
- 旧最高: 03_02 token256/max_len1024 = Public 0.847 / Private 0.863（closed-book 0.682/0.714 比 +0.165/+0.149）。
- 03_01 chunk: token256 採用（sentence は retrieval 破壊）。03_01 の LB は採点されず取得不可。
- 03_02: max_len 1024>512(LB+0.018), chunk token256>paragraph(LB+0.009)。**val(公式40・g-ronimo)は小効果を見落とす→LB が最終審**。
- **済**: Step 0 純 RAG 効果 +0.1167（max_len 統制）。

### これまでの確定結果

**Cycle 01（closed-book, LB 取得済）**

| 構成 | Public | Private | ref |
|---|---|---|---|
| m2 単独（最強 single） | 0.682 | 0.714 | 53113415 |
| ens m1+m2+m3 mean+max | **0.684** | **0.715** | 53157358 |

**Cycle 02（RAG 投入, val のみ・LB 未取得）**

| 構成 | val MAP@3 | 備考 |
|---|---|---|
| f1 ens（m1/m2/m3 × TF-IDF, mean+max） | **0.9333** | closed-book 0.7958 比 +0.1375 |
| g1 m2 単独 × TF-IDF | 0.9042 | = Step 0 の s0-on |
| 案① cascade（11 slot） | 0.8750 | 最複雑が最下位 |

- **学び**: RAG が精度向上の主因（plain m1 が 0.40→0.85）。複雑さ≠精度（cascade 最下位）。記事 weight 忠実コピーは弱モデル過大評価で逆効果。
- 詳細: `report/02_cycle02_implementation_review.md`（図中心）/ `knowledge/02/cycle02_9`（RAG 評価）/ `cycle02_10`（決定ログ・落とし穴）

最終更新: 2026-06-01（**Cycle 03 実験別レポートを `report/03/03_NN` 構成に**。03_01=chunk size を作成し、最適 chunk は**未確定**である旨と確定実験計画(5-fold/予算交絡除去/真recall/LB)を明記。3本submit済(LB待ち)。次の 03_02=context長で予算交絡も外す）

---

## 🗺️ 全体ロードマップ (Cycle 単位)

| Cycle | スコープ | 採用手法 (要点) | 期待 CV |
|---|---|---|---|
| **01** | **Retrieval + Models + Ensemble** (dataset は元 wiki dump 利用) | days 7th place 派生：90-word chunk + FAISS + e5-base/gte-base + DeBERTa v3 large + TTA + mean+max | 0.80-0.85 (フル) / 0.70+ (簡略) |
| **02** | **RAG 投入 + 記事構成 ensemble** | TF-IDF retrieval を 3 DeBERTa(m1/m2/m3) に注入。**val 0.7958→0.9333 (+0.137) を確認（LB は未取得）**。詳細 `report/02_score_report.md` | 達成（val） |
| **03 🟢進行中** | **reader 単純化 + RAG 徹底評価** | reader を **m2 単独に固定**。RAG を系統 ablation で最良 retrieval 確定 + 初の LB 取得。**Step 0（純RAG効果）の s0-off 実行中で中断**。詳細 `knowledge/03/cycle03_1_plan.md` | RAG 純効果の定量化 |
| **04** | **データ拡張 + GraphRAG 検討** | @radek1 6.5k / cdeotte MMLU / synthetic by Claude Opus 4.7 等で train データ増強。**GraphRAG 導入検討（Cycle03 から繰越・ユーザー指示 2026-06-06）** | +0.02-0.04 |
| **05** | **2026 視点での近代化** | ModernBERT 8K 長 context、bge-reranker-v2-m3、Qwen 3 8B (unsloth LoRA) を比較 | 検討 |

> 各 Cycle 完了時に `report/NN_score_report.md` を更新し、本ボードの「Done」へ移動。
> 計画は柔軟に変更可能（Cycle 01 結果次第で Cycle 02 以降を見直す）。

---

## 📊 進捗

### ✅ Done

- [x] **Block A**: プロジェクト基盤 (uv env, CLAUDE.md, hook, 認証スクリプト, folder skeleton) — commit `724ac6b` (2026-05-26)
- [x] **Block B**: 調査と知識整理 (overview/4 + knowledge/直下 11 + knowledge/01/3 + knowledge/02/1 + task_board + CLAUDE.md 更新) — commit `bae654f` (2026-05-27)
- [x] **Block B 追補**: `knowledge/search/00_ensemble_pipeline_origin_validity.md` 追加（ensemble の起源・学術妥当性・上位 5 解法のパイプライン比較）。併せて `knowledge/search/` フォルダ規約を CLAUDE.md に明文化 — 2026-05-28
- [x] **Block B 追補2**: RAG×LLM 学習教材を `knowledge/search/` に追加 — `07_rag_llm_relationship_for_beginners.md`（RAG と LLM の関係を図中心・初心者向けに解説、読む順番ガイド付き）+ `08_rag_ensemble_design_and_selection.md`（RAG 付き複数 LLM のアンサンブル設計・モデル選定基準、LLM Ensemble survey arXiv 2502.18036 の before/during/after 分類・RAG-Fusion・MoA・LTRR で補強）。既存 05/06/00 を土台に再構成 — 2026-05-30
- [x] Kaggle CLI 認証 (kaggle.json 配置 + .env 作成、`kaggle competitions list` 動作確認)
- [x] ML 依存追加 (torch 2.12 +cu130 / transformers 5.9 / accelerate 1.13 / sentencepiece、CUDA OK)
- [x] HF g-ronimo mirror から train/test parquet → CSV 変換 (train 5400 / test 600 行)
- [x] `report/01_eda.md` 作成 (データ概観、ラベル分布、テキスト長、サンプル、課題)
- [x] `report/01_score_report.md` 雛形 (実行後にスコア追記)
- [x] `01_train_pred.py` 実装 (DeBERTa v3 large MCQ、 KFold CV、--single-fold 対応、score report 自動更新)
- [x] `scripts/submit.py` 実装 (1日1回ガード、dry-run、--force、timestamp 記録)
- [x] `scripts/download_data.sh` 実装

### ✅ Done (Block C 追加)

- [x] Kaggle 公式データ取得 (新アカウント `kunihiro1997`、train 200 / test 200)
- [x] 学習スクリプトに loss 可視化 / checkpoint / resume / epoch ログを実装 (ローカル用)
- [x] CLAUDE.md に「学習時の loss 可視化」「チェックポイント・再開」「Submit code 規約」「学習前確認」規約を明記
- [x] `kaggle/01_v1_baseline.py` + `kernel-metadata.json` 作成 (no-checkpoint, fp16, T4 想定)
- [x] m1 (`microsoft/deberta-v3-large`) push & submit (2026-05-27、Public 0.388 / Private 0.378)
- [x] m2 (`OpenAssistant/reward-model-deberta-v3-large-v2`) Notebook 作成・push・submit (2026-05-28、Public 0.682 / Private 0.714)
- [x] m3 (`deepset/deberta-v3-large-squad2`) Notebook 作成・push・submit (2026-05-28、Public 0.592 / Private 0.605)
- [x] `report/01_score_report.md` を 3 モデル比較スコア表で更新
- [x] **学び**: Code Competition では `kaggle competitions submit -k <kernel> -v <ver> -f submission.csv` 形式が必須（CSV 直接 upload は 400 Bad Request）
- [x] `submit/` ディレクトリ規約整備 (CLAUDE.md にも追記)、提出 3 ファイルを `submit/01_m{1,2,3}_*/` に保存
- [x] `report/01_submissions_summary.md` 作成（提出ファイル別の結果まとめ）
- [x] **3 モデル ensemble (mean+max blending)** Notebook 作成・push・submit (2026-05-29、Public 0.684144 / Private 0.714858、ref 53157358)。`submit/01_ensemble_m1m2m3/` にスナップショット保存、`report/01_score_report.md` に R1-R5 考察追記
- [x] HF DL 高速化: `hf_transfer` 追加 + `scripts/prefetch_hf_model.py` 新設 + `01_train_pred.py` で env 設定
  - 計測: WSL2 → HF CDN の素の curl 速度 2.6 MB/s、hf_transfer 経由でも 3.5 MB/s 程度。**根本原因は WSL2 NAT 経路の帯域**で、ライブラリ層では大きく変えられないことが判明（次の打ち手は Windows 側 DL or aria2c 等）

### 🟡 TODO

- [x] commit (`01 …` 形式) — Block C 一括

### 🔵 TODO (Cycle 01 v2)

- [ ] Wikipedia subset (HF `graelo/wikipedia/20230601.en` または STEM filter) 取得
- [ ] 90-word chunk 分割 → e5-base 埋め込み → FAISS index 構築
- [ ] context 付き MCQ 学習 + 推論
- [ ] CV / LB を Cycle 01 v1 と比較

### ✅ Done (Cycle 02 — RAG 投入 + 記事構成 ensemble)

3 案を実装し Kaggle T4 で実行（val 取得済・**LB は未 submit**）。詳細は `report/02_*`、`knowledge/02/cycle02_{5..10}`。

- [x] 記事 (days 7th) を `r.jina.ai` で全文再取得 → 手元前提の誤り訂正（コーパスは cirrussearch でなく Wikipedia-20230801 系。旧計画は `knowledge/02/old/` へ隔離）
- [x] f1 ens（m1/m2/m3 × TF-IDF, mean+max）push・実行 → val 0.9333
- [x] g1 m2 単独 × TF-IDF push・実行 → val 0.9042
- [x] 案① cascade（11 slot 4-stage, LLM→m1/m2/m3 置換）push・実行 → val 0.8750（OOM→ゲートbug を 3 回 push で修正）
- [x] 評価ドキュメント: `report/02_score_report.md`（スコア+R1-R5）/ `report/02_cycle02_implementation_review.md`（図中心）/ `knowledge/02/cycle02_9`（RAG なぜ効くか）/ `cycle02_10`（決定ログ・落とし穴）
- 残: 最良 f1 の LB 取得（Cycle 03 で実施予定）

### ✅ 完了 (Cycle 03 — reader 単純化 + RAG 徹底評価)

**方針**: Cycle 02 で「複雑さ≠精度」判明。reader を **m2 単独に固定**し RAG を系統 ablation。計画 `knowledge/03/cycle03_1_plan.md` / ablation 表 `cycle03_2` / 後半計画 `cycle03_6`(§7-ter 推奨パラメータ概要) / hybrid+corpus `cycle03_7`。

- [x] Step 0: 純 RAG 効果 +0.1167（RAG が主因と確定）
- [x] 03_01/02 chunk=token256・max_len=最終1024 確定（LB 測定）
- [x] 03_03 embedder=TF-IDF 据え置き（dense 非改善・768次元は提出不能）
- [x] 03_04 reranker=bge-reranker-v2-m3(q=prompt) 採用＝**本Cycle最大の上積み**（→03_04b Public0.855/Private0.871）
- [x] 03_06 top-k=3〜5（大差なし）
- [x] 03_05 hybrid=不採用（washout・reranker 後に改善消失）`report/03/03_05_hybrid.md`
- [x] 03_07 corpus=据え置き（full-wiki は in-kernel OOM 実測不能・期待値低）`report/03/03_07_corpus.md`
- [x] 誤答3分類で切り分け（reranker＝rank-miss直撃。retrieval-miss/reader-miss は Cycle04/05 へ）→ `cycle03_6` §7-ter
- [x] **最良 03_04b 確定（既提出 0.855/0.871）・03_05/03_07 は recall ゲートで submit 0本**
- [ ] commit（Cycle 03 完了）

### 🔵 TODO (後で: Cycle 04+)

- [ ] Cycle 04: Cycle 03 の最良 RAG × ensemble に戻して最高スコアを取りに行く + 公開 augmentation データ統合
- [ ] Cycle 05: ModernBERT / Qwen 3 比較

## 週次計画 2026-07-06

**対象期間**: 07-07〜07-12。前週(06-30〜07-05)は push/submit ゼロ(claw-empire ハーネス構築のみ)。

**状況**: Cycle 04 routing 実験は 06-23 で一段落。hard routing は不成立(best +0.012≈0.75SE)だが oracle +0.137 の相補性は実在。04_R2b(m2 全確率ダンプ)は COMPLETE(出力未取得)。確率 ensemble が未検証の捕捉手段として残る。現ベスト=03_04b Public 0.855 / Private 0.871(06-12 以降更新なし)。

| 優先 | kernel dir | 仮説 | 期待効果 | 実施状況 |
|---|---|---|---|---|
| 1 | `04_R2_routing_offline` | 確率平均(m2+Qwen)は信号不要で相補性を捕捉する | cdeotte MAP@3 baseline+2SE(≈0.650)超なら次段階へ。m2-short@512 上の測定なので LB 転移には強 m2 再構築が必要 | 未実施(offline・GPU不要) |
| 2 | `04_DA1_data_augment` | cdeotte held-out で m2 を追加学習しデータ希少を打破 | reader 精度向上の可能性。04_01c で 160問 FT 頭打ちの前例あり、探索的 | 未実施(kernel スカフォールド済@1e3be5f3) |
| 3 | `04_ENS_ensemble_submit` | 優先1 が有望なら強 m2 上で確率平均を test 提出 | LB 0.871 超の確認。優先1 が +2SE 未満なら実施しない | 未実施(kernel スカフォールド済@1e3be5f3) |

**push/submit 見積り**: push 最大 3(DA1×1 + ENS×2) / submit 最大 1(ENS のみ・ensemble が有望な場合)。優先 1 は offline なので push 不要。

---

## 🔄 中断 → 再開手順

セッションが切れた / Claude を再起動した時:

1. **このファイル** (`task_board.md`) の「現在のフォーカス」「In Progress」を読む
2. `report/NN_score_report.md` (最新 Cycle) で前回スコアと「次の打ち手」を確認
3. `knowledge/NN/baseline_proposal.md` で採用手法を確認
4. `session/YYYY-MM-DD_<sid>.md` で直前の対話ログを必要に応じて参照（ローカルのみ、gitignore）
5. In Progress の最初の未完項目から再開
6. 作業中に方針を変更したら **このファイルを必ず更新**

---

## 📝 メモ (現サイクル特有の留意)

- **参照ドキュメント追加 (2026-06-01)**: `knowledge/13_rag_vs_graphrag_decision_guide.md`（RAG vs Graph RAG の判断基準・Anthropic はフローチャート未公開を明記・本タスクは素の RAG が正解）/ `knowledge/14_llm_model_selection_and_our_reader.md`（LLM/MCQ reader 選定基準＋現 reader の課題と改善）。retrieval/モデル選定で迷ったら参照。
- **Cycle 01 から dataset 改良 (cirrussearch 切替) は除外** (2026-05-27 ユーザー指示)。Cycle 01 はあくまで days 手法のうち retrieval / models / ensemble に集中。
- RTX 3080 10GB 制約下では、Cycle 01 フル構成 (3 モデル × 2 retrieval × 4 TTA) は学習・推論に数日必要 → **まず簡略版 (1 model × 1 retrieval × 2 TTA) で疎通確認**
- 1 サイクル完結ごとに commit、コミット message prefix は `NN <内容>` 形式
- 提出は 1 日 1 回まで (`scripts/submit.py` で自動ガード)
