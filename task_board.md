# Task Board — Kaggle LLM Science Exam

> **このファイルは Claude が中断後に作業を再開するための単一の真実の源 (single source of truth)**。
> プロジェクト全体のロードマップ + 現サイクルの詳細計画 + 進捗 + 再開手順を集約する。
> 作業を進めるたびに必ず更新すること（Done に移す、In Progress を更新する）。
> 関連: 詳細規約は `CLAUDE.md`、Cycle 01 採用案は `knowledge/01/baseline_proposal.md`。

---

## 🎯 現在のフォーカス

**Cycle 04 — Self-Route 計画確定(2026-06-16)。診断ファースト。04_00 はユーザー理解後に実行（勝手に push しない）。**

> 計画書 `knowledge/04/cycle04_1_selfroute_plan.md`。Self-Route を (A)long-context reader〔本命〕+ (B)routing〔条件付き〕に分解。retrieval は Cycle03 確定の TF-IDF→bge-reranker(q=prompt) 据え置き。reader 本命=ModernBERT-large（要 MCQ head fine-tune・要出典確認）/ literal Self-Route 用に Qwen は条件付き。
> - **進め方**: 04_00 診断(失敗モード×確信度, push1) → 04_01a reader世代差(push2/sub1)・04_01b context深さ4水準(push4/sub2)・04_01c fine-tune grid(push2/sub1) → 04_02 希釈チェック(push0) →〔希釈ありなら〕04_03 routing(τ offline掃引, push1/sub2) → 最終確認(sub1)。**合計: 基本 push9/submit5、routingまで push10/submit7**。
> - **「調整は十分に」×「GPU週30h」両立**: retrieval pool を dataset 化し再利用／routing τ は offline 掃引(追加pushゼロ)／04_00 が示す律速レバーに集中(全grid機械回しせず枝刈り)／反復は浅く・最良のみ 8k 確定 → 実GPU ~15-20h/週目標。
> - **04_00 診断 完了(2026-06-17, wall140分)＝結果は「LB律速を断定不能」**（`report/04/04_00_diagnostic.md`）。official-40 飽和(誤答1問=上位漏れ・診断不能)／g-ronimo 検索漏れ75%だが分布外で非転移。唯一の示唆: STEM proxy 上で **reader-miss=0・retrieval-miss=0**＝強reader/corpus は proxy 伸びしろ0、動くのは上位漏れ=long-context のみ。**val↔LBギャップ(0.99 vs 0.871)を飽和val が捉えられず**。
> - **含意**: ①reader世代差(04_01a)は proxy 支持なし ②long-context 試行には ModernBERT が必須(m2は~1024上限)で 04_01a は 04_01b の前提＝結合 ③ModernBERT の価値は「賢さ」でなく「長context の乗り物」。
> - **measurement-first 成功(2026-06-17, 04_00b wall66分)**: cdeotte held-out 2000問で **非飽和な STEM val を獲得**（MAP@3=0.6216・誤答1047件）。`report/04/04_00_diagnostic.md`。
>   - **本命レバー確定=強い reader**: coverage 統制した in-corpus(1341問)で **読解ミス67%が最大**・上位漏れ33%。official-40 飽和で見えなかった信号を非飽和データで初支持。
>   - **adjudicator=cdeotte in-corpus サブセット**（相対ランキング用・勝者は LB 確認）。絶対値は LB 非較正(71% ＜ LB87%)。
>   - **corpus 据え置き**: 全体の検索漏れ63%は coverage-gap アーティファクト(g-ronimo同型)で host LB に非転移。
> - **次=04_01 reader（強い reader 本命 + long-context 副次）**。ModernBERT/Qwen を Kaggle dataset 化して MCQ head fine-tune→cdeotte in-corpus で相対ランキング→勝者 LB。現ベスト=03_04b 0.855/0.871。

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

---

## 週次計画 2026-07-05

### 状況サマリ（worktree 外の未コミット実験結果を含む）

本 worktree の最終 commit (333f3a3) 以降、main 作業ディレクトリで Cycle 04 の reader / routing 実験が完了している（出力は .gitignore 対象、レポートは main 上の未コミットファイル）。以下は計画に影響する確定所見:

1. **04_01a/c reader swap → FAILED**: ModernBERT-large は m2 を大幅に下回る（cdeotte MAP@3: 0.452→0.483 vs m2 0.622）。根本原因 = 160問データ希少 × m2 reward-model 事前学習の優位。`report/04/04_01_reader.md`（main 未コミット）。
2. **04_R0-R1 Qwen-7B-4bit routing**: Qwen 単体は m2 より弱い（cdeotte 0.542 vs 0.622）。ただし **oracle ensemble MAP@3=0.757（all_m2 比 +0.137）**で相補性は大きい。`report/04/04_R1_routing.md`（main 未コミット）。
3. **04_R2 routing offline**: hard routing（Adaptive-RAG / Self-Route / CRAG）は全 policy で all_m2 baseline 未満 → **routing 信号による振り分けは不採用**。
4. **04_R2b m2 確率ダンプ**: kernel 作成済（`kaggle/04_R2b_m2_probs/`）・**未 push**。確率 ensemble（m2+Qwen の per-option 確率平均）の検証がこれにブロックされている。

→ 現ベスト = **03_04b Public 0.855 / Private 0.871（変化なし）**。次の突破口 = (a) 確率 ensemble（oracle +0.137 の一部捕捉）/ (b) m2 データ拡張（160問希少の根本解消）。

### 実験候補（§7-bis 拡張: kernel dir + 状況列を追加）

| NN | kernel dir | レバー | 調整パラメータ（変数・水準） | 仮説 | 証明したいこと | push数 | submit数 | 状況 |
|---|---|---|---|---|---|---|---|---|
| 04_R2b | `kaggle/04_R2b_m2_probs/` | 確率 ensemble（m2×Qwen） | m2 per-option 確率(p_A..p_E)をダンプ → 等重み・加重(α={0.4,0.5,0.6})で Qwen と offline ensemble | hard routing は信号不要の確率平均で oracle +0.137 の一部を捕捉できる | ensemble MAP@3 が all_m2 + 2SE（≈+0.03）を超えるか。審判=cdeotte n=1200→超えれば LB 確認 | 1 | 0 | 未実施 |
| 04_DA1 | `kaggle/04_DA1_data_augment/` | m2 データ拡張 | training: official 160問 → cdeotte ~5000問（**adjudicator seed42-2000 は除外=リーク防止**）。push1=lr1e-5/ep3（主構成）、push2=ep5 or lr2e-5（wall-time が 6h 未満の場合のみ） | 160問データ希少が reader 律速の根本原因（04_01 で確定）。学習データ拡大で読解ミス(67%)減少 | cdeotte adjudicator(seed42-2000 in-corpus)で MAP@3 > 0.622(現 baseline)。**ただし分布 home-advantage あり→改善確認後は必ず LB で検証**。baseline 再現値≈0.622 を確認（リーク検知カナリア） | 1-2 | 0-1 | 未実施 |
| 04_ENS | `kaggle/04_ENS_ensemble_submit/` | ensemble test 提出（条件付き） | R2b/DA1 の結果次第: 最良構成で test 200問を end-to-end 実行 | 確率 ensemble or データ拡張 m2 が LB で現ベスト超 | LB で 03_04b (0.871) を超えるか。審判=LB(Public/Private) | 1 | 1 | 未実施（R2b/DA1 結果待ち） |

**push/submit 合計**: push 4, submit 0-2（submit は LB 検証が必要な場合のみ）

### 期待効果（本文・§7-bis に従い表外）

- **04_R2b**: oracle +0.137 から等重み ensemble で +0.03〜0.06 を捕捉できれば cdeotte MAP@3 ~0.65〜0.66。ただし m2-short@512 上の cdeotte ensemble が LB 0.871（+reranker+max_len1024 の強い m2）上で有意な差になるかは推定困難。R2b 自体は確率ダンプのみ（submit なし）で、R2 offline スクリプト（`kaggle/04_R2_routing_offline/`、main 上）で offline 比較。
- **04_DA1**: 160→~5000問で m2 読解力が向上すれば、現 pipeline の最大律速（読解ミス 67%）を直接改善。cdeotte 0.622→0.70+ が出れば LB +0.02〜0.03 に相当する可能性。**リーク防止**: adjudicator（seed42-2000）は training から完全除外する。**分布バイアス注意**: cdeotte で学習した m2 を cdeotte adjudicator で評価するため、分布 home-advantage で改善が過大評価される可能性あり。改善確認後は LB（04_ENS）で最終確認が必須。
- **04_ENS**: R2b/DA1 の結果次第。両方不発なら Cycle 04 を「reader=m2 固定・LB 0.871 確定」で締め、Cycle 05（ModernBERT 8K / Qwen-14B 等のモデル世代更新）へ移行。

### 依存関係

```
04_R2b push → m2 probs 取得 → R2 offline ensemble 比較
                                      ↓
04_DA1 push → 拡張 m2 の cdeotte スコア取得
                                      ↓
                        → 勝者決定 → 04_ENS submit（条件付き）
```

04_R2b と 04_DA1 は**並列実行可能**（Kaggle 同時 2 本まで）。04_ENS は両方の結果を待って構成決定。

**注意**: R2b → ensemble 比較に使う offline スクリプト（`kaggle/04_R2_routing_offline/`）は main 作業ディレクトリ上にのみ存在（本 worktree 未コミット）。offline 比較は main 上で実施するか、先にポーティングが必要。

**DA1 runtime 注意**: augmented training（~5000問×epoch3）の wall-time は未測定。push1（lr1e-5/ep3）で wall-time を確認し、§4-2 の 6h 基準内であることを検証してから push2（epoch5 or lr2e-5）を判断。epoch5 は 6h 超のリスクがあるため事前測定必須。
