# Cycle 04 — Self-Route（long-context reader + routing）計画書

## 1. 目的と概要（最初に読む）

**何の計画か**: Cycle 03 で「retrieval 側は天井・reranker 完了・第1段は非律速」と判明した。残る最大の未開拓レバーは **reader（解答モデル＝LLM）**。本サイクルは **Self-Route**（RAG でまず答え、足りなければ long-context に回す2段方式）を題材に reader を強化する。

**なぜ Self-Route を2つに分解するか（最重要・advisor 2026-06-15）**: ユーザー要望の「Self-Route」は実は2つの別物の束:
- **(A) long-context reader 化** … top-5@1024 → top-20〜50@4k-8k を読める強い reader に上げる。**精度の本命はここ**。
- **(B) routing（Self-Route の振り分け）** … 確信度で easy=short / hard=long に振り分け。**条件付きの上乗せ**。

混ぜて作るとどちらが効いたか分からない（1変更1実験）。さらに **routing の本来の動機（コスト削減）は本コンペでは弱い**: 重いのは 2.3M コーパスの encode/rerank であって、テスト200問の reader 推論は long-context でも数分。よって routing が**精度で**正当化されるのは「**long-context が易問を希釈で悪化させる**」場合のみ。これは未検証 → 04_02 で確かめてから 04_03 を作る。

**結論（方針・ユーザー決定 2026-06-16「診断ファースト」）**: **04_00 診断 → 04_01 long-context reader を全問で確立 → 04_02 希釈チェック →（希釈ありの時だけ）04_03 routing**。retrieval は Cycle 03 で実測確定した **TF-IDF→bge-reranker-v2-m3(query=質問のみ)** を据え置き（dense/hybrid は負けたので蒸し返さない）。

現ベスト（Cycle03 確定）= **03_04b: Public 0.855 / Private 0.871**。これを基準に 0.871 超を狙う。

**診断結果による確定（2026-06-17, 04_00/04_00b）— [[../../report/04/04_00_diagnostic]]**:
- **adjudicator = cdeotte held-out 2000 の in-corpus サブセット（gold_in_top50=1 の1341問）**。official-40 は飽和（誤答1）で使えず、measurement-first で非飽和 STEM val を獲得（cdeotte MAP@3=0.6216・誤答1047）。**相対ランキングに使い勝者は LB 確認**（絶対値は LB 非較正: in-corpus 71% ＜ LB 87%）。
- **本命レバー = 強い reader（読解ミス67%直撃）**: coverage 統制した in-corpus 誤答の67%が読解ミス → 04_01a reader swap は「長文の乗り物」だけでなく**読解力そのものが正当化**。long-context（04_01b, 上位漏れ33%）は副次。
- **corpus 据え置き**: 全体の検索漏れ63%は coverage-gap アーティファクト（g-ronimo 同型）で host LB に非転移。

最終更新: 2026-06-17（04_00/04_00b 完了・adjudicator と本命=reader 確定。次は 04_01 reader）。

---

## 2. 用語集

- **Self-Route**: RAG でまず答えさせ、LLM が「この文脈では答えられない」と判断したクエリだけを long-context（大量文脈）へ回す2段ルーティング（Li et al. 2024 ＝**要出典確認**。元動機はコスト削減）。
- **long-context reader**: 数千〜数万トークンの文脈を一度に読める解答モデル。
- **router（ルーター）**: 各問を「安い RAG 段 / 高い long-context 段」のどちらへ送るか振り分ける判定器。
- **confidence margin（確信度マージン）**: MCQ で reader が出す top1 と top2 の確率差（無次元 0〜1）。大きいほど自信あり → routing 信号。
- **希釈（dilution）**: 文脈を増やしすぎて無関係情報が混ざり、易しい問題で精度が落ちる現象。
- **confidence-cascade（確信度カスケード）**: 確信度で安い段→高い段へ回す方式。**encoder+margin 版の routing で、literal Self-Route（生成LLMの answerable 判定）とは別物**。
- **MCQ head（分類ヘッド）**: 5択を選ぶ分類層。新 reader はこれを fine-tune する必要があり drop-in 不可。
- **MAP@3**: コンペ公式指標（無次元 0〜1・大きいほど良い）。**ローカルスコア**＝公式40+g-ronimo の手元検証、**val/test スコア**＝旧 Public/Private LB（test=最終）。

---

## 3. ロードマップ（§7-bis 固定フォーマット・7列）

| NN | レバー | 調整パラメータ（変数・水準）＝チューニング列 | 仮説 | 証明したいこと | push数 | submit数 |
|---|---|---|---|---|---|---|
| **04_00** | 診断（最優先） | 変数なし（03_04b 再走で **失敗モード × 確信度マージン** を全問出力） | 低確信の誤答は上位漏れ/読解ミスが主で long-context に救える余地がある | 低確信サブセットを **検索漏れ/上位漏れ(文脈増で救える)/読解ミス(gold届くが誤答)** に分解 → Cycle04 の分岐を決定。審判=公式40+g-ronimo の per-question CSV | 1 | 0 |
| **04_01a** | reader 世代差 | reader: **m2(deberta-v3-large 基準) vs ModernBERT-large** ／ context 固定 top5@1024 | reader 世代差が読解ミスを減らす | 同 context で ModernBERT が m2 を上回るか（reader swap の素の効果）。審判=公式40+g-ronimo→LB | 2 | 1 |
| **04_01b** | context 深さ | 最良 reader で **深さ4水準: top5@1024・top10@2k・top20@4k・top50@8k** | 03_02 の 512→1024 改善を 8k まで伸ばせば上位漏れを救い精度↑ | 深さ単調増か頭打ちか（diminishing return 点）。審判=公式40 でふるい→**LB** | 4 | 2 |
| **04_01c** | reader fine-tune | 最良 reader×深さで **lr{1e-5,2e-5}×epoch{3,4} の小grid** | 学習設定で読解の安定性が変わる | reader を出し切る（過小学習で結論を誤らない）。審判=公式40+g-ronimo | 2 | 1 |
| **04_02** | 希釈チェック | context 長 short(top5@1024) vs long(top50@8k) を **易問/難問 別**に層別比較（04_01 ログから・新規 run 不要） | long は難問で＋・易問で−（希釈）なら routing に意味が出る | **希釈が実在するか**（routing の前提）。無ければ全問 long でよく routing 不要。審判=公式40+g-ronimo 層別 | 0 | 0 |
| **04_03 (=B, 条件付き)** | routing | router=confidence margin ／ **閾値 τ を分位 {0.2,0.35,0.5,0.65,0.8} の5水準で offline 掃引**（同一 run の予測から振るので追加 push 不要） | easy=short / hard=long が両 uniform を上回る | routing が「全問 long」を MAP@3（or 同点ならコスト）で上回るか。**04_02 で希釈ありの時のみ実施**。審判=公式40→LB | 1 | 2 |

**push/submit 合計（見積り・「パラメータ調整は十分に」反映）**:
- **基本計画（04_00 + 04_01a/b/c + 最終確認1本）**: push **9**（1+2+4+2）/ submit **5**（1+2+1+最終1）。
- **routing まで（04_02 で希釈確認できた場合）**: push **10** / submit **7**（+04_03 の push1/submit2）。
- submit 枠 5/日 → 基本 1〜2 日。**04_02 で希釈が無ければ 04_03 は実施せず submit 5 で打ち止め**。

**⚠️ 「十分にチューニング」と「GPU 週30h」の両立（必須運用）**:
- **retrieval pool を 1 回だけ計算し dataset 化して再利用**: TF-IDF top-50 → reranked top-50 は reader/深さ/学習設定を変えても**不変**。最初の1本で reranked pools(text) を kernel output 化し、以降の reader run は**それを load して retrieval+rerank をスキップ**（各 run の数十分を節約）。
- **routing τ は offline 掃引で追加 push ゼロ**: 1 本の run が short/long 両方の per-question 予測を吐けば、5 水準の τ は手元(or ログ)で振れる。
- **04_00 が示す律速レバーに GPU を集中**: 読解ミス律速なら 04_01a/c(reader)を厚く・04_01b(深さ)は薄く。上位漏れ律速ならその逆。**全 grid を機械的に回さず診断で枝刈り**。
- **反復は max_len/深さを小さめで回し、最良候補のみ 8k で確定**（Cycle03 の「反復512・最終1024」と同じ発想）。これで push 数を増やしても GPU 時間は抑える。
- 各 ModernBERT run は MCQ head fine-tune が要る（数時間/本）。**push 数=9 でも上記の再利用・枝刈りで実 GPU は ~15-20h/週に収める**のが目標。

> 間引き submit: 04_01b の深さ4水準は全 push しログ val を取り、**submit は両端 {@1024, @8k} の 2 本**（中間は push のみ）。m2@1024 基準は 03_04b 既提出 LB を再利用（submit 消費なし）。

---

## 4. 各レバーの設定基準・予測（考察の型・出典は要出典確認）

> 各行で「①設定基準（出典→値）②もしスコアが○○なら○○と言える（予測）③情報不足時は断定しない」を守る（[[../../knowledge/03/cycle03_6_rag_param_optimization]] §7-ter / memory `feedback-param-basis-and-consideration`）。

- **04_01 context 深さ**: 設定基準＝03_02 の「max_len 512→1024 で LB +0.018」（**本プロジェクト実測**）＋ 4th place「512→1280 で steady gain」（**要出典確認**）。予測: top50@8k が公式40+LB で 0.871 超 → 「長文化は本タスクの上位漏れ救済に効く」。超えず → 「現 reader/コーパスでは context 増の余地が無い（上位漏れより読解ミス or 検索漏れが律速）」と言える。
- **04_01 reader=ModernBERT-large**: 設定基準＝「2024 encoder・native 8k 文脈で deberta-v3 より長文に強い」（**要出典確認**＝model card で文脈長・年・ライセンス確認必須）。予測: 同 context でも m2 を上回れば「reader 世代差が読解ミスに効く」。
- **04_01c reader fine-tune（lr/epoch）**: 設定基準＝現 m2 は lr1e-5/3ep（Cycle01 踏襲・**本プロジェクト実測のデフォルト**）。ModernBERT は学習特性が異なりうるので lr{1e-5,2e-5}×epoch{3,4} を確認。予測: 過小/過大学習で reader 性能を取り逃さないことの担保（「reader を出し切る」）。大差なければ既定 lr1e-5/3ep で確定。
- **04_03 routing 閾値 τ**: 設定基準＝Self-Route の answerable 判定（**要出典確認**）を margin で近似。予測: easy=short が希釈を避け、hard=long が上位漏れを救い、両 uniform 超 → routing 有効。
- **批判的検証**: すべて proxy/小サンプルを疑い、公式40（SE±0.027）の小差は LB で確認。論文・順位・スコアの引用は実在を確認できるまで「要出典確認」を外さない。

---

## 5. LLM 選定（提案・いずれも要出典確認＝採用前に model card 確認 + Kaggle dataset 化が必要・no-internet）

- **本命: ModernBERT-large**（encoder, native 8k 文脈, 2024）。T4 で動き、現 MCQ パイプラインの **head 流用**が効く最低リスクの long-context 化。**※ MCQ head の fine-tune が必要**（公式160 で学習、g-ronimo は eval 専用）。
- **高天井 / literal Self-Route 用: Qwen2.5-7B-Instruct or Qwen3-Instruct（4-bit 量子化）**。生成 LLM で「answerable/unanswerable」を判定でき **literal Self-Route が組めるのはこちらだけ**。ただし量子化+生成で重く配線リスク高 → **04_02 で希釈が確認でき routing に進む & confidence-cascade で不足な場合のみ**検討。
- retrieval は **据え置き（TF-IDF→bge-reranker-v2-m3, query=質問のみ）**。long route 用は同 retriever で **pool を top-50 まで深く**引き reranker 順を維持。

---

## 6. push/submit 方針（Cycle 03 を踏襲）

- 全候補 push でログから val（公式40+g-ronimo）を読み、**submit は間引き点のみ**（希少 5/日 枠を保護）。
- **recall/診断ゲート先行**: 04_00 で分岐を決め、long-context が効く余地がある時のみ 04_01 に GPU 投資。希釈が無ければ 04_03 を作らない。
- 各 push は Kaggle T4 実行（CLAUDE.md §3-bis）。重い前計算（埋め込み等）は不要（retrieval 据え置き）だが ModernBERT 学習は要 fine-tune。
- **04_00 はユーザーが理解してから実行**（本人指示 2026-06-16）。それまで push しない。

## 7. 推奨パラメータ概要（★Cycle04 完了時に §7-ter で記入 — 現時点プレースホルダ）

> 04_00〜04_03 完了後に、採用 reader / context 深さ / routing 有無と閾値 を測定/理論の別つきで記入。誤答3分類でどの失敗にどのレバーが効いたかも対応づける。

| パラメータ | 採用値 | 根拠（測定/理論） | 状態 |
|---|---|---|---|
| reader | （04_01 で決定: m2 / ModernBERT-large / Qwen） | — | 未 |
| context 深さ | （04_01 で決定: top5@1024 / top20@4k / top50@8k） | — | 未 |
| routing | （04_02/04_03 で決定: 無し / margin-cascade / Self-Route） | — | 未 |
| retrieval | TF-IDF→bge-reranker(q=prompt)（Cycle03 継承） | 測定（Cycle03） | 確定（継承） |

## 関連
- [[../03/cycle03_6_rag_param_optimization]] — Cycle03 §7-ter 推奨パラメータ概要（reader 以外は確定・本計画の前提）
- [[../03/cycle03_7_hybrid_corpus_plan]] — 第1段 retrieval は非律速と示した結果（reader が次の理由）
- [[../14_llm_model_selection_and_our_reader]] — LLM/MCQ reader 選定基準（reader 候補の出発点）
- [[../13_rag_vs_graphrag_decision_guide]] — corpus/GraphRAG を後回しにする根拠
