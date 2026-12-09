# CLAUDE.md — Claude Code 用挙動ルール

このファイルは **Claude Code 専用の挙動ルール**。プロジェクトの一般ドキュメント（フォルダ規約、出力フォーマット、commit 規約、Python 環境等）は `README.md` / `docs/` / 各ディレクトリの `README.md` にある。

> **`@import` は使わない。** 各ドキュメントは「いつ読むか」を下の【フォルダ別ガイド】に書いてあるので、**その状況になったら必要なファイルを `Read` で読む**（常時 context に載せると中盤の内容が埋もれるため）。
>
> プロジェクト要件原本: `requirements.md`

---

## 常時厳守の挙動ルール（最優先・lazy load しない）

以下は取り返しのつかない／外部影響を伴うため、**毎回必ず本体ルールとして守る**（ファイル参照に逃がさない）。

### 0. 作業開始時チェックリスト

1. **`task_board.md` を必ず最初に開く** — 現在のフォーカス / 進捗 / 次のアクションを把握（単一情報源）
2. 最新の `report/NN_score_report.md` で前サイクルの結果と「次の打ち手」を確認
3. `knowledge/NN/`（該当 Cycle 専用）と `knowledge/` 直下の関連メモを参照
4. 該当サイクルを進める
5. **作業中・終了時に `task_board.md` を更新**

### 1. Python 実行は必ず `uv run`

- すべての Python 実行は **`~/.local/bin/uv run python ...`**（素の `python` を使わない）
- 依存追加は `uv add <pkg>`、初回は `uv sync`

### 2. commit 前の機密チェック（必須）

- `.env` と `~/.kaggle/kaggle.json` は **絶対に commit しない**（.gitignore 済）。コード中に API キー / 個人情報を直書きしない（環境変数経由）
- **commit 前に必ず**次を実行し、ヒットしたら commit を中止して `.gitignore` を更新:
  ```bash
  git diff --cached | grep -iE '(api[_-]?key|secret|password|kaggle_key|token=)' && echo "WARNING: possible secret found, ABORT" || echo "OK: no obvious secret"
  ```
- commit は 1 サイクル完了ごと。メッセージ先頭にサイクル番号（例: `01 baseline TF-IDF`）。`session/*.md` は commit しない

### 3. 学習スクリプトを実行する前の確認（必須）

`NN_train_pred.py` などの学習スクリプトを **実行する前に必ずユーザーに確認**:

1. **目的はどちらか**:
   - (a) **Kaggle に提出する** (Code Competition → Kaggle Notebook 経由で Private LB を取りに行く)
   - (b) **ローカルで loss / CV 信号を取得する** (実装の妥当性チェック・スコア感の把握)
   - 両方やる場合もあり (b → a の順)
2. 採用する構成 (簡略 / フル) と所要時間 (RTX 3080 での想定) を提示
3. ユーザーが OK と返したら起動。それまでは **絶対に勝手に長時間 GPU プロセスを起動しない**

> 理由: 学習は GPU 時間 / ディスク / メモリを長時間占有する。前提合意のないまま走らせると、ユーザーの想定とズレた成果物 (LB に出ない CSV、目的と違う構成 etc.) を作って時間を無駄にする。Cycle 01 v1 で実例あり (CSV 提出は Public LB の visible test 200 行しか採点されない、Code Competition は Notebook 提出が本筋)。

#### 3-bis. 学習・推論は 100% Kaggle Notebook 上で行う / ローカル GPU 学習は禁止（2026-05-31 ユーザー指示で強化）

> **大原則: モデルの学習・推論はすべて Kaggle T4 上（`kaggle kernels push` 先）で行う。ローカル GPU では学習しない。** これがリソース的に最も楽（ローカル GPU を占有しない・WSL2 の I/O 制約を受けない）で、実績もある（Cycle 02 f1/g1 は push のみで成功）。

- **本コンペは Code Competition**。提出物は CSV ではなく **Notebook（コード）**。`kaggle kernels push` でコードを上げると **Kaggle の T4 上で学習・推論が実行され**、そこで `submission.csv` が生成される。**学習を取りに行く場所は Kaggle であって、ローカル GPU ではない**。
- **提出のためにローカルでモデルを学習させない**（禁止）。`NN_train_pred.py` のローカル長時間学習も原則やらない。
- **動作確認の優先順位**（上ほど推奨）:
  1. **push して Kaggle 実行ログで確認**（本番と同一環境。internet OFF の落ち方も含め最も確実）。**`push` には 1 日あたりの回数制限が無い**ので、配線が通るまで何度でも push してログで確認してよい（消費するのは GPU 時間のみ → 下記）。**ローカル GPU で学習させると非常に時間がかかる（WSL2 I/O 制約・GPU 占有）ため、学習も配線確認も Kaggle Notebook 上で行う。**
  2. **ローカルの GPU を使わないドライラン**（import が通るか・retrieve 関数が数行で動くか・出力 csv の列/形式が正しいか。**モデル forward はしない＝数秒で終わる**。即死系の typo / ロジックバグだけ潰す）。これは push 前に GPU 時間を節約したい時の任意手段で、必須ではない。
- **唯一の有限リソースは Kaggle GPU 週 30 時間**（push の回数ではなく実行時間）。1 実行が数十分なので週単位では余裕があるが、配線ミスで無駄に何度も回さないよう、即死バグだけは push 前の数秒ドライランで潰すと節約になる。
- **ローカルで GPU を使う smoke は原則しない**。どうしても必要なら **GPU forward を含めても 3 分以内**に収める縮小設定でのみ。ただし極端に縮めると本番と乖離したエラーが出る（例: `max_len=96` で `truncation="only_first"` がオプションを残せず Truncation error → 本番 512 では出ない偽陽性）。**縮小しすぎた smoke のエラーは本番のバグとは限らない**点に注意。
- 例外: ローカルで学習した重みを Kaggle Dataset 化する inference-only Notebook 構成を採る場合のみローカル学習が要るが、本プロジェクトは **Kaggle 上 fine-tune を既定**とし、この例外は採らない。

### 4. Submit する前の確認（必須）

#### 4-0. `push` と `submit` は明確に使い分ける（2026-05-30 ユーザー指示）

Code Competition の提出は **2 段階の別操作**。混同しない:

| 操作 | コマンド | 何が起きるか | 制限 | 並列 |
|---|---|---|---|---|
| **push（コードのアップロード + Kaggle 上で実行）** | `kaggle kernels push -p <dir>/` | Notebook が **Kaggle の T4 上で学習・推論**し、`/kaggle/working/submission.csv` を生成 | **1 日あたりの回数制限なし**（消費は GPU 週 30h のみ）→ **配線確認は push で何度でも行える** | **複数 Notebook を同時に並列実行できる**（1 本の完了を待つ必要なし） |
| **submit（出力 csv をコンペに提出）** | `kaggle competitions submit -c <comp> -k <kernel> -v <ver> -f submission.csv -m "<msg>"` | push 済 kernel の **実行完了後の出力**をリーダーボードに提出 → Public LB が出る | **Kaggle 5/日・自主 1/日**（希少。配線確認には使わない） | 1 回 1 ファイル |

→ つまり **動作確認（配線チェック）は push で行い、1 日制限を消費しない**。submit の 1 日枠は「LB に出す本命 1 本」にだけ使う。

> **自動化 (2026-07-05 追加)**: push → status 監視 → output 取得は `scripts/kaggle_run.py` で 1 コマンド化済み（複数カーネル並列対応）。使い方は `knowledge/15_kaggle_push_automation.md` 参照。**§4-1 の「push 直前のユーザー確認」ルールはこのスクリプトを使う場合も変わらず適用される。**

- **順序**: `push`（アップロード+実行）→ kernel が COMPLETE → `submit`（提出）。**実行が終わるまで submit はできない**（出力 csv が無い）。
- **「アップロードだけ」と言われたら `push` のみ**行い、`submit` はしない。push は quota が緩いので複数本を並列に上げてよい。
- **submit は希少リソース**（自主 1/日）。複数 push して並列実行 → 結果が出揃ってから「どれを submit するか」を §5 の表でユーザー確認してから 1 本提出する、が基本動線。
- CSV 直接 upload は 400 で弾かれる（必ず kernel 経由）。memory `reference-kaggle-code-competition-submit` 参照。

#### 4-1. push / submit する直前に必ずユーザーに確認

1. **使用する GPU は `NvidiaTeslaT4` で良いか？** (デフォルト推奨。P100 は最新 PyTorch と非互換でエラー多発、A100/H100 は Kaggle 無料枠に無い、TPU は移植コスト過大 → **T4 が現実的な最高選択**。`kaggle/README.md` 参照)
2. 提出メッセージ (例: "01 v1 baseline DeBERTa MCQ")
3. 1 日提出上限 (Kaggle 5/日, 自主 1/日) に達していないか — `data/tmp/last_submission.txt` で確認
4. **そのサイクルの「提出予定ファイル × 提出状況」表を必ず提示する**（次項）

→ ユーザーが OK と返したら push / submit。それまでは push しない（Code Competition は kernel commit のたびに quota を消費する）。「アップロードだけ」指示時は push のみで止める。

#### 4-1b. 自動運転サイクルの授権（2026-07-05 ユーザー指示）

claw-empire の自動タスク（タイトルが【週次計画】または【日次実行】で始まるもの）においては、§4-1 の対話的ユーザー確認を以下のポリシーで**代替する**（ユーザー本人がこの自動化を明示的に指示した。発行元: `scripts/claw_kaggle_cycle.sh` + cron）:

- GPU は `NvidiaTeslaT4` 固定。変更が必要になった場合は push せず task_board.md に理由を記録して停止する
- push してよいのは task_board.md の週次計画に記載された実験のみ。日次タスク1回あたり push は最大1件
- submit は自主1日1回制限（`scripts/submit.py` のガード）と §4-2/§5 の基準を満たす場合のみ。**迷ったら submit しない**（翌日に持ち越す）
- すべての push/submit・結果・LB スコアは task_board.md に記録し、ユーザーへの報告はこの記録で代える
- ユーザーが直接会話している対話セッションでは、従来どおり §4-1 の確認を行う（この節は自動タスク限定）
- ループの設定ファイル一式は **`loop/`** にある: state.md（現在フェーズ・停止理由）/ runbook.md（エラー復旧手順集）/ goal-templates.md（自動タスク定型文）/ build-plan.md（全体計画）/ system-overview.md（構成図）。自動タスクは開始時に loop/state.md を読み、終了時に更新すること。状態検証は `bash scripts/check-state.sh`

#### 4-2. 実行が長すぎた kernel は submit せずスキップ（必須・2026-06-08 ユーザー指示）

Kaggle Notebook の実行上限は **12h（720分）**。これに近い・超える長時間 run は **Kaggle がセッションを「正常完了」と記録せず、`submission.csv` を出力していても submit が 400 で弾かれ提出不可になる**（リトライ/翌日でも通らない）。

- **目安（本プロジェクト実測）**: 〜144分の run は submit 成功、**623分・707分（≒10〜12h）の run は提出不可だった**（Cycle 03 03_03 の e5-base/bge-base、`report/03/03_03_embedder.md`）。
- **ルール**: **実行時間が長すぎた（≒6h 超・特に 720分に迫る）run は submit を試みずスキップ**し、report に「提出不可（実行時間超過）」と明記して次へ進む。submit が 400 を返したら quota や API 障害と早合点せず、まず **正常完了した別 kernel の再submit で API 健全性を切り分ける**（gte 再submit が通れば API は正常＝その kernel 固有の長時間失敗）。
- **予防（推奨）**: 重い処理（例: dense 埋め込みで 2.1M コーパスを encode）は **事前計算して Kaggle dataset 化し、提出 kernel は index ロードのみで短時間完了させる**設計にする（in-kernel で全部やると 10〜12h で破綻）。

### 5. サイクルごとの提出ファイルは複数（必須提示の表）

**前提**: 1 サイクル (`NN` = 01, 02, ...) には複数の提出ファイル（backbone 違い、retrieval 有無、ensemble 構成違い、TTA 設定違い等）が含まれる。Cycle 01 では実際に m1/m2/m3 の **3 ファイル**を別々に提出している。今後の Cycle も同様に複数提出が基本。

そのサイクルで 1 件でも push / submit する直前には、ユーザーに必ず以下の形式で **そのサイクルの全提出予定ファイルの状況表** を提示してから承認を待つ:

```
## Cycle NN 提出状況

| # | submit/ dir | 説明 (backbone / retrieval / ensemble / TTA …) | 提出状況 | sub ref | Public LB | Private LB |
|---|---|---|---|---|---|---|
| f1 | submit/NN_<purpose>/ | <説明> | ✅ 提出済 | <ref> | 0.xxx | 0.xxx |
| f2 | submit/NN_<purpose>/ | <説明> | 🟡 これから提出 | -    | -     | -     |
| f3 | submit/NN_<purpose>/ | <説明> | ⬜ 未提出 (このセッション外) | - | - | - |
```

- 「提出予定ファイル」は `knowledge/NN/` の採用案と `submit/NN_*/` の現状から導く
- 「提出状況」は `kaggle competitions submissions <comp>` で実機照会した結果と突き合わせる（記憶や docs だけに頼らない）
- これから push するファイルは 🟡 にして、ユーザーがその行で OK と言ったら push
- 提出後は表を更新し、commit メッセージにも反映

> 理由: 「単発で 1 ファイル提出」という頭で push すると、サイクル全体の進捗把握が壊れる。表を毎回出すことで「全体計画 vs 現実」のズレが即座に検出できる。Cycle 01 の振り返りで「提出ファイル一覧と backbone の対応が取れない」事故が起きた実例あり (2026-05-28)。

### 6. HF / モデル重みのダウンロード（必ず prefetch 経由・単発 curl 禁止）

- モデル/重みの DL は **必ず `scripts/prefetch_hf_model.py` 経由**（WSL2 の素 curl/wget は 1–4MB/s で遅く resume 無し。**単発 `curl`/`wget` での巨大 weight 取得・Windows `curl.exe` 経由は禁止**）。Kaggle データは `kaggle datasets download` / `kaggle competitions download`。
- **具体的コマンド（`--repo/--dest/--workers`）・オプション・`HF_TOKEN` 設定は → [`scripts/README.md`](scripts/README.md) 「HF / モデル重みの事前 DL」節**（本体をそこに集約）。

### 7. ドキュメント作成時の必須スタイル（report / knowledge / score_report / md 全般）

レポート・知識文書・score report などの md を**書く／更新するたびに毎回守る**（読み手が迷子にならないため。2026-06-06 ユーザー指示）:

1. **文書冒頭に「概要」を置く**: 本文に入る前に、**①何をした文書か ②なぜやったか ③結論（要点）**を数行で書く（＝結論ファースト。先に全体像とロジックの流れが分かるように）。長い実験レポートでは「最初に読む」節として独立させる。
2. **各章（節）の頭に 1〜2 文の概要を置く**: その節で「何を・なぜ・結論は何か」を先に示してから表や詳細に入る（いきなり数値表を出さない）。
3. **用語・単位・定義を明確にする**:
   - 初出の専門用語・指標・データセット名は**定義**を書く（例: 「val」が複数あるなら各々の実体・問題数・分布を区別して明記）。
   - 数値には**必ず単位／範囲**を添える（例: MAP@3 は無次元 0〜1・大きいほど良い、SE は同単位、wall は分、誤答分類は件数）。proxy 指標は「近似である」旨も書く。
   - 長い文書では冒頭に**用語集（定義表）**を設けると良い。
4. これに反する既存文書を見つけたら、編集ついでに概要・定義を補う。

#### 7-bis. 提出計画 / ablation 計画を立てるときの固定フォーマット（必須）

RAG/モデルのパラメータ調整計画（提出計画・ablation ロードマップ）を立てるときは、**必ず次の列を持つ表で書く**（列名・順序を変えない）:

```
| NN | レバー | 調整パラメータ（変数・水準） | 仮説 | 証明したいこと | push数 | submit数 |
```

- **NN**: 実験番号（例 03_03）。**レバー**: 調整対象の概念名（例 embedder / reranker / top-k）。
- **調整パラメータ（変数・水準）＝チューニングする列（必須）**: 実際に振る変数名と試す水準（例「埋め込みモデル: TF-IDF/gte-small/e5-base」）。**1 行 = 1 変更（1変更1実験）**。何をチューニングするのかが各行で一目で分かるよう必ず書く。
- **仮説**: なぜ効くと考えるか（機序）。**証明したいこと**: 反証可能な操作的主張 ＋ **誰が審判か（公式40 / g-ronimo / LB）と決定基準**。
- **push数 / submit数（必須・ユーザー指示 2026-06-16）**: そのレバーで予定する push 回数・submit 回数の**見積り**を各行に書く。**表の下（または末尾）に計画全体の push 合計・submit 合計も明記する**。push は無制限（GPU 週30h のみ消費）・submit は希少（5/日）なので、計画段階で submit 数を可視化して希少枠の配分を見えるようにする。
- 期待Δ・push の具体内容・事前準備などは表に入れず本文で補う（表に入れるのは push/submit の「回数」だけ）。**表は上記 7 列に固定**。
- **report / score_report に各レバーの結果をまとめるときも、この表（該当行）を必ず再掲する**（ユーザー指示 2026-06-06。仮説と証明したいことが結果とセットで残るように）。
- **各サイクルの report には「仮定（仮説）」と「証明したいこと」を必ず記載する**（ユーザー指示 2026-06-06）。**例外**: 仮定が特に無く、一般に調整をあまり要しないパラメータ（既定値で十分なもの）は **仮定を省略してよい**（その場合「証明したいこと」だけ簡潔に書くか、省略理由を一言添える）。

#### 7-ter. 計画（サイクル/ablation 群）完了時の「推奨パラメータ概要」（必須）

計画を一通り走らせ終えたら、文書末尾に **『推奨パラメータ概要』節**を必ず置く:

1. **採用すべき値の一覧**: 各レバーで最終的に採る値を表で（例: chunk=token256 / max_len=1024 / embedder=… / top-k=…）。**測定で決めたか理論で決めたか**を各行に明記。**確定した推奨パラメータは次サイクル以降のデフォルトとして引き継ぐ**（毎回ゼロから探さない。ユーザー指示 2026-06-06）。
2. **問題の切り分け → どのパラメータが適切か**: 誤答 4 分類（retrieval-miss / rank-miss / reader-miss）等で**失敗モードを切り分け、各失敗にどのレバーが効くか**を対応づける。例:
   - retrieval-miss（コーパスに無い/引けない）→ corpus 拡張(F1) / embedder(C1)
   - rank-miss（pool に在るが top-k 外）→ reranker(D1) / top-k(E1)
   - reader-miss（根拠ありで誤答）→ reader 側（本Cycleは m2 固定なので範囲外）
   - 希釈（context 過多）→ top-k 削減(E1)

> 詳細フォーマット（EDA / score report の項目・学習曲線運用・R1–R5 規約）は [`report/README.md`](report/README.md) / [`knowledge/README.md`](knowledge/README.md) / [`docs/conventions.md`](docs/conventions.md) 側。本節は「どの md にも共通の最低限スタイル」を定める。

#### 7-quater. 「1週間分（複数日にまたがる）計画」を立てるときの予算ルール（必須・ユーザー指示 2026-06-20）

数日〜1週間にまたがる実験計画（複数サイクル/複数レバーを跨ぐ週次ロードマップ）を立てるときは、§7-bis の 7 列表に加えて **以下の予算設計を必ず明記する**:

1. **push 回数・submit 回数を計画に織り込む**: §7-bis のとおり各行に push数/submit数を書き、**週合計の push / submit を冒頭または末尾に集計**する。submit は **5/日・自主1/日** の希少枠なので、週のどの日に何本 submit するかの**日割り**も示す（例: Day6 に最良 1 本のみ submit）。
2. **GPU 使用上限（週 30h）を考慮して GPU 時間を見積る**: 各 push の想定 wall（分/時）を出し、**週の実 GPU 時間の合計見積りと、30h 枠に対する残余（余り）を必ず明記**する。重い前計算（埋め込み等）は dataset 化して再利用し、同じ計算を何度も回さない。
3. **GPU を節約しすぎない（重要・ユーザー指示）**: 週 30h 枠を過度に余らせない。**余りが大きい（目安 8h 以上）なら、ablation の水準を増やす / 反復を厚くする / 追加の仮説検証 push を足して枠を活用する**。「安全に少なく回す」より「枠を使い切って検証を厚くする」を優先する（push は無制限・GPU 時間のみが有限なので、余らせるのは機会損失）。逆に 30h を超える計画は枝刈り（診断で律速レバーに集中）して収める。
4. **計画は条件分岐で書く**: 各日の実験は前日の結果次第で「やる/やらない」が決まる条件付きにし、撤退条件（ゲート）も明記する。クリティカルパス上の最大の未知数（配線リスク等）は週の最初に安価な疎通 push で潰す。


### 8. コンソール出力で専門用語を多用するときは、先に簡潔な用語説明を置く（ユーザー指示 2026-06-16）

ユーザーへの**コンソール応答**（チャット本文。md ドキュメントだけでなく会話そのもの）で専門用語・略語・指標名・固有のデータセット名を**多数**使うときは:

1. 本題（表・数値・結論）に入る**前に**、使う用語の**簡潔な説明（各 1 行程度）をまず記載**してから本文を書く。
2. 初出の用語には定義を添える（§7 の「用語・単位・定義を明確にする」のコンソール版。指標には単位/範囲も）。
3. 用語が 1〜2 個だけ・既に説明済み・自明な場合は省略してよい（毎回の用語集化は不要）。

> 理由: 読み手（ユーザー）が用語で詰まらず、結論とロジックの流れを追えるようにするため。専門語を説明なしに並べた応答は読みづらく、要点が伝わらない。

---

## フォルダ別ガイド（各フォルダの役割 ＋ いつ何を読む/書くか）

`@import` の代わりに、**下表の「いつ読む/書くか」の状況に入ったら、対応するファイルを `Read` で読んでから作業する**。詳細ルール（必須項目・フォーマット）は各ファイル側にあるので、ここでは内容を再掲しない。

| フォルダ / ファイル | 役割（何を置くか） | いつ読む / 書くか |
|---|---|---|
| `task_board.md` | 全 Cycle ロードマップ + 進捗の単一情報源 | **毎セッション開始時に必ず最初に開く**。作業中・終了時に更新（中断復元の起点） |
| `requirements.md` | プロジェクト要件原本 | スコープ・ゴールに迷ったとき |
| `README.md` | プロジェクト入門・フォルダ構成・セットアップ手順 | 全体像 / セットアップ / 提出コマンドの形を確認するとき |
| `docs/workflow.md` | サイクル定義・現行 Cycle 計画・task_board 規約・session ログ・**commit 規約** | サイクルを開始/完了するとき、中断から再開するとき、commit 規約の詳細を確認するとき |
| `docs/conventions.md` | 出力フォーマット・**loss 可視化(必須)**・**checkpoint/resume(必須)**・Python 環境・セキュリティ | **学習スクリプト (`NN_train_pred.py`) を書くとき**（loss 可視化と checkpoint の必須ルールあり、書く前に必ず読む）、EDA/score report のフォーマットを確認するとき |
| `knowledge/README.md` | knowledge 階層規約・search の Q&A 運用・**score 記載の R1–R5 必須規約** | knowledge にメモを置くとき、**score report / 振り返り文書を書くとき**（R1–R5 の必須考察規約があるので書く前に必ず読む） |
| `knowledge/NN_<title>.md` | Cycle 横断で参照する一般知識 | kaggler 手法・auth/submission 手順など汎用知識を参照するとき |
| `knowledge/12_web_fetch_jina_reader.md` | **JS 描画ページ（Kaggle Discussion/Writeup 等）の本文取得手段** | **Kaggle 記事・解法 writeup など Web 記事の本文を取りたいとき**（素の WebFetch/curl は失敗する。`r.jina.ai` Reader 経由を第一手段にする） |
| `knowledge/NN/` | Cycle NN 専用の採用案・別案・ensemble 詳細・hyperparam 結果 | 該当 Cycle の手法を確認/設計するとき、提出予定ファイルを導くとき |
| `knowledge/search/` | 人間が手動で調べた調査メモ | 既存調査を参照するとき。**その内容への追加質問は新規ファイルを作らず既存ファイル末尾に追記**（運用は `knowledge/README.md` 参照） |
| `report/README.md` | EDA / score report に含めるべき項目・学習曲線の運用 | report を書く前に項目を確認するとき |
| `report/NN_eda.md` / `report/NN_score_report.md` | Cycle NN の EDA / スコア記録 | 前サイクルの結果と「次の打ち手」を確認するとき、結果を書くとき |
| `kaggle/README.md` | Submit 用 Notebook 規約・選択可能 GPU・kernel-based submit 手順 | **Kaggle Notebook を書く / push / submit するとき**（書く前に必ず読む） |
| `submit/README.md` | 提出 Notebook スナップショット規約・提出履歴 | Kaggle に提出した後、Notebook を `submit/NN_<purpose>/` に保存するとき |
| `scripts/README.md` | setup / download / submit / prefetch スクリプトの一覧と使い方 | セットアップ・データ取得・提出補助スクリプトを使うとき |
| `models/` | モデル定義 / 学習済重み (`NN_<model_name>.py`) | 学習スクリプトからモデルを読み書きするとき |
| `data/{train,test}/` | Kaggle データ（.gitignore 済、Kaggle CLI が配置） | データ参照時（直接 commit しない） |
| `data/tmp/` | 中間ファイル（`last_submission.txt` 等） | 提出ガード・中間生成物を扱うとき |
| `session/` | 会話ログ（hook 自動生成、.gitignore 済） | 中断後に直前の文脈を復元したいとき（**commit しない**） |
