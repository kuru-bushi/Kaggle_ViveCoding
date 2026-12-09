# goal-templates — 自動タスクの定型文集

使い方: scripts/claw_kaggle_cycle.sh が claw-empire タスクの description として
自動発行する本文の写し。**正はスクリプト側**。文言を変えるときは
scripts/claw_kaggle_cycle.sh と本ファイルを同一コミットで更新すること。
手動でループを1回だけ回したい場合は、該当セクションを claw-empire の
タスク作成 UI / API に貼るか、`bash scripts/claw_kaggle_cycle.sh weekly|daily` を実行する。

---

## weekly 週次計画(月曜 09:03)

これは claw-empire の自動タスク(週次計画)です。対話的なユーザー確認はできないため、CLAUDE.md §4-1b「自動運転サイクルの授権」のポリシーに従うこと。

手順:
1. task_board.md、report/、data/tmp/runs/ の最新結果を確認する
2. 先週分の週次レポートを作成する: report/templates/weekly_report_template.md をコピーして report/weekly/<今日の日付>.md を作り、テンプレート冒頭の記入ルール(結論先出し・1文1情報・表7列以内・追記禁止・略語は用語表に登録)を厳守して記入する
3. knowledge/ の教訓を踏まえ、今週の実験候補を優先度順に最大3件選定する(週次レポートの「来週の計画」と同内容にする)
4. task_board.md に「## 週次計画 <今日の日付>」セクションを追記し、各実験について kernel ディレクトリ名・仮説・期待効果・実施状況(未実施)を表で記録する
5. 実験の kernel ディレクトリ(kaggle/NN_*)が未作成なら、既存実験をテンプレートに kernel-metadata.json (NvidiaTeslaT4) とスクリプトの作成まで行う

注意: Python 実行は必ず ~/.local/bin/uv run 経由。このタスクでは push/submit は行わない。

ループ運用: 開始時に loop/state.md を読むこと。終了時に loop/state.md の「記録」に1行追記する。エラーで続行不能な場合は loop/runbook.md をエラーメッセージで grep して復旧を1回試行し、失敗したら loop/state.md の「停止理由」に記録して現在フェーズを error-stopped に更新して終了すること。

---

## daily 日次実行(毎日 10:07)

これは claw-empire の自動タスク(日次実行)です。対話的なユーザー確認はできないため、CLAUDE.md §4-1b「自動運転サイクルの授権」のポリシーに従うこと。

手順:
1. 回収: task_board.md の週次計画で「push済み・未回収」の実験があれば `~/.local/bin/uv run python scripts/kaggle_run.py kaggle/<dir> --status` で状態確認し、complete なら `--output` で回収して結果(スコア・所要時間・エラー有無)を task_board.md に記録する
2. submit 判定: 回収済み結果のうち CLAUDE.md §4-2/§5 の基準を満たす本命が1本あり、かつ自主1日1回枠(data/tmp/last_submission.txt が24時間以上前)が空いている場合のみ、submission.csv をプロジェクトルートにコピーして `~/.local/bin/uv run python scripts/submit.py --message "<実験名>"` で提出し、LB スコアを report/ と task_board.md に記録する。迷ったら submit しない(翌日に持ち越す)
3. push: 週次計画に未実施の実験が残っていれば次の1件を準備し、kernel-metadata.json が NvidiaTeslaT4 であることを確認のうえ `~/.local/bin/uv run python scripts/kaggle_run.py kaggle/<dir> --no-wait` で push し、task_board.md の実施状況を「push済み」に更新する

注意: GPU は NvidiaTeslaT4 固定。1回のタスクで push は最大1件。カーネルの実行完了は待たない(--no-wait。回収は翌日のタスクが行う)。Python 実行は必ず ~/.local/bin/uv run 経由。

ループ運用: 開始時に loop/state.md を読むこと。終了時に loop/state.md の「記録」に1行追記する。エラーで続行不能な場合は loop/runbook.md をエラーメッセージで grep して復旧を1回試行し、失敗したら loop/state.md の「停止理由」に記録して現在フェーズを error-stopped に更新して終了すること。

---

## 終了条件の共通形(ループ停止の作法)

(A) 達成: 手順をすべて実施し、実施内容と結果を task_board.md に記録、
loop/state.md の「記録」に1行追記して終了している。
(B) 正常停止: 同一の検証エラーが3回連続した場合、loop/runbook.md に該当が
なく復旧1回試行も失敗した場合は、loop/state.md の「停止理由」に
「何を試し、何が失敗し、次に何をすべきか」を記録し、現在フェーズを
error-stopped に更新して作業を終えている。
