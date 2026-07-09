# 状態ファイル

## 現在フェーズ
operating
(harness-setup → operating → paused → error-stopped → done
 ※operating が定常。paused=ユーザーが cron を止めた状態、
  error-stopped=自動タスクが停止理由を書いて終了した状態)

## 完了項目
- [x] フェーズ0: ハーネス構築(2026-07-05。カグラー作成・プロジェクト割り当て・
      crontab 登録・claw_kaggle_cycle.sh・CLAUDE.md §4-1b 授権)
- [x] 初回週次計画タスク発行(2026-07-05 21:11、task 1e3be5f3、実行確認済み)
- [x] 初回日次実行タスク(2026-07-07 失敗→2026-07-08 成功)
- [ ] 初回 submit(週次計画の実験が complete になり基準を満たした日)

## 次のアクション
毎日 10:07 の日次実行タスクを cron が自動発行する。人間の作業は
(a) claw-empire UI のレビュー承認(yoloMode OFF の間のみ)と
(b) 週次計画の内容確認(task_board.md)。

## 最後のエラー
(なし)

## 停止理由(停止時のみ記入)
(なし)

## レビュー依頼事項(awaiting-approval時のみ記入)
(なし)

## 記録(コスト試算・ゴールデン結果など)
- 2026-07-05 構築: claw-empire は claude を --dangerously-skip-permissions で起動
  するため自動タスク自体は無人実行可。ただし yoloMode OFF のため、タスク完了後の
  レビュー承認(=worktree→main マージ)のみ UI で人間の1クリックが必要。
- GPU 予算: Kaggle T4 週30h。push は1日最大1件(日次タスク)なので通常は収まる。
- submit 予算: Kaggle 5/日・自主1/日(scripts/submit.py がガード)。
- 2026-07-06 週次計画(task 9c6b51ec-2): report/weekly/2026-07-06.md 作成・task_board.md に週次計画追記。先週は push/submit ゼロ。来週の優先=R2b ensemble offline 分析→DA1 data augment→ENS submit(条件付き)。
- 2026-07-08 日次実行: DA1 COMPLETE(wall486分, adj+0.098 w/ home-advantage bias)・R2b ensemble offline分析完了(ensemble +0.016<+2SE→ENS不採用)。submit 0本・push 0本。週次計画3件完了。
- 2026-07-09 日次実行: 回収対象なし(DA1は07-08に回収済)・submit 0本・push 0本。07-06週次計画の全3件が完了/dropのため未実施実験なし。次週計画待ち。
