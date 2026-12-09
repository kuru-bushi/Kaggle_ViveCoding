# system-overview — Kaggle 自動サイクルの構成

## 目的
Kaggle LLM Science Exam の実験サイクル(計画→push→回収→submit)を、
claw-empire のエージェント「カグラー(Kaggler)」による自動タスクとして無人運転する。

## 構成図

```
[cron (ikeda の crontab, WSL)]
  │ 月曜 09:03  weekly
  │ 毎日 10:07  daily
  ▼
[scripts/claw_kaggle_cycle.sh]
  │ 1. claw-empire が落ちていれば自動起動 (healthz 監視)
  │ 2. loopback 認証 (GET /api/auth/session → Cookie + CSRF)
  │ 3. タスク作成 → カグラーに assign → run
  ▼
[claw-empire (http://127.0.0.1:8790)]
  │ カグラー = claude CLI を --dangerously-skip-permissions で spawn
  │ 作業ディレクトリ: .climpire-worktrees/<task-id> (git worktree)
  ▼
[Kaggle_ViveCoding プロジェクト]
  │ 週次: task_board.md に実験計画を追記、kernel dir 準備
  │ 日次: scripts/kaggle_run.py で --status/--output/push --no-wait
  │       scripts/submit.py で submit (自主1日1回ガード)
  ▼
[Kaggle T4] → 結果を data/tmp/runs/ に回収 → task_board.md / report/ に記録
  ▼
[レビュー会議 → CEO 承認 → worktree を main にマージ]
  (yoloMode ON なら自動承認 / OFF なら UI で人間が1クリック)
```

## 主要 ID・パス(環境固有)

| 項目 | 値 |
|---|---|
| claw-empire | /mnt/c/Users/USER/Desktop/task/claw-empire (v2.0.4) |
| プロジェクト ID | a9b2f3d1-b115-4946-8aad-9e90572c2c17 |
| カグラー agent ID | 8ea59f1b-b2da-4ec4-8ec7-b0f17afccfc1 |
| cron ログ | ~/.claw-kaggle-cron.log |
| サーバー自動起動ログ | ~/.claw-empire-logs/dev.log |
| タスク実行ログ | <claw-empire>/logs/<task-id>.log |

## 前提条件
- WSL が起動していること(cron は PC オフ時のタスクを追い掛け実行しない)
- ~/.kaggle/kaggle.json が有効(scripts/setup_kaggle.sh で生成済み)
- claude CLI がログイン済み(~/.local/bin/claude)
- 判定基準の正は ../CLAUDE.md §4(§4-1b 自動運転の授権・§4-2 スキップ基準・§5 提出前確認)
