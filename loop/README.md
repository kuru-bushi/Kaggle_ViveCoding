# loop — Kaggle 自動サイクルのループエンジニアリング設定
claw-empire + cron による週次計画・日次 push/submit の自律ループ。基準は ../CLAUDE.md §4 が正。

## 自律動作の原則
- 途中で人間に質問しない。迷ったら ../CLAUDE.md §4-1b と loop/runbook.md を参照
- 自動タスクの開始時に loop/state.md を読み、終了時に必ず更新する
- エラー時: エラーメッセージで loop/runbook.md を grep し、該当エントリの復旧を1回試行。
  失敗したら loop/state.md に停止理由を書いて終了
- push/submit の判定基準は自己判断せず ../CLAUDE.md §4-1b / §4-2 / §5 に従う。迷ったら submit しない
- すべての push/submit・結果・LB スコアは ../task_board.md に記録(ユーザー報告の代替)
- 状態検証は bash scripts/check-state.sh。自己申告での完了報告は禁止
- Python 実行は必ず ~/.local/bin/uv run 経由。GPU は NvidiaTeslaT4 固定

## ファイル配置
- loop/state.md: 現在フェーズ・停止理由 / loop/runbook.md: 復旧手順集
- loop/goal-templates.md: 週次・日次タスクの定型文(正は scripts/claw_kaggle_cycle.sh、同一コミットで同期)
- loop/build-plan.md: ループ全体計画 / loop/system-overview.md: 構成図
- scripts/claw_kaggle_cycle.sh: cron から claw-empire へタスク発行 / scripts/check-state.sh: state 検証
