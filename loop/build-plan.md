# build-plan — Kaggle 自動サイクル 全体計画

仕様の正: ../CLAUDE.md §4(push/submit 基準)。本ファイルはループの構築・運用・拡張計画を定める。

## フェーズ0: ハーネス構築(完了 2026-07-05)

- [x] Kaggle 専門エージェント「カグラー」を claw-empire に作成(dev 部署・senior・claude)
- [x] Kaggle_ViveCoding プロジェクトを manual モードでカグラー専任に割り当て
- [x] scripts/kaggle_run.py(push→status 監視→output 回収の1コマンド化)
- [x] scripts/claw_kaggle_cycle.sh(cron→claw-empire タスク発行、サーバー自動起動込み)
- [x] crontab 登録(weekly: 月曜 09:03 / daily: 毎日 10:07)
- [x] CLAUDE.md §4-1b「自動運転サイクルの授権」追記
- 合格基準: weekly 実行でタスクが created→assigned→running になること(2026-07-05 確認済み)

## 定常運用ループ(operating)

### 週次計画(月曜 09:03 → カグラー)
1. task_board.md / report/ / data/tmp/runs/ の最新結果を確認
2. knowledge/ の教訓を踏まえ実験候補を優先度順に最大3件選定
3. task_board.md に「## 週次計画 YYYY-MM-DD」を追記(kernel dir 名・仮説・期待効果・実施状況)
4. kernel dir 未作成なら作成まで(push はしない)

### 日次実行(毎日 10:07 → カグラー)
1. 回収: push済み・未回収の実験を kaggle_run.py --status で確認、complete なら --output で回収し記録
2. submit 判定: §4-2/§5 基準を満たす本命が1本 かつ 自主1日1回枠が空きなら submit.py で提出、LB を記録
3. push: 週次計画の次の未実施実験を1件、kaggle_run.py --no-wait で push(1回のタスクで最大1件)

### 不変条件(ガードレール)
- GPU は NvidiaTeslaT4 固定。submit は scripts/submit.py 経由のみ(1日1回ガードを迂回しない)
- push は週次計画に記載された実験のみ。迷ったら submit しない
- 全アクションを task_board.md に記録。エラー時は loop/runbook.md → 復旧1回試行 → だめなら
  loop/state.md に停止理由を書いて error-stopped にする

## フェーズ1(候補): 完全無人化
- yoloMode ON(ユーザー判断待ち。ON にするとレビュー承認→マージまで無人)
- 合格基準: 人間の操作ゼロで 週次計画→push→回収→submit→マージ が1週回る

## フェーズ2(候補): 通知とレポート
- 日次実行の末尾に週間サマリー(LB 推移・GPU 消費時間)を report/ に自動生成
- 停止(error-stopped)時にユーザーへ通知する手段の追加(claw-empire messenger 等)

## フェーズ3(候補): 実験生成の高度化
- 週次計画に「前週のベスト設定の周辺探索」を自動組み込み(ハイパラ grid の自動提案)
- GPU 週30h 予算からの逆算で実験本数を自動調整
