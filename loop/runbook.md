# runbook — Kaggle 自動サイクル エラー復旧手順集

形式: 症状(エラーメッセージ原文) / 原因 / 復旧コマンド / 検証コマンド

ルール:
1. 症状にはエラーメッセージを原文のまま書く(grep で一致させるため)
2. 復旧は実行可能なコマンドで書く。曖昧な指示は書かない
3. 検証には「復旧成功と判定できるコマンド」を必ず添える
4. 新しいエラーを解決したら、必ず新エントリとして追記する

---

## CLW-001: claw-empire API に接続できない
- 症状: `curl: (7) Failed to connect to 127.0.0.1 port 8790` / claw_kaggle_cycle.sh の
  `ERROR: server failed to start`
- 原因: systemd ユーザーサービス(claw-empire.service)の停止・起動失敗(ポート競合・pnpm 障害)
- 復旧: `systemctl --user restart claw-empire`。失敗するなら
  `journalctl --user -u claw-empire -n 50` でエラーを確認。
  ポート競合なら `ss -tlnp | grep 8790` で占有プロセスを特定して kill してから restart
- 検証: `curl -sf http://127.0.0.1:8790/healthz` が `{"ok":true,...}` を返し、
  `systemctl --user is-active claw-empire` が active

## CLW-002: API が {"error":"unauthorized"} を返す
- 症状: `{"error":"unauthorized"}`
- 原因: セッション Cookie 未取得、または書き込み時の x-csrf-token 欠落
- 復旧: `CSRF=$(curl -s -c /tmp/claw.cookies http://127.0.0.1:8790/api/auth/session | python3 -c "import sys,json;print(json.load(sys.stdin)['csrf_token'])")` で再取得し、
  書き込みリクエストに `-b /tmp/claw.cookies -H "x-csrf-token: $CSRF"` を付ける
- 検証: `curl -s -b /tmp/claw.cookies http://127.0.0.1:8790/api/agents | head -c 50` が JSON を返す

## CLW-003: タスク完了後、変更が main に反映されない
- 症状: タスクは done 相当なのに task_board.md の更新が見えない /
  `.climpire-worktrees/` にディレクトリが残り続ける
- 原因: yoloMode OFF のため、レビュー承認(CEO 決裁)待ちでマージが保留されている
- 復旧: claw-empire UI (http://127.0.0.1:8800) の決裁インボックスで承認する。
  恒久対応はユーザー判断で設定画面から yoloMode を ON にする
- 検証: `git -C /mnt/c/Users/USER/Documents/DevClaude/Kaggle_ViveCoding log --oneline -3` に
  タスクのマージコミットが現れる

## CLW-004: サーバーコードを編集しても挙動が変わらない
- 症状: nodemon のログに `restarting due to changes` が一度も出ない
- 原因: WSL2 の /mnt/c 上では inotify が効かず、nodemon がファイル変更を検知できない。
  systemd サービス運用では polling を切っているため自動再読み込みはされない(仕様)
- 復旧: コード編集後は `systemctl --user restart claw-empire` を実行する
- 検証: `curl -s http://127.0.0.1:8790/healthz` が返り、編集内容が反映されている

## KGL-001: kernels status の形式が想定と違う
- 症状: `KernelWorkerStatus.COMPLETE` のような enum 形式 / kaggle_run.py が状態を判定できない
- 原因: Kaggle CLI のバージョンで status 出力形式が異なる(2.1系="complete"、新系=enum)
- 復旧: scripts/kaggle_run.py は両形式を正規化済み。未知の形式が出たら status() の
  正規表現を修正し、knowledge/15_kaggle_push_automation.md に形式を追記
- 検証: `~/.local/bin/uv run python scripts/kaggle_run.py kaggle/01_ensemble --status` が
  `complete` 等の小文字ステータスを表示する

## KGL-002: push が 401/403 で失敗する
- 症状: `401 Unauthorized` / `403 Forbidden` (kaggle kernels push 時)
- 原因: ~/.kaggle/kaggle.json の欠落・失効、または権限(0600 でない)
- 復旧: `bash scripts/setup_kaggle.sh` を実行(.env の KAGGLE_USERNAME/KEY から再生成)。
  失効時は https://www.kaggle.com/settings で新トークンを発行し .env を更新してから再実行
- 検証: `~/.local/bin/uv run kaggle competitions list | head -3` が一覧を返す

## KGL-003: submit が自主1日1回ガードで拒否される
- 症状: `ERROR: self-imposed 1/day limit. Last submit at ...`
- 原因: data/tmp/last_submission.txt から24時間未経過(正常なガード動作)
- 復旧: 復旧不要。翌日の日次タスクに持ち越す(自動タスクでは --force を使わない)
- 検証: `cat data/tmp/last_submission.txt` の時刻から24時間経過後に再実行できる

## KGL-004: kernel が error で完了する
- 症状: kaggle_run.py の summary に `error` / ログ要約に `Traceback` や `CUDA out of memory`
- 原因: コードのバグ、OOM、依存パッケージ差異など(ログ末尾とエラー行の要約で判別)
- 復旧: data/tmp/runs/<dir>/ のログを確認して修正 → 同じ kernel dir を再 push。
  OOM は batch size / max_len を削減。§4-2 により実行が長すぎたものは submit 対象から外す
- 検証: 再 push 後 `kaggle_run.py kaggle/<dir> --status` が `complete`

## CRON-001: cron の時刻になってもタスクが発行されない
- 症状: ~/.claw-kaggle-cron.log に当日のエントリがない
- 原因: (a) WSL 自体が起動していなかった (b) cron サービス停止 (c) crontab 消失
- 復旧: (a) は仕様(PC オフ時は発火しない)。必要なら手動で
  `bash scripts/claw_kaggle_cycle.sh daily` を実行。
  (b) `sudo service cron start`。(c) `crontab -l` で確認し、loop/system-overview.md の
  スケジュールどおり再登録
- 検証: `service cron status | grep Active` が active (running)、`crontab -l` に2行ある

## CRON-002: cron からの起動で node/corepack が見つからない
- 症状: ~/.claw-kaggle-cron.log に `corepack: command not found` / `node: command not found`
- 原因: cron の PATH は最小構成。スクリプト内の PATH 設定と実際の node 配置がズレた
  (nvm 更新で /home/ikeda/.nvm/versions/node/<ver>/bin が変わった等)
- 復旧: `which node corepack` で現在のパスを確認し、scripts/claw_kaggle_cycle.sh の
  `export PATH=...` 行を実パスに合わせて更新
- 検証: `env -i HOME=$HOME bash scripts/claw_kaggle_cycle.sh daily` が正常にタスクを発行する
