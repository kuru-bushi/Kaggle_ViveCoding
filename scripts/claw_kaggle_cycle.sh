#!/usr/bin/env bash
# claw-empire 経由で Kaggle 自動サイクルのタスクを発行する (cron から起動)
#
# usage: claw_kaggle_cycle.sh weekly|daily
#   weekly: 週次計画タスクをカグラー(Kaggler)に発行 (月曜 09:03 想定)
#   daily : 回収→submit判定→次のpush のタスクを発行 (毎日 10:07 想定)
#
# claw-empire サーバーが落ちていれば自動起動する。
# 設計とポリシーは Kaggle_ViveCoding/CLAUDE.md §4-1b を参照。
set -euo pipefail

MODE="${1:?usage: claw_kaggle_cycle.sh weekly|daily}"
export PATH="$HOME/.local/share/pnpm/bin:$HOME/.nvm/versions/node/v20.20.2/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"

API="http://127.0.0.1:8790"
CLAW_DIR="/mnt/c/Users/USER/Desktop/task/claw-empire"
PROJECT_ID="a9b2f3d1-b115-4946-8aad-9e90572c2c17"   # Kaggle_ViveCoding
AGENT_ID="8ea59f1b-b2da-4ec4-8ec7-b0f17afccfc1"     # Kaggler (カグラー)
COOKIES="$(mktemp)"
trap 'rm -f "$COOKIES"' EXIT

log() { echo "[$(date '+%F %T')] [$MODE] $*"; }

# --- 1) サーバーが落ちていたら起動 ---------------------------------------
# 常駐は systemd ユーザーサービス(claw-empire.service)が正。ここは保険。
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
if ! curl -sf -m 5 "$API/healthz" >/dev/null 2>&1; then
  log "claw-empire down — starting via systemd..."
  systemctl --user start claw-empire 2>/dev/null || {
    log "systemd start failed — falling back to raw pnpm"
    mkdir -p "$HOME/.claw-empire-logs"
    (cd "$CLAW_DIR" && nohup env CHOKIDAR_USEPOLLING=1 CHOKIDAR_INTERVAL=2000 \
      corepack pnpm dev:local >> "$HOME/.claw-empire-logs/dev.log" 2>&1 &)
  }
  for _ in $(seq 1 60); do
    curl -sf -m 3 "$API/healthz" >/dev/null 2>&1 && break
    sleep 3
  done
fi
curl -sf -m 5 "$API/healthz" >/dev/null 2>&1 || { log "ERROR: server failed to start"; exit 1; }

# --- 2) 認証 (loopback セッション + CSRF) ---------------------------------
CSRF="$(curl -s -c "$COOKIES" "$API/api/auth/session" \
  | python3 -c "import sys,json;print(json.load(sys.stdin)['csrf_token'])")"

# --- 3) タスク本文 ----------------------------------------------------------
TODAY="$(date +%F)"
if [[ "$MODE" == "weekly" ]]; then
  TITLE="【週次計画】Kaggle実験計画 $TODAY"
  DESC="$(cat <<'EOF'
これは claw-empire の自動タスク(週次計画)です。対話的なユーザー確認はできないため、CLAUDE.md §4-1b「自動運転サイクルの授権」のポリシーに従うこと。

手順:
1. task_board.md、report/、data/tmp/runs/ の最新結果を確認する
2. 先週分の週次レポートを作成する: report/templates/weekly_report_template.md をコピーして report/weekly/<今日の日付>.md を作り、テンプレート冒頭の記入ルール(結論先出し・1文1情報・表7列以内・追記禁止・略語は用語表に登録)を厳守して記入する
3. knowledge/ の教訓を踏まえ、今週の実験候補を優先度順に最大3件選定する(週次レポートの「来週の計画」と同内容にする)
4. task_board.md に「## 週次計画 <今日の日付>」セクションを追記し、各実験について kernel ディレクトリ名・仮説・期待効果・実施状況(未実施)を表で記録する
5. 実験の kernel ディレクトリ(kaggle/NN_*)が未作成なら、既存実験をテンプレートに kernel-metadata.json (NvidiaTeslaT4) とスクリプトの作成まで行う

注意: Python 実行は必ず ~/.local/bin/uv run 経由。このタスクでは push/submit は行わない。

ループ運用: 開始時に loop/state.md を読むこと。終了時に loop/state.md の「記録」に1行追記する。エラーで続行不能な場合は loop/runbook.md をエラーメッセージで grep して復旧を1回試行し、失敗したら loop/state.md の「停止理由」に記録して現在フェーズを error-stopped に更新して終了すること。
EOF
)"
else
  TITLE="【日次実行】Kaggle push/submitサイクル $TODAY"
  DESC="$(cat <<'EOF'
これは claw-empire の自動タスク(日次実行)です。対話的なユーザー確認はできないため、CLAUDE.md §4-1b「自動運転サイクルの授権」のポリシーに従うこと。

手順:
1. 回収: task_board.md の週次計画で「push済み・未回収」の実験があれば `~/.local/bin/uv run python scripts/kaggle_run.py kaggle/<dir> --status` で状態確認し、complete なら `--output` で回収して結果(スコア・所要時間・エラー有無)を task_board.md に記録する
2. submit 判定: 回収済み結果のうち CLAUDE.md §4-2/§5 の基準を満たす本命が1本あり、かつ自主1日1回枠(data/tmp/last_submission.txt が24時間以上前)が空いている場合のみ、submission.csv をプロジェクトルートにコピーして `~/.local/bin/uv run python scripts/submit.py --message "<実験名>"` で提出し、LB スコアを report/ と task_board.md に記録する。迷ったら submit しない(翌日に持ち越す)
3. push: 週次計画に未実施の実験が残っていれば次の1件を準備し、kernel-metadata.json が NvidiaTeslaT4 であることを確認のうえ `~/.local/bin/uv run python scripts/kaggle_run.py kaggle/<dir> --no-wait` で push し、task_board.md の実施状況を「push済み」に更新する

注意: GPU は NvidiaTeslaT4 固定。1回のタスクで push は最大1件。カーネルの実行完了は待たない(--no-wait。回収は翌日のタスクが行う)。Python 実行は必ず ~/.local/bin/uv run 経由。

ループ運用: 開始時に loop/state.md を読むこと。終了時に loop/state.md の「記録」に1行追記する。エラーで続行不能な場合は loop/runbook.md をエラーメッセージで grep して復旧を1回試行し、失敗したら loop/state.md の「停止理由」に記録して現在フェーズを error-stopped に更新して終了すること。
EOF
)"
fi

# --- 3.5) 冪等ガード ---------------------------------------------------------
# 当日分の同名タスクが既にあればスキップ。
# systemd タイマーの取りこぼし補完(Persistent)や二重トリガで重複発行しないための保険。
DUP="$(curl -s -b "$COOKIES" "$API/api/tasks" \
  | TITLE="$TITLE" python3 -c "import sys,json,os;print(sum(1 for t in json.load(sys.stdin).get('tasks',[]) if t.get('title')==os.environ['TITLE']))" 2>/dev/null || echo 0)"
if [[ "${DUP:-0}" != "0" ]]; then
  log "already issued today — skip (title='$TITLE', existing=$DUP)"
  exit 0
fi

# --- 4) タスク作成 → 割り当て → 実行 ---------------------------------------
export TITLE DESC PROJECT_ID
BODY="$(python3 -c "import json,os;print(json.dumps({'title':os.environ['TITLE'],'description':os.environ['DESC'],'project_id':os.environ['PROJECT_ID']}))")"

CREATE_RES="$(curl -s -b "$COOKIES" -X POST "$API/api/tasks" \
  -H "Content-Type: application/json" -H "x-csrf-token: $CSRF" --data "$BODY")"
TASK_ID="$(echo "$CREATE_RES" | python3 -c "import sys,json;d=json.load(sys.stdin);print(d.get('task',d).get('id',''))" 2>/dev/null || true)"
if [[ -z "$TASK_ID" ]]; then
  log "ERROR: task create failed: $CREATE_RES"
  exit 1
fi
log "task created: $TASK_ID ($TITLE)"

ASSIGN_RES="$(curl -s -b "$COOKIES" -X POST "$API/api/tasks/$TASK_ID/assign" \
  -H "Content-Type: application/json" -H "x-csrf-token: $CSRF" \
  --data "{\"agent_id\":\"$AGENT_ID\"}")"
log "assign: $(echo "$ASSIGN_RES" | head -c 200)"

RUN_RES="$(curl -s -b "$COOKIES" -X POST "$API/api/tasks/$TASK_ID/run" \
  -H "Content-Type: application/json" -H "x-csrf-token: $CSRF" --data '{}')"
log "run: $(echo "$RUN_RES" | head -c 300)"
