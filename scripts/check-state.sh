#!/bin/bash
# loop/state.md の整合性チェック(ループエンジニアリングの state 層)
set -u
cd "$(dirname "$0")/.." || exit 1
STATE_FILE="loop/state.md"
fail() { echo "check-state: NG - $1"; exit 1; }

[ -f "$STATE_FILE" ] || fail "loop/state.md が存在しない"
grep -q "^## 現在フェーズ" "$STATE_FILE" || fail "「## 現在フェーズ」節がない"
grep -q "^## 次のアクション" "$STATE_FILE" || fail "「## 次のアクション」節がない"
grep -q "^## 停止理由" "$STATE_FILE" || fail "「## 停止理由」節がない"

PHASE=$(awk '/^## 現在フェーズ/{found=1; next} found && NF {print; exit}' "$STATE_FILE")
echo "$PHASE" | grep -Eq "harness-setup|operating|paused|error-stopped|done" \
  || fail "現在フェーズの値が不正: ${PHASE}"

# error-stopped なのに停止理由が空(プレースホルダのみ)なら NG
if echo "$PHASE" | grep -q "error-stopped"; then
  REASON=$(awk '/^## 停止理由/{found=1; next} found && /^## /{exit} found && NF {print}' "$STATE_FILE")
  echo "$REASON" | grep -vq "^(なし)$" || fail "error-stopped なのに停止理由が未記入"
fi

echo "check-state: OK (${PHASE})"
