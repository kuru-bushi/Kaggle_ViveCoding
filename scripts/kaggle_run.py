"""Kaggle kernels push → status 監視 → output 取得の自動化.

使い方 (プロジェクトルートから):
    uv run python scripts/kaggle_run.py kaggle/04_R1_qwen_long              # push + 完了待ち + output 取得
    uv run python scripts/kaggle_run.py kaggle/a kaggle/b                   # 複数を並列 push して全完了を待つ
    uv run python scripts/kaggle_run.py kaggle/a --no-wait                  # push のみ（監視しない）
    uv run python scripts/kaggle_run.py kaggle/a --status                   # 状態確認のみ
    uv run python scripts/kaggle_run.py kaggle/a --output                   # output 取得のみ

output は data/tmp/runs/<kernel_dir名>/ に保存され、ログ末尾とエラー行を要約表示する。
See knowledge/15_kaggle_push_automation.md for full docs.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_BASE = ROOT / "data" / "tmp" / "runs"
POLL_SECONDS = 60
TIMEOUT_HOURS = 12.0

ERROR_PATTERNS = re.compile(
    r"Traceback|Error|Exception|CUDA out of memory|Killed|FAILED|ModuleNotFoundError",
    re.IGNORECASE,
)


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def _kernel_id(kernel_dir: Path) -> str:
    meta = kernel_dir / "kernel-metadata.json"
    if not meta.exists():
        print(f"ERROR: {meta} not found", file=sys.stderr)
        sys.exit(2)
    return json.loads(meta.read_text())["id"]


def push(kernel_dir: Path) -> str:
    kid = _kernel_id(kernel_dir)
    print(f"[push] {kernel_dir.name} -> {kid}")
    r = _run(["kaggle", "kernels", "push", "-p", str(kernel_dir)])
    print(r.stdout, end="")
    if r.returncode != 0 or "error" in r.stdout.lower():
        print(r.stderr, file=sys.stderr)
        print(f"ERROR: push failed for {kernel_dir.name}", file=sys.stderr)
        sys.exit(3)
    return kid


def status(kid: str) -> str:
    """状態を小文字で返す (complete / running / error / queued など).

    CLI により 'complete' と 'KernelWorkerStatus.COMPLETE' の両形式があるため正規化する。
    """
    r = _run(["kaggle", "kernels", "status", kid])
    out = r.stdout.strip()
    m = re.search(r'"([\w.]+)"', out)
    if not m:
        return out
    return m.group(1).split(".")[-1].lower()


def fetch_output(kid: str, kernel_dir: Path) -> Path:
    dest = OUTPUT_BASE / kernel_dir.name
    dest.mkdir(parents=True, exist_ok=True)
    r = _run(["kaggle", "kernels", "output", kid, "-p", str(dest)])
    print(r.stdout, end="")
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
    return dest


def summarize_log(dest: Path) -> None:
    logs = sorted(dest.glob("*.log"))
    if not logs:
        return
    text = logs[-1].read_text(errors="replace")
    # Kaggle の .log は JSON 配列形式の場合がある
    try:
        entries = json.loads(text)
        lines = [e.get("data", "") for e in entries]
    except (json.JSONDecodeError, AttributeError):
        lines = text.splitlines()
    errors = [l.rstrip() for l in lines if ERROR_PATTERNS.search(l)]
    print(f"--- log tail ({logs[-1].name}) ---")
    for l in lines[-15:]:
        print(l.rstrip())
    if errors:
        print(f"--- {len(errors)} error-like lines ---")
        for l in errors[:20]:
            print(l)


def wait_all(kids: dict[str, Path], poll: int, timeout_h: float) -> dict[str, str]:
    deadline = time.monotonic() + timeout_h * 3600
    final: dict[str, str] = {}
    while kids:
        for kid in list(kids):
            st = status(kid)
            print(f"[{time.strftime('%H:%M:%S')}] {kid}: {st}")
            if st in ("complete", "error", "cancelacknowledged"):
                final[kid] = st
                dest = fetch_output(kid, kids.pop(kid))
                print(f"[output] -> {dest}")
                summarize_log(dest)
        if not kids:
            break
        if time.monotonic() > deadline:
            for kid in kids:
                final[kid] = "timeout"
            print(f"ERROR: timeout after {timeout_h}h; still running: {list(kids)}", file=sys.stderr)
            break
        time.sleep(poll)
    return final


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", nargs="+", help="kernel dir(s) containing kernel-metadata.json")
    p.add_argument("--no-wait", action="store_true", help="push only, do not poll")
    p.add_argument("--status", action="store_true", help="show status only")
    p.add_argument("--output", action="store_true", help="fetch output only")
    p.add_argument("--poll", type=int, default=POLL_SECONDS, help="poll interval sec")
    p.add_argument("--timeout", type=float, default=TIMEOUT_HOURS, help="wait timeout hours")
    args = p.parse_args()

    dirs = [Path(d).resolve() for d in args.dirs]
    for d in dirs:
        if not d.is_dir():
            print(f"ERROR: {d} is not a directory", file=sys.stderr)
            sys.exit(2)

    if args.status:
        for d in dirs:
            print(f"{d.name}: {status(_kernel_id(d))}")
        return
    if args.output:
        for d in dirs:
            dest = fetch_output(_kernel_id(d), d)
            print(f"[output] -> {dest}")
            summarize_log(dest)
        return

    kids = {push(d): d for d in dirs}
    if args.no_wait:
        print("pushed (no-wait). Check later with: kaggle_run.py <dir> --status")
        return

    final = wait_all(kids, args.poll, args.timeout)
    print("=== summary ===")
    for kid, st in final.items():
        print(f"{kid}: {st}")
    if any(st != "complete" for st in final.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
