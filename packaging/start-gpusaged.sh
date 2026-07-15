#!/usr/bin/env bash
# Idempotent gpusaged starter — safe to call from cron every 5 minutes.
#
# flock exits silently (status 1) if the daemon is already running, so the
# */5 crontab line doubles as crash recovery without ever double-starting.
# Override GPUSAGED_BIN if your venv lives elsewhere.
set -u

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
GPUSAGED_BIN="${GPUSAGED_BIN:-$PROJECT_DIR/venv/bin/gpusaged}"
STATE_DIR="${GPUSAGE_HOME:-$PROJECT_DIR/var}"
BOOT_LOG="$STATE_DIR/boot.log"

if [ ! -x "$GPUSAGED_BIN" ]; then
    echo "start-gpusaged: $GPUSAGED_BIN not found or not executable" >&2
    exit 2
fi
mkdir -p "$STATE_DIR"

# boot.log only catches crashes that happen before file logging starts;
# keep it from growing without bound.
if [ -f "$BOOT_LOG" ] && [ "$(stat -c%s "$BOOT_LOG" 2>/dev/null || echo 0)" -gt 1048576 ]; then
    mv -f "$BOOT_LOG" "$BOOT_LOG.1"
fi

exec flock -n "$STATE_DIR/start.lock" "$GPUSAGED_BIN" run >>"$BOOT_LOG" 2>&1
