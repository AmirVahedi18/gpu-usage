#!/usr/bin/env bash
# One-time upgrade of an existing gpusage database to the compact storage
# format (schema v2). Run it as the daemon account, from the checkout, after
# pulling the new code:
#
#   bash packaging/migrate.sh            # asks for confirmation
#   bash packaging/migrate.sh --yes      # no prompt
#
# What it does:
#   1. stops the daemon (systemd user service, or a cron-started process)
#   2. runs `gpusaged migrate`, which
#        - deletes the old uncompressed daily backups (var/backup/usage-*.db)
#        - writes ONE compressed copy of the current database
#          (var/backup/pre-v2-<date>.db.gz)
#        - builds per-job totals from the raw samples still on disk, keeps
#          only raw_retention_days of raw samples, and compacts the file
#   3. starts the daemon again
#
# Extra flags are passed to `gpusaged migrate`: --keep-old-backups keeps the old
# daily backups, --no-backup skips the pre-migration copy.
#
# The daemon also upgrades the database by itself when it starts on new code;
# this script adds the backup, the cleanup of old backups, and the report.
set -eu

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
GPUSAGED_BIN="${GPUSAGED_BIN:-$PROJECT_DIR/venv/bin/gpusaged}"
if [ ! -x "$GPUSAGED_BIN" ]; then
    echo "migrate: $GPUSAGED_BIN not found or not executable (set GPUSAGED_BIN)" >&2
    exit 2
fi

restart=""
if systemctl --user is-active --quiet gpusaged.service 2>/dev/null; then
    echo "== stopping the systemd user service =="
    systemctl --user stop gpusaged.service
    restart="systemd"
elif pgrep -u "$(id -u)" -f 'gpusaged run' >/dev/null 2>&1; then
    echo "== stopping the running daemon =="
    pkill -TERM -u "$(id -u)" -f 'gpusaged run' || true
    for _ in $(seq 1 30); do
        pgrep -u "$(id -u)" -f 'gpusaged run' >/dev/null 2>&1 || break
        sleep 1
    done
    # A cron */5 line may try to restart it meanwhile; the daemon lock held by
    # `gpusaged migrate` makes those attempts exit immediately.
    if crontab -l 2>/dev/null | grep -qF start-gpusaged.sh; then
        restart="cron"
    else
        restart="manual"
    fi
fi

echo "== migrating =="
status=0
"$GPUSAGED_BIN" migrate "$@" || status=$?

if [ "$status" -ne 0 ]; then
    # Deliberately NOT restarting: new code upgrades the database on startup,
    # which would skip the backup you may have just declined or failed to make.
    echo >&2
    echo "migration did not complete (exit $status); the daemon was left stopped." >&2
    echo "Fix the problem and re-run this script. Starting the daemon instead makes it" >&2
    echo "upgrade the database itself (without the pre-migration backup)." >&2
    [ "$restart" = "cron" ] && echo "Note: the */5 cron line will restart it within 5 minutes." >&2
    exit "$status"
fi

case "$restart" in
    systemd)
        echo "== starting the systemd user service =="
        systemctl --user start gpusaged.service ;;
    cron)
        echo "== starting the daemon =="
        nohup "$PROJECT_DIR/packaging/start-gpusaged.sh" >/dev/null 2>&1 & ;;
    manual)
        echo "note: the daemon was started by hand; start it again with: $GPUSAGED_BIN run" ;;
esac
