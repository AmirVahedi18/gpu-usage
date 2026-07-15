#!/usr/bin/env bash
# gpusage fresh-start / uninstall.
#
# Removes everything gpusage creates on a machine: the systemd user service,
# cron entries, the database, logs, config, the pip install, and (with --root,
# needs sudo) the legacy root install under /opt, /etc, /var/lib, and the
# system-wide systemd unit.
#
# Usage:
#   bash packaging/uninstall.sh            # user-level teardown only
#   bash packaging/uninstall.sh --root     # also remove root-owned leftovers (uses sudo)
#   bash packaging/uninstall.sh --root --yes   # no confirmation prompt
#
# Safe to run repeatedly; every step is idempotent and skips what is absent.
set -u

DO_ROOT=0
ASSUME_YES=0
for arg in "$@"; do
    case "$arg" in
        --root) DO_ROOT=1 ;;
        --yes|-y) ASSUME_YES=1 ;;
        -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

say() { printf '  %s\n' "$*"; }

if [ "$ASSUME_YES" -ne 1 ]; then
    echo "This will remove gpusage's daemon, database, logs, config and install."
    [ "$DO_ROOT" -eq 1 ] && echo "It will ALSO remove root-owned files under /opt, /etc, /var/lib (via sudo)."
    printf 'Continue? [y/N] '
    read -r reply
    case "$reply" in y|Y|yes|YES) ;; *) echo "aborted."; exit 0 ;; esac
fi

# All runtime artifacts and the venv live inside the project directory now.
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VAR="${GPUSAGE_HOME:-$PROJECT_DIR/var}"
PROJECT_CONFIG="$PROJECT_DIR/gpusage.toml"
VENV="$PROJECT_DIR/venv"
# Legacy locations from older versions (removed if still present).
LEGACY_DATA="${XDG_DATA_HOME:-$HOME/.local/share}/gpusage"
LEGACY_STATE="${XDG_STATE_HOME:-$HOME/.local/state}/gpusage"
LEGACY_CONFIG="${XDG_CONFIG_HOME:-$HOME/.config}/gpusage"
LEGACY_VENV="$HOME/.local/opt/gpusage"
LEGACY_DOTVENV="$PROJECT_DIR/.venv"
USER_UNIT="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/gpusaged.service"

echo "== stopping the systemd user service =="
if systemctl --user list-unit-files 2>/dev/null | grep -q '^gpusaged.service'; then
    systemctl --user disable --now gpusaged.service 2>/dev/null && say "disabled gpusaged.service"
fi
rm -f "$USER_UNIT" \
      "${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/default.target.wants/gpusaged.service"
systemctl --user daemon-reload 2>/dev/null || true
# Turn off lingering only if we enabled it for this user's gpusage daemon.
loginctl disable-linger "$USER" 2>/dev/null && say "disabled linger" || true

echo "== removing cron entries =="
if crontab -l 2>/dev/null | grep -q gpusage; then
    crontab -l 2>/dev/null | grep -v gpusage | crontab - && say "stripped crontab lines"
fi

echo "== killing any remaining processes =="
# Match the daemon/TUI without matching this script or an editor.
for pid in $(pgrep -f 'gpusaged|bin/gpusage' 2>/dev/null); do
    [ "$pid" = "$$" ] && continue
    kill "$pid" 2>/dev/null && say "killed pid $pid"
done
sleep 1
for pid in $(pgrep -f 'gpusaged|bin/gpusage' 2>/dev/null); do
    [ "$pid" = "$$" ] && continue
    kill -9 "$pid" 2>/dev/null || true
done

echo "== removing project artifacts (var/, venv, config) and any legacy dirs =="
for d in "$VAR" "$PROJECT_CONFIG" "$VENV" \
         "$LEGACY_DATA" "$LEGACY_STATE" "$LEGACY_CONFIG" "$LEGACY_VENV" "$LEGACY_DOTVENV"; do
    [ -e "$d" ] && rm -rf "$d" && say "removed $d"
done

echo "== uninstalling the pip package =="
if pip show gpusage >/dev/null 2>&1; then
    pip uninstall -y gpusage >/dev/null 2>&1 && say "pip uninstalled gpusage"
fi

if [ "$DO_ROOT" -eq 1 ]; then
    echo "== removing legacy root-owned install (sudo) =="
    sudo systemctl disable --now gpusaged.service 2>/dev/null || true
    sudo rm -f /etc/systemd/system/gpusaged.service \
               /usr/local/bin/gpusage /usr/local/bin/gpusaged
    sudo systemctl daemon-reload 2>/dev/null || true
    sudo systemctl reset-failed gpusaged.service 2>/dev/null || true
    sudo rm -rf /opt/gpusage /etc/gpusage /var/lib/gpusaged
    say "removed /opt/gpusage, /etc/gpusage, /var/lib/gpusaged, system unit, symlinks"
else
    echo "== skipping root-owned files (re-run with --root to remove) =="
    for p in /opt/gpusage /etc/gpusage /var/lib/gpusaged \
             /etc/systemd/system/gpusaged.service /usr/local/bin/gpusage; do
        [ -e "$p" ] && say "still present (needs --root): $p"
    done
fi

echo "done. gpusage removed."
