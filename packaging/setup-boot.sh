#!/usr/bin/env bash
# One-time setup for the daemon account (NO root needed):
#   - makes the checkout traversable so other users' TUIs can read the DB
#   - installs the @reboot + */5 self-heal crontab lines (idempotent)
#   - starts the daemon now
#
# Run as the account that should own the daemon:  bash packaging/setup-boot.sh
set -eu

HERE="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$HERE/.." && pwd)"
START="$HERE/start-gpusaged.sh"
chmod +x "$START"

# Other users need o+x on the path down to the data dir (the data dir and DB
# file permissions themselves are handled by the daemon). Grant traversal from
# home down to the checkout's var/ directory.
VAR="${GPUSAGE_HOME:-$PROJECT_DIR/var}"
p="$VAR"
while [ "$p" != "/" ] && [ "$p" != "$HOME" ]; do
    chmod o+x "$p" 2>/dev/null || true
    p="$(dirname "$p")"
done
chmod o+x "$HOME" 2>/dev/null || true

# Install crontab lines, replacing any previous ones that point at this script.
( crontab -l 2>/dev/null | grep -vF "start-gpusaged.sh" || true
  echo "@reboot $START"
  echo "*/5 * * * * $START"
) | crontab -

"$START" || true  # start immediately; a no-op if already running

DB="${GPUSAGE_DB:-$VAR/usage.db}"
echo "gpusaged installed for $(whoami)."
echo "  database:   $DB"
echo "  daemon log: $VAR/gpusaged.log"
echo "  crontab:    @reboot + */5 self-heal (crontab -l to inspect)"
echo
echo "Other lab members can use the TUI with:"
echo "  export GPUSAGE_DB=$DB      # then run: gpusage"
echo "  # or per-invocation:  gpusage --db $DB"
