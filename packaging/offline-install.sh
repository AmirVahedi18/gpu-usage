#!/usr/bin/env bash
# Run this on the AIR-GAPPED server, from the checkout root, after copying the
# wheelhouse/ directory (produced by packaging/fetch-wheels.sh) next to it.
# Creates the venv and installs gpusage entirely from local wheels — no network.
#
#   bash packaging/offline-install.sh [WHEELHOUSE_DIR]   # default ./wheelhouse
set -eu

HERE="$(cd "$(dirname "$0")/.." && pwd)"
WHEELS="${1:-$HERE/wheelhouse}"

if [ ! -d "$WHEELS" ]; then
    echo "wheelhouse not found: $WHEELS" >&2
    echo "Run packaging/fetch-wheels.sh on a connected machine and copy it here." >&2
    exit 2
fi

python3 -m venv "$HERE/venv"
# --no-index: never touch PyPI. --find-links: resolve everything from the wheels.
# The venv-in-checkout layout means artifacts still land in <checkout>/var.
"$HERE/venv/bin/pip" install --no-index --find-links="$WHEELS" "$HERE"'[nvml]'

echo
echo "Installed. Activate with:  source $HERE/venv/bin/activate"
echo "Then run:  gpusaged run   (daemon)   and   gpusage   (interface)"
