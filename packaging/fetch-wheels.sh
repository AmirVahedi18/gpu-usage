#!/usr/bin/env bash
# Run this on an INTERNET-CONNECTED machine, from the checkout root, to collect
# every dependency wheel into ./wheelhouse. Copy the whole folder to the
# air-gapped server, then install with packaging/offline-install.sh (or the
# manual command in the README's "Offline / air-gapped install" section).
#
#   bash packaging/fetch-wheels.sh [DEST_DIR]   # default DEST_DIR=wheelhouse
#
# The runtime deps are pure-Python (py3-none-any), so this machine does NOT need
# to match the server's OS/architecture — any Python 3.11+ works.
set -eu

HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$HERE/wheelhouse}"
mkdir -p "$DEST"

# The project's runtime deps (via the .[nvml] extra) plus the build backend
# (setuptools/wheel) so the server can build this project's wheel offline too.
# tomli is listed explicitly: it is only a dependency on Python 3.10 (a tomllib
# backport), and pip evaluates that marker against THIS machine — so if this
# machine is 3.11+, pip would skip it and a 3.10 server could not install.
python3 -m pip download --dest "$DEST" "$HERE"'[nvml]' setuptools wheel tomli

echo
echo "Collected $(ls "$DEST"/*.whl "$DEST"/*.tar.gz 2>/dev/null | wc -l) files in $DEST"
echo "Copy the whole '$DEST' directory to the offline server, next to the checkout."
