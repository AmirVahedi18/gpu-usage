#!/usr/bin/env bash
echo "Uninstalling the package..."
./packaging/uninstall.sh --root --yes
echo "Installing the package..."
python3 -m venv venv && source venv/bin/activate && pip install -e '.[nvml]'
echo "Installing the systemd service..."
mkdir -p ~/.config/systemd/user
cp packaging/gpusaged.user.service ~/.config/systemd/user/gpusaged.service
systemctl --user daemon-reload && systemctl --user enable --now gpusaged.service && loginctl enable-linger "$USER"
