#!/usr/bin/env bash
echo "Uninstalling the package..."
./packaging/uninstall.sh --root --yes

echo "Installing the UI package..."
python3 -m venv venv && source venv/bin/activate && pip install -e '.[nvml]'

echo "Copying the config file..."
cp packaging/config.example.toml gpusage.toml

echo "Installing the systemd service..."
mkdir -p ~/.config/systemd/user
cp packaging/gpusaged.user.service ~/.config/systemd/user/gpusaged.service

echo "Pointing the systemd service at this checkout..."
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sed -i "s|^WorkingDirectory=.*|WorkingDirectory=$PROJECT_DIR|" ~/.config/systemd/user/gpusaged.service
sed -i "s|^ExecStart=.*|ExecStart=$PROJECT_DIR/venv/bin/gpusaged run|" ~/.config/systemd/user/gpusaged.service

echo "Enabling the systemd service..."
systemctl --user daemon-reload && systemctl --user enable --now gpusaged.service && loginctl enable-linger "$USER"
