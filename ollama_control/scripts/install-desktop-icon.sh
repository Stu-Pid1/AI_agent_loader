#!/bin/bash
# Creates a desktop launcher for standalone Ollama Control pointing at this checkout.
# Usage: bash install-desktop-icon.sh [target-folder]   (default: ~/Desktop)
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="${1:-$HOME/Desktop}"
mkdir -p "$DEST"
F="$DEST/ollama-control.desktop"
# First line lets it also work when run as a program (Files "Run as a Program", ./file):
# it hands the file to GNOME's launcher. Launchers ignore it as a comment.
cat > "$F" <<DESK
#!/usr/bin/env -S gio launch
[Desktop Entry]
Type=Application
Name=Ollama Control
Comment=Start/stop Ollama, switch sandboxed/local, GPUs, models, agent chat
Exec=$HERE/launch.sh
Icon=utilities-terminal
Terminal=false
Categories=Development;
Actions=restart;

[Desktop Action restart]
Name=Restart (same as opening it)
Exec=$HERE/launch.sh restart
DESK
chmod +x "$F"
gio set "$F" metadata::trusted true 2>/dev/null || true
echo "Created $F"
