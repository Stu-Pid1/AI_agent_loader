#!/bin/bash
# One-time setup (run with: sudo bash setup-once.sh). Re-run after editing ollama-mode.
#  1. Installs ollama-mode as /usr/local/sbin/ollama-mode, owned by root, not writable by you.
#  2. Adds /etc/sudoers.d/ollama-mode so you (the user running sudo) may run ONLY that helper as root without
#     a password. That lets the GUI switch sandbox/local and start/stop Ollama in one click.
# Undo: sudo rm /usr/local/sbin/ollama-mode /etc/sudoers.d/ollama-mode
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "Run with sudo: sudo bash $0"; exit 1; }
USER_NAME="${SUDO_USER:?run this with sudo from your normal account}"
[[ "$USER_NAME" =~ ^[a-z_][a-z0-9_-]*$ ]] || { echo "odd user name: $USER_NAME"; exit 1; }
HERE="$(cd "$(dirname "$0")" && pwd)"

install -o root -g root -m 0755 "$HERE/ollama-mode" /usr/local/sbin/ollama-mode

TMP="$(mktemp)"
echo "$USER_NAME ALL=(root) NOPASSWD: /usr/local/sbin/ollama-mode" > "$TMP"
visudo -cf "$TMP"
install -o root -g root -m 0440 "$TMP" /etc/sudoers.d/ollama-mode
rm -f "$TMP"

echo "Done. Test (no password should be asked):"
sudo -u "$USER_NAME" sudo -n /usr/local/sbin/ollama-mode 2>&1 | head -1 || true
