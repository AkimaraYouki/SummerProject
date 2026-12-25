#!/usr/bin/env bash
set -euo pipefail
HUD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
unset PYTHONHOME PYTHONPATH LD_LIBRARY_PATH
export PATH="$HOME/bin:/usr/local/bin:/usr/bin:/bin"
mkdir -p "$HOME/odm_out/gui"
exec /usr/bin/python3 "$HUD_ROOT/tools/duck_gui.py" "$@" >> "$HOME/odm_out/gui/hud.log" 2>&1
