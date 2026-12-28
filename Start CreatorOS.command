#!/bin/zsh
# One-click launcher for CreatorOS Local Studio (double-click in Finder or run from terminal)
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

# Open browser shortly after server starts
(sleep 1.2 && open "http://127.0.0.1:7860") &

exec "$DIR/.venv-core/bin/python" -m creatoros.studio_app
