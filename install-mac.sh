#!/usr/bin/env bash
# Install local-stt on macOS with Python 3.11. Run once, from this folder:
#   ./install-mac.sh
set -euo pipefail
cd "$(dirname "$0")"

PY="$(command -v python3.11 || command -v python3 || true)"
if [ -z "$PY" ]; then
  echo "Python 3.11 not found. Install it with:  brew install python@3.11" >&2
  exit 1
fi
case "$($PY --version 2>&1)" in
  *" 3.11"*) ;;
  *) echo "Warning: $PY is $($PY --version 2>&1); Python 3.11 is recommended." >&2 ;;
esac

if [ ! -d .venv ]; then
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
mkdir -p models

echo
echo "Installed. Now run these two commands, in two terminals:"
echo "  1) source .venv/bin/activate && .venv/bin/python -m uvicorn app.server:app --host 127.0.0.1 --port 8000"
echo "  2) cd test-project && node server.mjs"
echo "Then open http://localhost:3000  (test page)  or  http://localhost:8000  (built-in demo)."
echo "The first transcription downloads the small model (~480 MB) into ./models."
