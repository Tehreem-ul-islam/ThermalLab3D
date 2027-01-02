#!/bin/bash
# Launch the local application on macOS or Linux.
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  for py in python3.12 python3.11 python3.13 python3; do
    if command -v "$py" >/dev/null && "$py" -c 'import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 13)' 2>/dev/null; then
      "$py" -m venv .venv
      break
    fi
  done
fi
if [ ! -x .venv/bin/python ]; then
  echo "Install Python 3.12 or create a .venv before starting EigenFlux."
  exit 1
fi
if ! .venv/bin/python -c 'import tensorflow, scipy, fastapi, uvicorn, numpy' 2>/dev/null; then
  .venv/bin/python -m pip install -r requirements.txt
fi
echo "Open http://127.0.0.1:8000/#deep once the server starts. Press Ctrl+C to stop."
exec .venv/bin/python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
