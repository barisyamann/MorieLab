#!/bin/bash
# MoireLab live demo: double-click to open it in the browser (macOS). Press Ctrl+C in this window to stop it.
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
"$PY" app.py "$@"
