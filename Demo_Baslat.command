#!/bin/bash
# MoireLab canlı demo: çift tıklayınca tarayıcıda açılır (macOS). Kapatmak için bu pencerede Ctrl+C.
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
"$PY" app.py "$@"
