#!/usr/bin/env bash
# Uruchamia notebook projektu (macOS, Linux):
# tworzy środowisko .venv, jeśli go brak, instaluje zależności i startuje Jupyter.
set -euo pipefail

cd "$(dirname "$0")/.."

if command -v python3 >/dev/null 2>&1; then
  PY=python3
elif command -v python >/dev/null 2>&1; then
  PY=python
else
  echo "Brak Pythona. Zainstaluj Python 3.9 lub nowszy." >&2
  exit 1
fi

if [ ! -d .venv ]; then
  echo "Tworzę środowisko wirtualne (.venv)..."
  "$PY" -m venv .venv
fi

echo "Instaluję zależności (pierwsze uruchomienie może potrwać)..."
.venv/bin/python -m pip install -q -r requirements.txt

echo "Uruchamiam notebook..."
exec .venv/bin/python -m notebook notebooks/projekt_yolo.ipynb
