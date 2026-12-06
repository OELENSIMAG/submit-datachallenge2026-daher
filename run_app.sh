#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -x ".venv-app/bin/streamlit" ]; then
  echo "📦 Création de l'environnement virtuel .venv-app et installation des dépendances..."
  if command -v uv >/dev/null 2>&1; then
    uv venv .venv-app
    uv pip install --python .venv-app/bin/python -r app/requirements-app.txt
  else
    python3 -m venv .venv-app
    .venv-app/bin/pip install --upgrade pip
    .venv-app/bin/pip install -r app/requirements-app.txt
  fi
fi

exec .venv-app/bin/streamlit run app/app_aerohealth.py
