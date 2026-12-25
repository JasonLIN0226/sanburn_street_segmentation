#!/bin/zsh
# User-initiated local demo. Never submit paid jobs from this launcher.
set -eu
cd "$(dirname "$0")"
umask 077
export STREETOPS_LIVE=0
export STREETOPS_HOST=127.0.0.1
unset OPENAI_API_KEY STREETOPS_KEY_FILE STREETOPS_OTLP STREETOPS_USERS_FILE STREETOPS_DATA
if [[ ! -x .venv/bin/streetops ]]; then
  export PATH="/opt/anaconda3/bin:$HOME/.local/bin:/opt/homebrew/bin:$PATH"
  if ! command -v uv >/dev/null; then
    print "Install uv, then run uv sync --frozen from this folder."
    exit 1
  fi
  uv sync --frozen --no-dev --python 3.12
fi
# Launch from this checkout even if macOS marked the editable .pth file as hidden.
print "Starting StreetOps offline. The first launch can take a minute."
export PYTHONPATH="$PWD"
exec .venv/bin/python scripts/open_workspace.py
