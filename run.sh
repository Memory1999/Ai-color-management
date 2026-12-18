#!/usr/bin/env bash
# Create .venv, install dependencies, and start 墨衡.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

choose_python() {
  if [[ -n "${PYTHON:-}" ]]; then
    printf '%s\n' "$PYTHON"
    return
  fi
  local candidate version major minor
  for candidate in python3.13 python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      version="$("$candidate" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
      major="${version%%.*}"
      minor="${version#*.}"
      if [[ "$major" -gt 3 || ( "$major" -eq 3 && "$minor" -ge 11 ) ]]; then
        printf '%s\n' "$candidate"
        return
      fi
    fi
  done
  printf '%s\n' python3
}

if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  "$(choose_python)" -m venv "$ROOT/.venv"
fi

if ! "$ROOT/.venv/bin/python" -c "import PySide6, numpy, PIL, pikepdf, psd_tools, Quartz" >/dev/null 2>&1; then
  "$ROOT/.venv/bin/pip" install -r "$ROOT/requirements.txt"
fi
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$ROOT/.venv/bin/python" -m moheng
