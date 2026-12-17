#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v cargo >/dev/null 2>&1 && [ -x "$HOME/.cargo/bin/cargo" ]; then
  export PATH="$HOME/.cargo/bin:$PATH"
fi
uv sync --group docs
uv run --no-sync python scripts/build_notebook_docs.py
exec uv run --no-sync zensical serve --dev-addr "${DOCS_DEV_ADDR:-127.0.0.1:5178}"
