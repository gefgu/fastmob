#!/usr/bin/env bash
# Build the documentation site into ./site. Extra arguments go to `zensical build` (CI passes --strict).
#
# Prerequisites: uv, a Rust toolchain (the project is installed editable, which compiles the extension;
# mkdocstrings and the fastmob-vis charts import it), and Node.js (draws the fastmob-vis charts).
# The first run compiles Rust and takes several minutes; later runs are fast.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v cargo >/dev/null 2>&1 && [ -x "$HOME/.cargo/bin/cargo" ]; then
  export PATH="$HOME/.cargo/bin:$PATH"
fi
command -v cargo >/dev/null 2>&1 || {
  echo "error: Rust is required to build the docs (the docs import the compiled extension). Install it from https://rustup.rs" >&2
  exit 1
}
command -v node >/dev/null 2>&1 || echo "warning: Node.js not found; notebook pages with fastmob-vis charts will fail to build" >&2

uv sync --group docs
uv run --no-sync python scripts/build_notebook_docs.py
exec uv run --no-sync zensical build "$@"
