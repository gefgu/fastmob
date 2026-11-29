#!/usr/bin/env bash
# Run Ruff and Clippy lint checks.
#
# Usage:
#   bash scripts/run_lint.sh           # check only
#   bash scripts/run_lint.sh --fix     # apply Ruff fixes/formatting and Clippy fixes
#   bash scripts/run_lint.sh --dead-code   # also report unused Python code (vulture) and Rust dependencies
#                                          # (cargo-machete); report only, never fails the run
#
# Any extra arguments are forwarded directly to `ruff check`.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if [ ! -f ".venv/bin/activate" ]; then
    echo "ERROR: virtual environment not found. Run 'bash scripts/setup_env.sh' first."
    exit 1
fi

source .venv/bin/activate

FIX=0
DEAD_CODE=0
CHECK_ARGS=()
for arg in "$@"; do
    if [ "$arg" = "--fix" ]; then
        FIX=1
    elif [ "$arg" = "--dead-code" ]; then
        DEAD_CODE=1
    else
        CHECK_ARGS+=("$arg")
    fi
done

if [ "$FIX" -eq 1 ]; then
    ruff check --fix fastmob scripts tests "${CHECK_ARGS[@]}"
    ruff format fastmob scripts tests
    cargo clippy --fix --all-targets --all-features --allow-dirty -- -D warnings
else
    ruff check fastmob scripts tests "${CHECK_ARGS[@]}"
    ruff format --check fastmob scripts tests
    cargo clippy --all-targets --all-features -- -D warnings
fi

if [ "$DEAD_CODE" -eq 1 ]; then
    echo
    echo "== Dead-code report (informational) =="
    if command -v vulture >/dev/null 2>&1; then
        # n_jobs is accepted for API compatibility; `arg` is a tracer callback signature.
        vulture fastmob fastmob-vis/fastmob_vis --min-confidence 80 --ignore-names n_jobs,arg || true
    else
        echo "vulture not installed (uv pip install vulture); skipping"
    fi
    if cargo machete --version >/dev/null 2>&1; then
        cargo machete || true
    else
        echo "cargo-machete not installed (cargo install cargo-machete); skipping"
    fi
fi
