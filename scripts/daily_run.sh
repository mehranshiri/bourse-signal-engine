#!/bin/zsh
# Daily runner for the trade system: fetch -> backtest -> signals (with persisted live state).
# Any extra arguments are forwarded to the `run` command, for example: scripts/daily_run.sh --skip-fetch
set -euo pipefail

PROJECT_DIR="/Users/mehran/Projects/trade"
cd "$PROJECT_DIR"
mkdir -p logs
source "$PROJECT_DIR/.venv/bin/activate"

python -m trade_system run "$@"
python -m trade_system ledger backup
