#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
mkdir -p logs
LOG="logs/tracker_$(date +%Y%m%d_%H%M%S).log"
echo "Starting Tracker at $(date -Is)" | tee -a "$LOG"
streamlit run app.py 2>&1 | tee -a "$LOG"
