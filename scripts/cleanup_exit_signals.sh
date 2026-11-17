#!/usr/bin/env bash
# Kill background screen/exit-signals jobs and archive logs
set -euo pipefail

echo "Killing long-running exit/screen processes..."
pkill -f "scripts/exit_signals_raw.py" || true
pkill -f "altseason/screen.py --symbols-csv" || true
pkill -f "altseason/screen.py --symbols" || true

mkdir -p Results/archive
ts=$(date +%s)
if [ -f Results/exit_signals_raw.log ]; then
  mv Results/exit_signals_raw.log Results/archive/exit_signals_raw_${ts}.log || true
  echo "Archived Results/exit_signals_raw.log -> Results/archive/exit_signals_raw_${ts}.log"
fi
if [ -f Results/phase1_exit_signals_run.log ]; then
  mv Results/phase1_exit_signals_run.log Results/archive/phase1_exit_signals_run_${ts}.log || true
  echo "Archived Results/phase1_exit_signals_run.log -> Results/archive/phase1_exit_signals_run_${ts}.log"
fi

echo "Cleanup complete. Check Results/ and Results/archive/ for logs."
