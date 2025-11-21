#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="$PROJECT_ROOT/reports/data"

echo "Latency-Aware Edge Orchestration demo"
echo "Project root: $PROJECT_ROOT"
echo "---"

if ! command -v python >/dev/null 2>&1; then
  echo "Python not found in PATH. Please install Python 3.11+." >&2
  exit 1
fi

if ! python -c "import streamlit" >/dev/null 2>&1; then
  echo "Installing Python dependencies..."
  pip install -r "$PROJECT_ROOT/requirements.txt"
fi

mkdir -p "$DATA_DIR"

echo "[1/3] Running heuristic baselines (round robin, latency greedy)..."
python "$PROJECT_ROOT/experiments/run_baselines.py" --output-dir "$DATA_DIR"

if [ ! -f "$DATA_DIR/rl_runs/final_model.zip" ]; then
  echo "[2/3] Training RL policy with PPO (feel free to Ctrl+C to skip)..."
  python "$PROJECT_ROOT/experiments/train_rl.py" --log-dir "$DATA_DIR/rl_runs" --timesteps 100000
else
  echo "[2/3] Found existing RL model at $DATA_DIR/rl_runs/final_model.zip"
fi

echo "[3/3] Launching Streamlit dashboard..."
streamlit run "$PROJECT_ROOT/dashboard/app.py"

