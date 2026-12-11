#!/usr/bin/env bash
set -euo pipefail
cd /path/to/research-project
python -c 'import sys; from pathlib import Path; assert Path(sys.prefix).resolve()==Path(".venv").resolve(), "Run source activate_project.sh"'
phase="${1:-check}"
folder="data/brightness_variance_20261118_003541_15831"
case "$phase" in
  check|main|status|collect|recover-first)
    python -u run_brightness_variance_training.py "$phase" --experiment-dir "$folder"
    ;;
  *) printf 'Usage: bash run_brightness_variance_main.sh check|main|status|collect|recover-first\n' >&2; exit 2 ;;
esac
