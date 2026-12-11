#!/usr/bin/env bash
set -euo pipefail
cd /path/to/research-project
python -c 'import sys; from pathlib import Path; assert Path(sys.prefix).resolve()==Path(".venv").resolve(), "Run source activate_project.sh"'
mkdir -p outputs logs
phase="${1:-check}"
case "$phase" in
  prepare)
    tag="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
    folder="data/brightness_variance_${tag}"
    python -u brightness_variance_pilot.py prepare --experiment-dir "$folder" 2>&1 | tee "logs/brightness_variance_prepare_${tag}.log"
    printf '%s\n' "$folder" > outputs/latest_brightness_variance.txt
    printf 'VARIANCE_DIR=%s\n' "$folder"
    ;;
  check|smoke|collect)
    folder="$(cat outputs/latest_brightness_variance.txt)"
    python -u brightness_variance_pilot.py "$phase" --experiment-dir "$folder"
    ;;
  *) printf 'Usage: bash run_brightness_variance_pilot.sh prepare|check|smoke|collect\n' >&2; exit 2 ;;
esac
