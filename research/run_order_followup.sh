#!/usr/bin/env bash
set -euo pipefail
cd /path/to/research-project
python -c 'import sys; from pathlib import Path; assert Path(sys.prefix).resolve()==Path(".venv").resolve(), "Run source activate_project.sh"'
phase="${1:-check}"
parent="${2:-data/brightness_order_20261110_153533_961}"
mkdir -p outputs logs
case "$phase" in
  check)
    python check_order_followup.py
    python diagnose_order_failures.py --experiment-dir "$parent" --check-only
    ;;
  diagnose)
    python diagnose_order_failures.py --experiment-dir "$parent" --check-only
    tag="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
    python -u diagnose_order_failures.py --experiment-dir "$parent" --output-dir "outputs/order_diagnostic12_${tag}" 2>&1 | tee "logs/order_diagnostic12_${tag}.log"
    ;;
  prepare-mixed)
    python - "$parent" <<'PY'
import json,sys
from pathlib import Path
from build_brightness_order_datasets import sha256_file
folder=Path(Path('outputs/latest_order_diagnostic12.txt').read_text().strip())
m=json.loads((folder/'manifest.json').read_text())
assert m['status']=='completed' and m['completed_episodes']==12,'Complete diagnostic first'
assert m['training_manifest_sha256']==sha256_file(Path(sys.argv[1])/'manifest.json')
PY
    tag="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
    folder="data/brightness_mixed_${tag}"
    python -u build_mixed_direction_dataset.py --parent-dir "$parent" --output-dir "$folder" 2>&1 | tee "logs/brightness_mixed_build_${tag}.log"
    printf '%s\n' "$folder" > outputs/latest_mixed_direction.txt
    ;;
  mixed-smoke|mixed-seed1|mixed-seed2|mixed-seed3)
    mixed="$(cat outputs/latest_mixed_direction.txt)"
    if [ "$phase" = mixed-smoke ]; then
      python -u run_mixed_direction_training.py --experiment-dir "$mixed" --phase smoke
    else
      seed="${phase#mixed-seed}"
      python -u run_mixed_direction_training.py --experiment-dir "$mixed" --phase main --seed "$seed"
    fi
    ;;
  collect-mixed)
    mixed="$(cat outputs/latest_mixed_direction.txt)"
    python collect_mixed_direction_results.py --experiment-dir "$mixed"
    ;;
  *) printf 'Usage: bash run_order_followup.sh check|diagnose|prepare-mixed|mixed-smoke|mixed-seed1|mixed-seed2|mixed-seed3|collect-mixed [parent-dir]\n' >&2; exit 2 ;;
esac
