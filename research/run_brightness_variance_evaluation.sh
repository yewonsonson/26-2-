#!/usr/bin/env bash
set -euo pipefail
cd /path/to/research-project
python -c 'import sys; from pathlib import Path; assert Path(sys.prefix).resolve()==Path(".venv").resolve(), "Run source activate_project.sh"'
phase="${1:-check}"
root="data/brightness_variance_20261118_003541_15831"
reference="$root/variance_evaluation_reference.json"
case "$phase" in check|smoke|main|all|collect) ;; *) printf 'Use check|smoke|main|all|collect\n' >&2; exit 2 ;; esac
exec 9>"$root/.variance_evaluation.lock"
flock -n 9 || { printf 'Another variance evaluation command is active.\n' >&2; exit 1; }
python evaluate_brightness_variance.py --freeze-only --experiment-dir "$root"
if [ "$phase" = check ]; then
  if [ -f "$root/variance_evaluation/smoke_passed.json" ]; then
    python evaluate_brightness_variance.py --collect-only --experiment-dir "$root" --reference "$reference" --phase smoke
  else
    python evaluate_brightness_variance.py --experiment-dir "$root" --reference "$reference" --phase smoke --check-only
  fi
  printf 'VARIANCE_EVALUATION_FILES_CHECK_PASSED; no rollouts executed by this check command.\n'
  exit 0
fi
mkdir -p outputs logs
run_phase() {
  local step="$1"
  local gate="$root/variance_evaluation/smoke_passed.json"
  if [ "$step" = main ]; then gate="$root/variance_evaluation/main_completed.json"; fi
  if [ -f "$gate" ]; then
    python evaluate_brightness_variance.py --collect-only --experiment-dir "$root" --reference "$reference" --phase "$step"
    return
  fi
  python evaluate_brightness_variance.py --experiment-dir "$root" --reference "$reference" --phase "$step" --check-only
  local tag="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
  local folder="outputs/brightness_variance_eval_${step}_${tag}"
  python -u evaluate_brightness_variance.py --experiment-dir "$root" --reference "$reference" --phase "$step" --output-dir "$folder" 2>&1 | tee "logs/$(basename "$folder").log"
  python evaluate_brightness_variance.py --collect-only --experiment-dir "$root" --reference "$reference" --phase "$step"
}
case "$phase" in
  smoke|main) run_phase "$phase" ;;
  all) run_phase smoke; run_phase main ;;
  collect) python evaluate_brightness_variance.py --collect-only --experiment-dir "$root" --reference "$reference" --phase main ;;
esac
