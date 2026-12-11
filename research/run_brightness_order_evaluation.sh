#!/usr/bin/env bash
set -euo pipefail
cd /path/to/research-project
python -c 'import sys; from pathlib import Path; assert Path(sys.prefix).resolve()==Path(".venv").resolve(), "Run source activate_project.sh"'
phase="${1:-check}"
experiment="${2:-$(cat outputs/latest_brightness_order.txt)}"
case "$phase" in
  check|smoke|main) ;;
  *) printf 'Usage: bash run_brightness_order_evaluation.sh check|smoke|main [experiment-dir]\n' >&2; exit 2 ;;
esac
python check_brightness_order_evaluator.py
if [ "$phase" = check ]; then
  python evaluate_brightness_order.py --experiment-dir "$experiment" --phase smoke --check-only
  printf 'ORDER_EVALUATION_FILES_CHECK_PASSED; actual GPU/simulator smoke has NOT run.\n'
  exit 0
fi
python evaluate_brightness_order.py --experiment-dir "$experiment" --phase "$phase" --check-only
mkdir -p outputs logs
tag="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
folder="outputs/brightness_order_eval_${phase}_${tag}"
log="logs/brightness_order_eval_${phase}_${tag}.log"
python -u evaluate_brightness_order.py --experiment-dir "$experiment" --phase "$phase" --output-dir "$folder" 2>&1 | tee "$log"
python - "$folder" "$log" "$phase" <<'PY'
import json,sys,zipfile,shutil
from pathlib import Path
folder,log=map(Path,sys.argv[1:3]);phase=sys.argv[3]
s=json.loads((folder/'summary.json').read_text())
assert s['status']=='completed' and s['phase']==phase
assert s['completed_rollouts']==(36 if phase=='smoke' else 2700)
archive=folder.with_suffix('.zip')
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(folder.rglob('*')):
        if p.is_file():z.write(p,Path(folder.name)/p.relative_to(folder))
    z.write(log,Path(folder.name)/log.name)
specific=Path(f'outputs/brightness_order_evaluation_{phase}_latest.zip')
shutil.copyfile(archive,specific)
Path(f'outputs/latest_brightness_order_eval_{phase}.txt').write_text(str(folder)+'\n')
print('ORDER_EVALUATION_RESULTS_PACKAGED:',specific)
PY
