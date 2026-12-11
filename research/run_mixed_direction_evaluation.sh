#!/usr/bin/env bash
set -euo pipefail
cd /path/to/research-project
python -c 'import sys; from pathlib import Path; assert Path(sys.prefix).resolve()==Path(".venv").resolve(), "Activate project .venv"'
phase="${1:-check}"
mixed="${2:-$(cat outputs/latest_mixed_direction.txt)}"
case "$phase" in check|smoke|main) ;; *) printf 'Use check|smoke|main [mixed-dir]\n' >&2; exit 2 ;; esac
python evaluate_mixed_direction.py --freeze-only --experiment-dir "$mixed"
reference="$mixed/mixed_evaluation_reference.json"
if [ "$phase" = check ]; then
  python evaluate_mixed_direction.py --experiment-dir "$mixed" --reference "$reference" --phase smoke --check-only
  exit 0
fi
python evaluate_mixed_direction.py --experiment-dir "$mixed" --reference "$reference" --phase "$phase" --check-only
mkdir -p outputs logs
tag="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
folder="outputs/mixed_direction_eval_${phase}_${tag}"
log="logs/mixed_direction_eval_${phase}_${tag}.log"
python -u evaluate_mixed_direction.py --experiment-dir "$mixed" --reference "$reference" --phase "$phase" --output-dir "$folder" 2>&1 | tee "$log"
python - "$folder" "$log" "$phase" <<'PY'
import json,sys,zipfile,shutil
from pathlib import Path
folder,log=map(Path,sys.argv[1:3]);phase=sys.argv[3]
s=json.loads((folder/'summary.json').read_text())
assert s['status']=='completed' and s['completed_rollouts']==(24 if phase=='smoke' else 1800)
archive=folder.with_suffix('.zip')
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(folder.rglob('*')):
        if p.is_file():z.write(p,Path(folder.name)/p.relative_to(folder))
    z.write(log,Path(folder.name)/log.name)
copy=Path(f'outputs/mixed_direction_evaluation_{phase}_latest.zip')
shutil.copyfile(archive,copy)
Path(f'outputs/latest_mixed_direction_eval_{phase}.txt').write_text(str(folder)+'\n')
print('MIXED_DIRECTION_EVALUATION_PACKAGED:',copy)
PY
