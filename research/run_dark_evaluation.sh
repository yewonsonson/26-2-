#!/usr/bin/env bash
# Invoke from an activated project environment. Never installs or starts training.
set -euo pipefail
cd /path/to/research-project
mkdir -p logs outputs
python -c 'import sys; from pathlib import Path; assert Path(sys.prefix).resolve() == Path(".venv").resolve(), "Run: source activate_project.sh"'
phase="${1:-}"
if [[ "$phase" != smoke && "$phase" != main ]]; then
  printf 'Usage: bash run_dark_evaluation.sh smoke|main\n' >&2
  exit 2
fi
python evaluate_dark_policies.py --check-only
run_id="$(date +%Y%m%d_%H%M%S)"
if [[ "$phase" == smoke ]]; then
  python check_dark_evaluator.py
  control="outputs/dark_control_smoke_${run_id}"
  python -u evaluate_dark_policies.py --factor 1.0 --trials 2 --output-dir "$control" 2>&1 | tee "logs/dark_control_smoke_${run_id}.log"
  smoke="outputs/dark_smoke_${run_id}"
  python -u evaluate_dark_policies.py --factor 0.8 --trials 2 --save-videos --output-dir "$smoke" 2>&1 | tee "logs/dark_smoke_${run_id}.log"
  printf '%s\n' "$smoke" > outputs/latest_dark_smoke.txt
  printf '\nSMOKE_COMPLETED: clean 2/model and dark 2/model. This is a connection check, not a performance conclusion.\n'
  exit 0
fi
python - <<'PY'
import json
from pathlib import Path
from evaluate_paired_checkpoints import sha256_file
p=Path('outputs/latest_dark_smoke.txt')
assert p.is_file(), 'Run the smoke phase first'
folder=Path(p.read_text().strip())
s=json.loads((folder/'summary.json').read_text())
m=json.loads((folder/'run_manifest.json').read_text())
assert s['status']=='completed' and s['factor']==.8 and s['trials_per_model']==2
assert m['script_sha256']==sha256_file('evaluate_dark_policies.py'), 'Script changed: rerun smoke'
assert m['helper_sha256']==sha256_file('evaluate_paired_checkpoints.py'), 'Helper changed: rerun smoke'
PY
result="outputs/dark_eval_${run_id}"
log="logs/dark_eval_${run_id}.log"
python -u evaluate_dark_policies.py --factor 0.8 --trials 50 --save-videos --output-dir "$result" 2>&1 | tee "$log"
python - "$result" "$log" <<'PY'
import json,sys,zipfile,shutil
from pathlib import Path
folder,log=map(Path,sys.argv[1:])
s=json.loads((folder/'summary.json').read_text())
assert s['status']=='completed' and s['trials_per_model']==50
archive=folder.with_suffix('.zip')
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(folder.rglob('*')):
        if p.is_file():z.write(p,Path(folder.name)/p.relative_to(folder))
    z.write(log,Path(folder.name)/log.name)
shutil.copyfile(archive,Path('outputs/dark_eval_latest.zip'))
Path('outputs/latest_dark_eval.txt').write_text(str(folder)+'\n')
print('\nMAIN_COMPLETED: 3 policies x 50 cases, factor=0.8; no training.')
print('RESULT_FOLDER:',folder)
print('ARCHIVE:',archive)
print('DOWNLOAD_COPY: outputs/dark_eval_latest.zip')
for name,m in s['models'].items():
    print(f"{name}: {m['successes']}/{m['trials']} ({m['success_rate']:.1%}); clean {m['reference_clean_successes_same_cases']}/{m['trials']}; delta {m['change_from_clean_percentage_points']:+.1f} pp")
PY
