#!/usr/bin/env bash
set -euo pipefail
cd /path/to/research-project
python -c 'import sys; from pathlib import Path; assert Path(sys.prefix).resolve()==Path(".venv").resolve(), "Run source activate_project.sh"'
mkdir -p outputs logs
trials="${1:-10}"
case "$trials" in
  10|50) ;;
  *) printf 'Usage: bash run_brightness_repeats.sh 10|50\n' >&2; exit 2 ;;
esac
expected=$((3 * trials * 2 * 3))
python check_brightness_repeats.py
python evaluate_brightness_repeats.py --trials "$trials" --repeats 3 --check-only
run_id="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
result="outputs/brightness_repeat${trials}_${run_id}"
log="logs/brightness_repeat${trials}_${run_id}.log"
printf 'PLAN: 3 models x %s cases x 2 factors x 3 repeats = %s rollouts.\n' "$trials" "$expected"
python -u evaluate_brightness_repeats.py --trials "$trials" --repeats 3 --output-dir "$result" 2>&1 | tee "$log"
python - "$result" "$log" "$trials" "$expected" <<'PY'
import json,sys,zipfile,shutil
from pathlib import Path
folder,log=map(Path,sys.argv[1:3])
trials,expected=map(int,sys.argv[3:])
s=json.loads((folder/'summary.json').read_text())
assert s['status']=='completed' and s['completed_rollouts']==expected
assert s['unique_initial_cases']==trials and s['repeats']==3
archive=folder.with_suffix('.zip')
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(folder.rglob('*')):
        if p.is_file():z.write(p,Path(folder.name)/p.relative_to(folder))
    z.write(log,Path(folder.name)/log.name)
shutil.copyfile(archive,Path('outputs/brightness_repeats_latest.zip'))
specific=Path(f'outputs/brightness_repeats_{trials}_latest.zip')
shutil.copyfile(archive,specific)
Path('outputs/latest_brightness_repeats.txt').write_text(str(folder)+'\n')
print('REPEATED_EVALUATION_PACKAGED')
print('RESULT_FOLDER:',folder)
print('DOWNLOAD_COPY:',specific)
PY
