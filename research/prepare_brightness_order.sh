#!/usr/bin/env bash
set -euo pipefail
cd /path/to/research-project
python -c 'import sys; from pathlib import Path; assert Path(sys.prefix).resolve()==Path(".venv").resolve(), "Run source activate_project.sh"'
mkdir -p logs outputs
python check_brightness_order_builder.py
tag="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
folder="data/brightness_order_${tag}"
python -u build_brightness_order_datasets.py --output-dir "$folder" --mu 0.9 --sigma 0.05 --lower 0.8 --upper 1.0 --replicas 3 --seed 2101 2>&1 | tee "logs/brightness_order_build_${tag}.log"
python - "$folder" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);m=json.loads((p/'manifest.json').read_text())
assert m['status']=='audit_passed'
assert (m['source_train_demos'],m['source_valid_demos'],m['derived_train_demos'],m['derived_valid_demos'])==(180,20,540,20)
Path('outputs/latest_brightness_order.txt').write_text(str(p)+'\n')
print('ORDER_DATASETS_READY:',p)
print('NEXT: run_brightness_order_training.py --phase smoke')
PY
