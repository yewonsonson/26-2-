#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$package_dir/.."
python -c 'import sys; from pathlib import Path; assert Path(sys.prefix).resolve()==Path(".venv").resolve(), "Run source activate_project.sh"'
python "$package_dir/verify_package.py"
phase="${1:-check}"
if [[ "$phase" == "smoke" ]]; then
    # Run offline CUDA inference and simulator rollouts in distinct Python
    # processes so MuJoCo reset checks are independent of prior model forwards.
    python -u "$package_dir/smoke_mh_main.py" mse --project "$PWD"
    python -u "$package_dir/smoke_mh_main.py" rollout --project "$PWD"
    python -u "$package_dir/smoke_mh_main.py" finalize --project "$PWD"
else
    python -u "$package_dir/evaluate_mh_main.py" "$phase" --project "$PWD"
fi
