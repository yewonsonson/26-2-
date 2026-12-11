#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$package_dir/.."
python -c 'import sys; from pathlib import Path; assert Path(sys.prefix).resolve()==Path(".venv").resolve(), "Run source activate_project.sh in the server project"'
python "$package_dir/verify_package.py"
phase="${1:-status}"
case "$phase" in
  prepare|check|smoke|main|status|collect)
    python -u "$package_dir/matched_noaug.py" "$phase" --project "$PWD"
    ;;
  probe-lighting)
    python -u "$package_dir/probe_external_lighting.py" --project "$PWD"
    ;;
  *) printf 'Usage: bash research_completion_20261120/run_completion.sh prepare|check|smoke|main|status|collect|probe-lighting\n' >&2; exit 2 ;;
esac
