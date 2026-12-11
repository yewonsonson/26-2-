# Source this file after SSH login: source /path/to/research-project/activate_project.sh
cd /path/to/research-project || return 1
source .venv/bin/activate
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PIP_CACHE_DIR="$PWD/.cache/pip"
export XDG_CACHE_HOME="$PWD/.cache"
export TORCH_HOME="$PWD/.cache/torch"
