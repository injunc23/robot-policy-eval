#!/usr/bin/env bash
# Run a script in this directory inside Forest Relay's Isaac Lab environment.
# Usage: FOREST_RELAY_ROOT=... isaac/run.sh collect_rollouts.py --checkpoint ...
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="${FOREST_RELAY_ROOT:?Set FOREST_RELAY_ROOT to the Forest Relay checkout}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONPATH="$here:$root/training:$root/game-runtime:$root/.tools/ProtoMotions"
gl="$root/.tools/gpc-gl/usr/lib/x86_64-linux-gnu"
[[ -d "$gl" ]] && export LD_LIBRARY_PATH="$gl${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
script="$here/$1"; shift
exec "${FOREST_RELAY_PYTHON:-$root/.tools/gpc-venv/bin/python}" -u "$script" "$@"
