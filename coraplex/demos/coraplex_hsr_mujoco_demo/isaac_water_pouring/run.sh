#!/usr/bin/env bash
# Records one pouring run in MuJoCo (robot joints and every body pose to .npz, model to .mjb), memory capped.
# usage: run.sh <output json>   (settings through FRICTION, TILT, SPHERES, RADIUS, SQUEEZE, WET_FINGERS, RECORD, ...)
# Expects ROS and the repository's Python environment to be sourced.
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
cd "$REPO"
export PYTHONPATH=$REPO:$(ls -d $REPO/*/src $REPO/krrood/*/src $REPO/domain_models/*/src 2>/dev/null | tr '\n' ':')$PYTHONPATH
exec systemd-run --user --scope -q -p MemoryMax=12G -E MUJOCO_GL=egl -E PYTHONPATH="$PYTHONPATH" $(env | grep -E '^(FRICTION|TILT|SPHERES|RADIUS|SQUEEZE|WET_FINGERS|RECORD|VIDEO_DIR|AFTERMATH|POUR_HEIGHT|RECORD_FPS)=' | sed 's/^/-E /') python "$HERE/pour_run.py" "$@"
