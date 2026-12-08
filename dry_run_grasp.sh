#!/usr/bin/env bash
# Grasp-phase check on the real arm (no learner): hardware env + cameras (setup_hw.sh), then dry_run.py.
#   bash ~/18842-hilserl/dry_run_grasp.sh [episodes]      (default 5)
set -e
source ~/18842-hilserl/setup_hw.sh
[ -n "$CAMERA_GRIPPER" ] && [ -n "$CAMERA_EXTERNAL" ] || { echo "camera missing, abort"; exit 1; }
exec ~/miniforge3/envs/hilserl/bin/python ~/18842-hilserl/dry_run.py \
    --residual_config=$HOME/18842-hilserl/configs/residual_grasp_env.json --episodes="${1:-5}"
