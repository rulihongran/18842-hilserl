# Hardware environment for the arm scripts. SOURCE it (do not run it):
#     conda activate hilserl && source ~/18842-hilserl/setup_hw.sh
# = ~/Sim-to-Real-SO-101-Workshop/docker/env (ROBOT_PORT/ID, TELEOP_PORT/ID) + cameras found by model under
#   /dev/v4l/by-id (the camera indices in that env file go stale after USB re-enumeration, and a C922 swap
#   changes its serial).
source ~/Sim-to-Real-SO-101-Workshop/docker/env

_hw_pick() {  # first /dev/v4l/by-id entry matching the pattern
    ls /dev/v4l/by-id/$1 2>/dev/null | head -1
}
CAMERA_GRIPPER=$(_hw_pick 'usb-Sonix_Technology*USB2.0_CAM1*-video-index0')
CAMERA_EXTERNAL=$(_hw_pick 'usb-046d_C922_Pro_Stream_Webcam_*-video-index0')
export CAMERA_GRIPPER CAMERA_EXTERNAL
unset -f _hw_pick

echo "ROBOT_PORT=$ROBOT_PORT ($ROBOT_ID)   TELEOP_PORT=$TELEOP_PORT ($TELEOP_ID)"
echo "CAMERA_GRIPPER=${CAMERA_GRIPPER:-NOT FOUND}"
echo "CAMERA_EXTERNAL=${CAMERA_EXTERNAL:-NOT FOUND}"
if [ -z "$CAMERA_GRIPPER" ] || [ -z "$CAMERA_EXTERNAL" ]; then
    echo "!! camera missing - plugged in? cameras present:"; ls -l /dev/v4l/by-id/ 2>/dev/null
fi
[ -e "$ROBOT_PORT" ] || echo "!! follower port $ROBOT_PORT not found - USB / 12 V power?"
_hw_running=$(pgrep -af "python[^ ]* [^ ]*(run_learner|run_actor|dry_run|infer_residual|leader_follow_test|collect_place_demos)\.py" || true)
if [ -n "$_hw_running" ]; then echo "!! already running (stop it first):"; echo "$_hw_running"; fi
unset _hw_running
grep -qi dualsense /proc/bus/input/devices 2>/dev/null && echo "PS5 controller: connected" \
    || echo "!! PS5 controller not found - press the PS button (Bluetooth) or plug in USB"
