# 18842-hilserl

HIL-SERL as a **residual RL policy on top of the Diffusion policy** for the SO-101 vial-to-rack task
(LeRobot 0.6.1, station B since 2026-12-05; was station C). The SO-101 **leader arm follows the follower** during rollouts, and a human
takes over simply by grabbing the leader (detected automatically).

Neither LeRobot 0.6.1 nor upstream `main` implements leader-arm intervention for HIL-SERL (`SOLeader` has no
`get_teleop_events()`; upstream PR #3086 is open), so it is built here. No file of the installed `lerobot`
package is modified.

| File | Status | What it does |
| --- | --- | --- |
| `leader_follow_test.py` | step 1 | Leader follows follower + automatic takeover / hand-back. No training. |
| `leader_intervention.py` | step 2 | Same leader logic as a class for the env (manual hand-back by default) |
| `keys.py` | step 2 | Keyboard: `s` success, `esc` failure, `r` discard, `space` takeover/hand-back, `enter` start, `q` quit |
| `residual_env.py` | step 2 | Gym env: Diffusion base + SAC residual + leader intervention (also a mock mode) |
| `run_actor.py` / `run_learner.py` | step 2 | `lerobot.rl.actor` / `learner` with our env and small runtime patches |
| `dry_run.py` | step 2 | Env on the arm with residual 0, no learner: test keys and interventions |
| `torque_off.py` | tool | Torque off on one arm (verified) |
| `gamepad.py` | step 4 | PS5 DualSense reader (evdev); same button interface as `keys.py` |
| `ee_kinematics.py` | step 4 | SO-101 FK / IK (placo + `urdf/so101/so101_kinematics.urdf`) |
| `gamepad_ee_teleop.py` | step 4 | Gamepad end-effector teleop of the follower (stand-alone) |

## Step 1: leader follows follower, automatic takeover

Runs in the existing `lerobot` conda env (no extra packages).

### How it works
* **Policy in control:** leader torque on with `--leader_p 20` (stiffness felt when pushing) and `--leader_torque_limit 1000`; the sag this leaves is removed by gravity compensation,
  restored at exit). Each step the follower command (after the `max_relative_target` clamp) is also sent to
  the leader as its goal → the leader moves with the follower.
* **Gravity compensation (on by default; `--no-gravity_comp` to disable):** the leader runs at 5 V (follower 12 V), so even at full torque
  it sags under its own weight. With this option each arm joint's tracking error is integrated
  (`--comp_ki 1` /s) into an offset added to the leader goal (clamped to `--comp_max 10` units). The offset is frozen
  while any joint error is above half its threshold (`--comp_freeze 0.5`), so a slow human push is not resisted more and more. Use the same option for
  calibrate and detect.
* **Takeover detection:** tracking error = last leader goal − leader present position, per joint. If any joint is
  above its threshold for `--k` frames in a row (3 = 0.1 s), a human is moving the leader → leader torque off,
  follower follows the leader.
* **Hand-back:** the leader is free while the human drives it; when its arm joints move slower than
  `--release_speed` for `--release_time` s (0.8), leader torque goes on again where it was left, the policy is
  reset (new observation history) and continues. Detection is off for `--grace` s after start and hand-back.
* **Keys:** `space` = manual takeover / hand-back, `esc` = stop (Ctrl+C also stops). At the end the follower
  returns to its start pose, then torque off (as `lerobot-rollout`).
* Thresholds come from a calibration run (tracking error p99 × 1.5 + 2 units), because following has a normal
  error (lag while moving, gravity on shoulder/elbow).

### Terminal setup
```bash
conda activate lerobot
source ~/Sim-to-Real-SO-101-Workshop/docker/env      # ROBOT_PORT/ID, TELEOP_PORT/ID, CAMERA_*
export POLICY=${HOME}/vials/outputs/diffusion_vials_all_v1_t1/checkpoints/last/pretrained_model
```
Leader arm on the table within reach, nothing in its way: **it will move by itself.**

### 1a. Hold test (follower does not move; safest)
```bash
python ~/18842-hilserl/leader_follow_test.py --mode=calibrate --policy=none --duration=15
python ~/18842-hilserl/leader_follow_test.py --mode=detect    --policy=none --duration=60
```
Calibrate: do not touch the leader. Detect: push one leader joint → `auto takeover`; the follower follows you;
let go → `auto hand-back` after 0.8 s and the follower goes back to holding the start pose.

### 1b. With the Diffusion policy
```bash
python ~/18842-hilserl/leader_follow_test.py --mode=calibrate --policy=${POLICY} --duration=40 --display
python ~/18842-hilserl/leader_follow_test.py --mode=detect    --policy=${POLICY} --duration=60 --display
```
Calibrate while the policy does whole episodes of the task (several if possible), not touching the leader.
This overwrites `~/vials/outputs/hilserl_leader_test/thresholds.json`; use `--thresholds <file>` to keep
the hold-test one separately.

### What to check / tune
| Observation | Change |
| --- | --- |
| Leader too stiff to push | lower `--leader_torque_limit` (e.g. 700) or `--leader_p` (e.g. 24) |
| Leader sags / lags far behind | raise `--leader_p` / `--leader_torque_limit`, then calibrate again |
| False takeovers without touching | calibrate longer (more motion), or `--margin 2`, `--k 5` |
| Takeover too slow / needs a hard push | `--margin 1.2`, `--k 2`, lower torque limit |
| Hands back while still holding the leader still | `--release_time 1.5` |
| Follower jumps at takeover | report it (leader should already be at the follower pose) |

Each run writes a CSV (`~/vials/outputs/hilserl_leader_test/<mode>_<time>.csv`) with per-step state, error,
load, leader position and the command sent, plus the event list. Record: takeover delay, false takeovers per
minute, and whether hand-back was smooth.

### Follower (or leader) still stiff after a run
The script turns torque off on both arms at the end and prints `follower torque OFF (verified)`. If it prints
`TORQUE MAY STILL BE ON`, or the script was killed (closed terminal, `kill`), **support the arm** and run:
```bash
python ~/18842-hilserl/torque_off.py                 # follower ($ROBOT_PORT)
python ~/18842-hilserl/torque_off.py /dev/ttyACM1    # leader
```


## Step 2: residual SAC (HIL-SERL)

Conda env **`hilserl`** = clone of `lerobot` + `grpcio` (actor ↔ learner) + `placo` (IK, step 4). The `lerobot` env
is unchanged.
```bash
conda create -n hilserl --clone lerobot -y && conda activate hilserl && pip install grpcio placo
```

### Design
* One RL step = 3 control ticks at 30 Hz (10 Hz). Each tick the frozen Diffusion policy gives the base joint
  targets; the follower gets `clip(base + delta * a)`, with `a` in [-1, 1]^6 from SAC (held for the 3 ticks) and
  `delta` = 3 units per arm joint, 6 for the gripper (`configs/residual_env.json`).
* SAC input: both cameras (128×128, frozen ResNet-10), joint state, and the base action (`observation.environment_state`).
* Leader grabbed → takeover (follower follows the leader). The learner gets the executed residual
  `clip((sent - base) / delta)` with `is_intervention=True`; those transitions also go to the intervention buffer
  (sampled 50/50 with online data once it has ≥ 64 transitions).
* Reward: `s` = success = +1 and episode end. `esc` = failure, timeout (45 s) = failure. **`r` = discard**: the whole
  episode is not sent to the learner. Hand back with `space` while still holding the leader, then let go.
* Reset after each episode: follower (and leader) go to the start pose, then reset the vial/rack and press `enter`.
  The start pose = follower pose when the actor starts.

### Order
```bash
conda activate hilserl; source ~/Sim-to-Real-SO-101-Workshop/docker/env
# 0. thresholds for the env's leader settings (P 20, gravity comp) - must exist
python ~/18842-hilserl/leader_follow_test.py --mode=calibrate --policy=none --duration=15
# 1. dry run on the arm (no learning): test s / esc / r / space / enter / q
python ~/18842-hilserl/dry_run.py --episodes=3
# 2. training: terminal 1 (learner, start first)
python ~/18842-hilserl/run_learner.py --config_path=$HOME/18842-hilserl/configs/train_residual_sac.json
# 2. training: terminal 2 (actor = the arm)
python ~/18842-hilserl/run_actor.py --config_path=$HOME/18842-hilserl/configs/train_residual_sac.json \
  --residual_config=$HOME/18842-hilserl/configs/residual_env.json \
  --output_dir=$HOME/vials/outputs/hilserl_residual_v1/actor_$(date +%H%M%S)
```
Outputs: `~/vials/outputs/hilserl_residual_v1/learner` (checkpoints every 2000 optimisation steps, incl. both
buffers). The learner output dir must not exist yet (new name per run, e.g. `--output_dir=..._b`).
Add `--wandb.enable=true` to the learner for curves (after `wandb login`).

Test without hardware: use `configs/residual_env_mock.json` (scripted keys, fake arm) instead of `residual_env.json`.

### Stopping
* **Actor:** press `q` (quits after the current episode, back at the start pose) or **Ctrl+C once** (also works
  while waiting for ENTER). The episode in progress is not sent. Wait for `follower torque OFF (verified)`.
* **Learner:** **Ctrl+C once** saves a final checkpoint (`checkpoints/<step>`, `last`), then exits. Do not press
  Ctrl+C a second time: LeRobot then force-exits and the checkpoint / torque-off may be cut off.
* Stop the actor first, then the learner.

### Rerun window
`run_actor.py` and `dry_run.py` open a rerun viewer (`"display": true` in `configs/residual_env.json`):
both cameras, the joint state, and per env step the `base` (Diffusion), `residual`, `sent` actions and an
`intervention` flag. Cameras also update while waiting for ENTER. Set `"display": false` to turn it off.
After cleanup the actor process exits by itself (LeRobot's gRPC threads used to keep it alive).

### Control rate / timing log
At each episode end the env logs `episode N timing: ... Hz` with ms per step for cameras+follower read,
Diffusion, leader read/write, follower send, rerun, image resize, idle sleep, and the actor's time outside the env.
Ticks run on a fixed 30 Hz clock, so the actor's time outside `step()` (~35 ms) comes out of the idle sleep.
Images are resized to 128x128 in the env with OpenCV (`obs_image_size`); LeRobot's CPU resize was sometimes ~70 ms.
* CPU threads: `run_actor.py` uses 4 torch threads, `run_learner.py` 6 (override with `OMP_NUM_THREADS`). With the
  default (one per core) in both processes they fought: Diffusion 60-170 ms per tick, learner 2-4 opt steps/s.
  Limited: Diffusion ~1.5 ms, learner ~23 opt steps/s, actor at 10 Hz (mock).
* rerun gets half-size JPEG images; its "Exceeded gRPC proxy server memory limit" message only means old history is
  dropped from the viewer, the live view keeps working.

### Intervention mode (configs/residual_env.json -> intervention)
Default now: `auto_takeover: false`, `allow_handback: false` -> only **space** takes over, and the human keeps
control until the episode ends (s / esc / r / timeout). No detection, so no false takeovers from the residual's
exploration noise. Set both to true for the old auto-detect + space hand-back behaviour.

### Exploration noise
`algorithm.temperature_init` 1e-4, `algorithm.target_entropy` -12 (std ~0.03 before tanh, residual ~+-0.08 units),
and the actor starts at std 0.1 (`residual_init.py`, ~+-0.24 units) instead of LeRobot's std ~1 (~+-1.7 units),
which made the follower shake. The initial std is only set on a fresh run, not on resume.

## Step 3: DSRL (SAC steers the Diffusion noise) on the HIL-SERL actor/learner
`dsrl_env.py`, `configs/dsrl_env.json`, `configs/train_dsrl_sac.json`. Same scripts, other configs:
* RL step = one Diffusion chunk: SAC outputs 24 numbers in [-1, 1] -> fixed orthonormal projection -> the 64x6 initial
  noise of DDIM -> the first 16 actions run at 30 Hz (~1.9 RL steps/s, ~65 per episode). The Diffusion is frozen.
* Every executed action is a Diffusion output (offline check: 24-dim projection with bound 1.0 gives demo error
  6.5-7.0 / jerk 0.13-0.19 for any noise incl. the corners, like normal Diffusion; the paper's "same noise repeated
  over time" broke this Diffusion: error 27-57).
* space = takeover = the episode is a FAILURE for the policy (reward `takeover_reward`, 0); then drive with the leader
  (not recorded) and press s / esc / r. No human actions reach the learner. Policy fails on its own -> esc.
* `--init_std=none` on BOTH scripts: start from LeRobot's std ~1 (noise spread like normal Diffusion sampling).
* SAC: discount 0.99, target entropy 0, temperature 0.01, learning starts after 300 transitions (~5 episodes).
* Mock test: `--dsrl_config=configs/dsrl_env_mock.json`.

## Step 4: PS5 gamepad end-effector teleop
Drive the follower's gripper tip in Cartesian space with a DualSense (USB or Bluetooth). Stand-alone for now; not yet
an intervention device in `residual_env.py`.

| Input | Action |
| --- | --- |
| left stick | x (up = forward) / y (left = left), <= `--lin_speed` m/s (default 0.10) |
| d-pad up / down | z up / down, <= `--z_speed` (0.05) |
| right stick up / down | pitch: tool tips down / up (`--invert_pitch` to swap) |
| right stick left / right | roll (= wrist_roll joint) |
| d-pad right / left | gripper open / close |
| square / circle / cross / R1 | start episode / success / failure / discard |
| triangle (or Ctrl+C) | stop: back to the start pose, torque OFF (verified) |

The SO-101 arm has 5 joints, so only x, y, z, pitch, roll are controllable; yaw follows from x, y.
IK: 4-joint damped least squares for x, y, z, pitch (placo FK on `so101_new_calib.urdf` with meshes stripped),
~0.2 ms. Joint angles from the follower calibration (`norm/100 * (max-min)/2 * 360/4095` deg).
Safety: z >= `--z_min` (1 cm), 10-40 cm from the base axis, an unreachable target or a joint jump keeps the last
reachable pose, gamepad disconnect = hold still.

```bash
conda activate hilserl; source ~/Sim-to-Real-SO-101-Workshop/docker/env
python ~/18842-hilserl/gamepad.py                                  # check sticks / buttons, no arm
python ~/18842-hilserl/gamepad_ee_teleop.py --mode=fk              # torque OFF: move by hand, check x y z with a ruler
python ~/18842-hilserl/gamepad_ee_teleop.py --lin_speed=0.05 --z_speed=0.03
python ~/18842-hilserl/ee_kinematics.py                            # offline IK self-test
```

Connection notes
* Bluetooth: if pairing fails with `NotReady` / power errors, check `rfkill list` (Bluetooth was soft-blocked).
  Pair from Settings -> Bluetooth with the controller in pairing mode (hold Create + PS until it double-flashes).
* USB: a bad port / cable gives `error -71` in `dmesg` and the controller drops out; use another port.
* The gamepad must be readable (`/dev/input/eventN`); desktop sessions get an ACL, otherwise
  `sudo usermod -aG input $USER`.
