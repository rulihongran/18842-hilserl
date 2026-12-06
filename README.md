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
| `gamepad_intervention.py` | step 5 | PS5 gamepad as the takeover device in the envs (end-effector control, no leader) |
| `grasp_phase.py` | step 5 | Grasp detection: the Diffusion grasps alone, then the RL episode (placing) starts |
| `infer_residual.py` | step 5 | Run / evaluate a checkpoint on the arm (deterministic, no learner) -> episodes.csv |
| `sac_tensorboard.py` | step 5 | Learner patches: residual L2 penalty + TensorBoard (Q, losses, std, episodes) |
| `setup_hw.sh` | step 5 | `source` it: docker/env + cameras by model + checks (ports, controller, running processes) |
| `dry_run_grasp.sh` | step 5 | Dry run of the step-5 setup on the arm (uses `setup_hw.sh`) |

## Daily quick start (current setup = step 5)

Everything below is copy-paste. Use one terminal per process. The arm only moves when you start an actor,
dry run or infer command, and it only starts an episode when you press SQUARE.

**0. Hardware.** Turn on the follower 12 V supply. Check the follower USB and both cameras (gripper Sonix + external
C922). Put the vial and the rack in place. Turn on the PS5 controller: press PS (Bluetooth, the light bar stays on)
or plug in USB. The leader arm is not used.

**1. Environment check** (every new terminal that runs the arm):
```bash
conda activate hilserl
source ~/18842-hilserl/setup_hw.sh
```
It prints the follower port, both cameras (found by model, so a different camera serial is fine) and the controller
status. Every line starting with `!!` is a problem: missing camera, missing follower port, controller not found, or
an arm process that is still running. Optional: `python ~/18842-hilserl/gamepad.py` shows buttons and sticks live
(Ctrl+C to stop).

**2. Dry run** (optional, no learning, residual 0). Checks the grasp switch and the L1 takeover:
```bash
bash ~/18842-hilserl/dry_run_grasp.sh 3
```

**3. Train.** Pick the next free learner number (the output dir must not exist):
```bash
ls ~/vials/outputs/hilserl_residual_v1 | grep learner_ | sort -V | tail -1     # e.g. learner_10 -> use learner_11
```
Terminal 1, learner (start first, wait for `Starting learner thread`):
```bash
conda activate hilserl
python ~/18842-hilserl/run_learner.py --config_path=$HOME/18842-hilserl/configs/train_residual_sac.json \
  --residual_l2=0.02 --save_freq=1000 --output_dir=$HOME/vials/outputs/hilserl_residual_v1/learner_11
```
Terminal 2, actor (the arm):
```bash
conda activate hilserl && source ~/18842-hilserl/setup_hw.sh
python ~/18842-hilserl/run_actor.py --config_path=$HOME/18842-hilserl/configs/train_residual_sac.json \
  --residual_config=$HOME/18842-hilserl/configs/residual_grasp_env.json --control=ps5 \
  --output_dir=$HOME/vials/outputs/hilserl_residual_v1/actor_$(date +%H%M%S)
```
Episode: SQUARE starts. The Diffusion grasps, and the switch to RL is automatic (R2 forces it). Then O success,
X failure (also for a failed placing, do not discard it), R1 discard, L1 take over with the sticks. TRIANGLE quits.
Each new learner starts from scratch. Continuing an old learner (LeRobot `--resume`) is not set up or tested here.

**4. Stop:** the actor first (TRIANGLE or ONE Ctrl+C, wait for `follower torque OFF (verified)`), then the learner
(ONE Ctrl+C, wait for `final checkpoint saved`). A second Ctrl+C skips saving.

**5. Watch / analyse:**
```bash
conda activate hilserl
tensorboard --logdir ~/vials/outputs/hilserl_residual_v1          # http://localhost:6006
ls ~/vials/outputs/hilserl_residual_v1/learner_11/checkpoints     # saved checkpoints (every --save_freq steps)
```

**6. Run / evaluate a checkpoint** (no learner, deterministic action). Use the same terminal setup as the actor:
```bash
conda activate hilserl && source ~/18842-hilserl/setup_hw.sh
python ~/18842-hilserl/infer_residual.py \
  --checkpoint=$HOME/vials/outputs/hilserl_residual_v1/learner_10/checkpoints/0006000 \
  --residual_config=$HOME/18842-hilserl/configs/residual_grasp_env.json --control=ps5 --episodes=10
# plain Diffusion baseline: --checkpoint=none
grep -h SUMMARY ~/vials/outputs/hilserl_residual_v1/infer_*/infer.log          # all results so far
```
Do not take over during an evaluation; press X when it fails. Results per run: `infer_<learner>_<step>_<time>/episodes.csv`.
As of 2026-12-05: learner_10 step 4000 10/17, step 6000 8/14 autonomous successes (no difference yet), baseline not run.

### Troubleshooting
| Message / symptom | Fix |
| --- | --- |
| `Failed to open OpenCVCamera(...)` | camera serial / USB changed: `source setup_hw.sh` again, check `ls -l /dev/v4l/by-id/` |
| `HFValidationError: Repo id must be ...` | a policy / checkpoint path does not exist on this computer (wrong path or typo) |
| `FileExistsError` (learner) | that `--output_dir` exists: use the next learner number |
| actor waits / gRPC errors at start | learner not running yet, or an old learner holds port 50051: `pgrep -af run_learner` |
| `NO DualSense found` / buttons do nothing | press PS (light bar on) or use USB. `grep -i dualsense /proc/bus/input/devices` |
| arm still stiff after a crash | support the arm, `python ~/18842-hilserl/torque_off.py` |
| arm shakes more and more while training | TensorBoard `train/actor/std/*` and `train/actor/abs_action/*`. See "Residual L2 penalty" in step 5 |
| `InductorError: Failed to find C compiler` | handled by `run_learner.py` (TORCH_COMPILE_DISABLE). Only seen if another script trains |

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
export POLICY=${HOME}/vials/outputs/diffusion_vials_all_v1_t5/checkpoints/last/pretrained_model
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
Since step 5 the std is also capped: `policy.policy_kwargs.std_max` 0.3 (was 10), see "Exploration noise cap" below.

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
Drive the follower's gripper tip in Cartesian space with a DualSense (USB or Bluetooth). Stand-alone here; the same
control is the takeover device of step 5 (`gamepad_intervention.py`).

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

## Step 5: Diffusion grasps, residual SAC places (current setup)

The RL episode covers only the **placing** part of the task. The frozen Diffusion policy grasps the vial on its own;
once the vial is held and lifted, the residual SAC (step 2) takes over the rest. Everything is driven from the PS5
controller and the leader arm is not used.

```
reset()                                                    step() x N  (RL episode, 10 Hz)
|- home -|- wait for SQUARE -|----- grasp phase -----|===== placing: Diffusion + delta * a =====|
                              Diffusion only, 30 Hz    |  transitions -> learner
                              nothing recorded         |  O success / X failure / R1 discard / timeout
                              L1 = help, R2 = done     |  L1 = gamepad takeover until the episode ends
                                                       ^ grasp detected (held + lifted 3 cm) or R2
```

### Why
* **Credit assignment.** With discount 0.97 at 10 Hz the horizon is ~33 steps (~3 s). A success 10 s after a state is
  worth 0.97^100 = 0.05 there, 20 s after: 0.002. Over the whole 45 s task the grasping part hardly sees the reward
  (learner_5); the placing part alone is ~5-10 s, so the success signal reaches every step.
* **Clean data.** Failed grasps never reach the replay buffer (the grasp phase is retried), so RL only learns placing.
* **Real start states.** Each RL episode starts from a real grasp (small differences in how the vial is held), not
  from a hand-placed vial (compare `place_env.py`).
* **No learner / actor changes.** LeRobot's actor only records `step()`, so the grasp phase lives inside the env's
  `reset()`. The Diffusion's observation history is kept at the switch (no `base.reset()`), so the motion is smooth.

### Grasp detection (`grasp_phase.py`, config `grasp`)
Every 30 Hz tick, from the follower gripper position `g` and the gripper command `c` that was sent:
```
held  = c < 12  and  g - c > 6  and  g > 7  and  |g - g_prev| < 0.5      (told to close, but blocked open by the vial)
onset = held for 0.3 s (drop-outs shorter than 0.3 s tolerated)
done  = after the onset, the gripper tip (FK, ee_kinematics) rose 3 cm above its lowest point since the onset
```
Thresholds come from `autorobo/vials_all_v1` (621 demos, 30 Hz):

| Quantity | Value |
| --- | --- |
| gripper position, closed on nothing | p99 4.1 |
| gripper position, holding the vial | p1 10.8, median 13.2, p99 19.0 |
| onset -> +3 cm lift | median 0.5 s, p95 1.1 s |
| demos where the detector switches (replay) | 586 / 621 (94 %), at a median of 7.4 s (~40 % of the episode) |
| still holding the vial 1 s after the switch | 99.5 % |

Missed demos are the ones that barely squeeze the vial (gap < 6). For those, use R2. On station B (t5 Diffusion)
the switch happened in every episode tried, with gripper 11.0-16.8 at the onset and a lift of 3.0-4.0 cm.
No grasp within `timeout_s` (25 s), or R1 / X during the grasp phase: back home, wait for SQUARE, nothing recorded.
Takeover during the grasp phase: you keep control until R2, then the policy continues (Diffusion history reset).

### Residual L2 penalty (`run_learner.py --residual_l2=<lambda>`)
The follower command is `base + delta * a`, so `a = 0` is plain Diffusion. The best learner_5 episodes were plain
Diffusion. Without a penalty, though, the SAC objective has no reason to keep `a` small, and after ~1800 updates
every joint saturated at |a| ~0.95-0.99: a constant +-3 offset plus jitter. The actor loss is therefore
```
actor_loss = mean( alpha * log pi(a|s) - Q(s, a) )  +  lambda * mean( sum_j a_j^2 )
```
with `a = tanh(mu + std * eps)`, the sampled action that is really executed. Per joint the optimum is about
`a* = (dQ/da) / (2 lambda)`. The residual stays near 0 unless the critic is confident that a correction helps.
A larger lambda gives smaller corrections. The critic, the rewards and the stored intervention labels are unchanged,
and the actor does not need the flag.

Choosing lambda: Q is between 0 and 1 (reward 1 at success), and fully saturated actions give sum a^2 ~ 6. With
`lambda = 0.02` that costs 0.12, about the size of the Q differences, so 0.02 is the starting value.

**Penalise the executed action, not the mean (learner_8).** The first version penalised only `tanh(mu)`. The mean
stayed small (|tanh(mu)| ~0.12), but the actor moved the residual into the exploration noise instead. The pre-tanh std
grew from 0.02 (step 2000, ~episode 13) to 4-6 on the arm joints (step 4000, ~episode 27). With that std,
`tanh(mu + std * eps)` jumps between about +1 and -1 every 0.1 s, so the arm shook again from episode ~21 on: the
step-to-step change of the executed residual went from 0.10-0.18 to 0.56, and the 2nd difference of the joints from
0.6-0.9 to 1.75, while the Diffusion's own jerk stayed 0.7-0.9. Nothing else held the std back, because the
temperature is effectively frozen: alpha ~5e-5 (`temperature_init` 1e-4) makes its gradient tiny. Penalising the
sampled action makes noise cost the same as a mean offset.

### Exploration noise cap
`policy.policy_kwargs.std_max` = 0.3 (pre-tanh) in `configs/train_residual_sac.json`, was 10. The initial std is 0.1,
and the good phase of learner_8 had 0.02, so 0.3 still allows exploration and makes a blow-up like learner_8's
impossible. With the L2 penalty on the sampled action, the std tends to shrink: mock runs went 0.1 -> ~0.01. If
learning stalls because nothing new is tried, raise `algorithm.temperature_init` (e.g. 0.01) so that the entropy
temperature can work.

### PS5 controller (`--control=ps5`, `takeover: "gamepad"`)
`keys.make_input()` returns the keyboard or the DualSense with the same interface. Every env config has `control`
(`keyboard` | `ps5`), and `--control=` overrides it in `run_actor.py`, `dry_run.py`, `collect_place_demos.py` and
`calibrate_reset.py`. Prompts show the right buttons.

| Button | keyboard | Meaning |
| --- | --- | --- |
| SQUARE | enter | scene is reset, start (grasp phase) |
| R2 | g | grasp phase: grasp done, start the RL episode now |
| O | s | success (reward 1) |
| X | esc | failure (reward 0). Also use it when placing fails, do not discard failures |
| R1 | r | discard the episode (not sent) / retry the grasp phase |
| L1 | space | takeover |
| TRIANGLE | q | quit after this episode |

`takeover` in the env config: `"leader"` (steps 1-2), `"gamepad"` or `"none"` (leader never connected, the takeover
button only warns). With `"gamepad"` the leader arm is never connected (no torque, it never moves). L1 starts
end-effector control from the command that was being sent (no jump):

| Input | Action |
| --- | --- |
| left stick | x / y, <= `gamepad.lin_speed` (0.05 m/s) |
| d-pad up / down | z, <= `gamepad.z_speed` (0.04 m/s) |
| right stick | pitch (up / down), roll (left / right) |
| d-pad right / left | gripper open / close |
| sticks released | hold |

IK as in step 4 (~0.1 ms per tick). An unreachable target or a joint jump > 0.15 rad is refused and the arm holds.
The workspace is z >= 1 cm and 10-40 cm from the base axis. With `allow_handback: false` you keep control until the
episode ends. The stored action is the executed residual `clip((sent - base) / delta, -1, 1)` with
`is_intervention`, as with the leader. Known issue: the Diffusion base keeps moving during a takeover, so
`sent - base` grows and many labels clip at +-1.

### Config and commands
`configs/residual_grasp_env.json` = `residual_env.json` + `grasp_phase: true`, `grasp: {...}`, `episode_s: 25`
(placing only), `control: "ps5"`, `takeover: "gamepad"`. Base policy: `diffusion_vials_all_v1_t5` (last = 100k).

```bash
# dry run on the arm, no learner (residual 0): check the grasp switch and the gamepad takeover
bash ~/18842-hilserl/dry_run_grasp.sh 3

# training, terminal 1 (learner; new output dir every run)
conda activate hilserl
python ~/18842-hilserl/run_learner.py --config_path=$HOME/18842-hilserl/configs/train_residual_sac.json \
  --residual_l2=0.02 --output_dir=$HOME/vials/outputs/hilserl_residual_v1/learner_N

# training, terminal 2 (actor, after "Starting learner thread"); setup_hw.sh = docker/env + cameras by model
conda activate hilserl && source ~/18842-hilserl/setup_hw.sh
python ~/18842-hilserl/run_actor.py --config_path=$HOME/18842-hilserl/configs/train_residual_sac.json \
  --residual_config=$HOME/18842-hilserl/configs/residual_grasp_env.json --control=ps5 \
  --output_dir=$HOME/vials/outputs/hilserl_residual_v1/actor_$(date +%H%M%S)
```
Stop: actor first (TRIANGLE or one Ctrl+C, wait for `follower torque OFF (verified)`), then the learner (one Ctrl+C,
wait for `final checkpoint saved`).

### Logs and what to watch
Logs are in `<output_dir>/logs/*.log` (with many DEBUG lines). Useful filters:
```bash
grep -E "grasp|episode [0-9]+ end|takeover" ~/vials/outputs/hilserl_residual_v1/actor_*/logs/*.log | tail -30
grep "residual L2" ~/vials/outputs/hilserl_residual_v1/learner_N/logs/*.log | tail -5
```
Every 200 actor updates the learner logs
`residual L2 (lambda ..): penalty .. sac .. Q .. |tanh(mean)| [6] executed |a| [6] std [6]`.

| Sign | Meaning / action |
| --- | --- |
| `executed \|a\|` near 0.9+ on most joints | saturating again: raise lambda (0.05) |
| `executed \|a\|` and `\|tanh(mean)\|` near 0 for a long time | plain Diffusion, nothing learned: lower lambda (0.005) |
| `executed \|a\|` much larger than `\|tanh(mean)\|` | the noise dominates: check `std` (capped at 0.3) |
| `grasp onset` gripper close to 7 | detection margin small: lower `grasp.state_min` |
| switch before the vial leaves the table | raise `grasp.lift_cm` |

### Inference / evaluation (`infer_residual.py`)
Runs a learner checkpoint on the arm with the same env, and no learner. The action is deterministic `a = tanh(mean)`
(`--stochastic` samples as in training), and `--checkpoint=none` gives `a = 0` (plain Diffusion baseline).
Results go to `<output_dir>/episodes.csv` plus a summary of the autonomous success rate (success without a takeover).
```bash
python ~/18842-hilserl/infer_residual.py \
  --checkpoint=$HOME/vials/outputs/hilserl_residual_v1/learner_10/checkpoints/0006000 \
  --residual_config=$HOME/18842-hilserl/configs/residual_grasp_env.json --control=ps5 --episodes=10
```
learner_10 analysis (training logs, 2026-12-05): around steps 4000-6000 Q of the actor's actions was ~1.0 and
non-takeover episodes were 5/6 and 5/5 successful. From step 8000 on, `q/pi_max` rose to 1.7 (> max return 1 =
critic overestimation) and success dropped. Step 6000 is the candidate.

### TensorBoard (`sac_tensorboard.py`)
The learner writes `<output_dir>/tensorboard` (every 10 optimisation steps; `--tensorboard_every=N`,
`--tensorboard=false` to turn it off). TensorBoard was installed into the `hilserl` env (`pip install tensorboard`,
2026-12-05, with the user's OK). View during or after training:
```bash
conda activate hilserl
tensorboard --logdir ~/vials/outputs/hilserl_residual_v1        # all runs side by side; open http://localhost:6006
```
| Tag | Meaning |
| --- | --- |
| `train/q/pred_mean`, `pred_max`, `pred_min` | Q(s, a) of replay actions, all critics. Rewards are 0/1, so Q should stay in about [0, 1] |
| `train/q/target_*`, `train/q/td_abs_mean` | TD target r + 0.97 (1 - done) min Q'(s', a') and the critic's error |
| `train/q/ensemble_std` | critic disagreement (high = unsure, often out-of-data actions) |
| `train/q/pi_mean`, `pi_max` | Q of the actor's own actions. Far above `pred_*` = the actor exploits critic errors |
| `train/loss_critic`, `loss_actor`, `loss_temperature`, `*_grad_norm` | losses and gradient norms |
| `train/temperature`, `log_alpha`, `actor/log_prob_mean` | entropy temperature alpha and -entropy |
| `train/actor/abs_tanh_mean/<joint>` | deterministic residual \|tanh(mu)\| |
| `train/actor/abs_action/<joint>` | executed (sampled) residual \|a\| |
| `train/actor/std/<joint>` | pre-tanh std (capped at 0.3). The learner_8 blow-up would show here |
| `train/actor/l2_penalty`, `buffer/online`, `buffer/intervention` | L2 term and replay buffer sizes |
| `episode/episodic_reward`, `success_rate_last10` | per episode (x = episode number) |
| `episode/intervention_rate`, `episode_intervention`, `policy_frequency_hz` | share of human steps, takeover yes/no, actor rate |

The critic and actor losses are copies of LeRobot 0.6.1's `SACAlgorithm` methods plus stats capture (and the L2
term). Re-check them if LeRobot is upgraded.

### Environment notes (new computer, 2026-12-05)
* No C compiler is installed, so LeRobot's `torch.compile` of the DrQ image augmentation failed in the learner.
  `run_learner.py` sets `TORCH_COMPILE_DISABLE=1` when no `cc` / `gcc` / `clang` is found, and the learner then runs
  eagerly.
* The external C922 here is `..._773578AF-video-index0`. `setup_hw.sh` finds both cameras by model.
* `dry_run.py` logs with `force=True`, because an import configures logging first and otherwise nothing is shown.
