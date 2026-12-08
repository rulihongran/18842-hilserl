# CLAUDE.md — 18842-hilserl

HIL-SERL (human-in-the-loop RL) on an SO-101 arm, on top of a frozen Diffusion policy, for the class task
"pick up the vial and place it in the rack" (CMU 18-842; class guide z4ziad/autonomous_robotics).
GitHub: rulihongran/18842-hilserl (the user pushes). Sibling project: `~/18842-gr00t` (GR00T LoRA).

## Working rules (from the user, keep them)
- **Answer in Chinese.** Short, concrete, with copy-paste commands.
- **Only edit this repo** (`~/18842-hilserl`) and `~/18842-gr00t`. **Never modify** the `lerobot` conda env, any
  site-packages, `~/.bashrc`, or `~/Sim-to-Real-SO-101-Workshop/docker/env`. LeRobot changes = runtime patches here.
- **The user runs every command that moves the arm.** Give commands; never start the actor / leader tools yourself.
- **Before any local test** (mock learner/actor, GPU benchmark) run
  `pgrep -af "run_learner|run_actor|dry_run|leader_follow"` and do not test if something is running: a second learner
  shares gRPC port 50051 (SO_REUSEPORT) and CPU/GPU load slowed a real episode once.
- Commit only when asked; the user pushes. Git identity in this repo: `rulihongran`.
- Ask before big design changes; the user rejected "takeover = failure" (RLIF) for DSRL and wants interventions to be
  learned from, not just penalised.

## Environment
- conda env **`hilserl`** = clone of `lerobot` (LeRobot **0.6.1**) + grpcio + placo (IK) + tensorboard (2026-12-05, user OK);
  rebuilt 2026-12-05 on the new computer. Python: `~/miniforge3/envs/hilserl/bin/python`.
  LeRobot RL code: `~/miniforge3/envs/hilserl/lib/python3.12/site-packages/lerobot/rl/` (actor.py, learner.py, ...).
- Hardware vars come from `source ~/Sim-to-Real-SO-101-Workshop/docker/env`: follower (`stB_robot`), leader (`stB_teleop`),
  ports by /dev/serial/by-id (new computer, 2026-12-05; old one was stC_*). Camera indices there go stale after USB re-enumeration, so override after
  sourcing:
  ```
  export CAMERA_GRIPPER=/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB2.0_CAM1_USB2.0_CAM1-video-index0
  export CAMERA_EXTERNAL=/dev/v4l/by-id/usb-046d_C922_Pro_Stream_Webcam_773578AF-video-index0
  ```
- GPU RTX 5080, 20 CPU cores. Base policy: `~/vials/outputs/diffusion_vials_all_v1_t5/checkpoints/last/pretrained_model`
  (DDIM 10 steps, horizon 64, n_action_steps 32, n_obs_steps 2, 2 cams 640x480, joints use_degrees=false: arm
  -100..100, gripper 0..100). Dataset `autorobo/vials_all_v1` is in the HF cache.
- Outputs: `~/vials/outputs/hilserl_residual_v1/{learner_N,actor_HHMMSS}`, `~/vials/outputs/hilserl_dsrl_v1/`,
  leader thresholds `~/vials/outputs/hilserl_leader_test/thresholds.json`.

## Files
| file | what |
|---|---|
| `leader_follow_test.py` | stand-alone leader tool (`--mode calibrate|detect`); also hosts shared `Leader`, `PolicyRunner`, `make_hardware`, `cleanup`, `torque_off_verified` |
| `leader_intervention.py` | `LeaderIntervention`: leader follows follower (P 20, torque limit 1000, integral gravity comp ki 1 max 10), takeover detection / space |
| `keys.py` | pynput: s success, esc failure, r discard, space takeover, enter start, q quit; `make_input(control)` = Keys or Gamepad; every env config has `control` (keyboard|ps5), scripts take `--control=ps5` (run_actor, dry_run, collect_place_demos, calibrate_reset) |
| `residual_env.py` | `ResidualSO101Env` gym env: 30 Hz ticks, 3 ticks per RL step (10 Hz), cmd = Diffusion + delta*a |
| `dsrl_env.py` | `DSRLSO101Env`: SAC picks 24-dim noise -> fixed orthonormal projection -> DDIM x_T (64x6), 16 ticks per RL step |
| `calibrate_reset.py` | leader teleop, ENTER saves follower pose -> `~/vials/outputs/hilserl_place/reset_pose.json` |
| `place_env.py` | `PlaceSO101Env`: hybrid SAC, placing only (vial in gripper -> rack), no base policy. 5 arm deltas (2 units/step at 10 Hz) + discrete gripper 0 close/1 stay/2 open; reset = random mix of 2 calibrated poses + +-3 noise; gripper switch penalty -0.02 (`discrete_penalty`) |
| `collect_place_demos.py` | human demos for the place task (leader drives from the start, 10 Hz, env-identical obs) -> `~/vials/outputs/hilserl_place/demos/ep_NNN.npz`; gripper ABSOLUTE (cmd + measured), arm as start/end targets: discretisation thresholds and step_scale applied later when converting into the learner's human buffer (converter not written yet) |
| `place_demos.py` | demos npz -> `demos/place_demos.pt` (arm = delta/step_scale from place_env.json, gripper OPEN when cmd > 15, CLOSE when < 12, hysteresis); `load_into()` used by `run_learner.py --demos=<pt>` to preload the human buffer |
| `viz.py` | rerun viewer used by all envs + leader tool: images on a "step" timeline (LeRobot's log_rerun_data logs them static -> frozen camera views) |
| `run_actor.py` / `run_learner.py` | LeRobot 0.6.1 actor / learner with in-memory patches (see below) |
| `residual_init.py` | initial actor std (`--init_std`, default 0.1; `none` = LeRobot's ~1, used for DSRL) |
| `gamepad.py` | PS5 DualSense via evdev; `Keys`-compatible take/peek/clear (O success, X failure, triangle quit, square start, R1 discard, L1 takeover) + `axes()` (left stick x/y, right stick pitch/roll, d-pad up/down z, d-pad RIGHT = gripper open / LEFT = close); `python gamepad.py` = live print |
| `ee_kinematics.py` | `SO101Kinematics`: placo FK on `urdf/so101/so101_kinematics.urdf` (so101_new_calib, meshes stripped), 4-joint DLS IK for x,y,z,pitch; roll = wrist_roll joint (5-DoF arm: no yaw); norm<->rad from the follower calibration |
| `gamepad_intervention.py` | `GamepadIntervention`: PS5 takeover with the LeaderIntervention interface (EE velocity + IK); `python gamepad_intervention.py` = offline self-test |
| `gamepad_ee_teleop.py` | stand-alone gamepad end-effector teleop (`--mode=teleop|fk`); not yet in residual_env |
| `grasp_phase.py` | `GraspDetector`: grasp phase (Diffusion alone grasps inside `reset()`, RL episode = placing); held = cmd<12, state-cmd>6, state>7, still, 0.3 s; then +3 cm FK lift; g / R2 = manual switch |
| `sac_tensorboard.py` | learner patches: residual L2 (actor loss) + TensorBoard `<output_dir>/tensorboard` (Q pred/target/max/min, TD error, alpha, per-joint std/\|a\|, buffers, per-episode reward/success/intervention); critic/actor loss = copies of LeRobot 0.6.1 + capture |
| `infer_residual.py` | run a checkpoint without learner: deterministic tanh(mean) (`--stochastic`, `--checkpoint=none` = Diffusion baseline) -> `<out>/episodes.csv` + autonomous success summary |
| `setup_hw.sh` | `source` it: docker/env + cameras by model (/dev/v4l/by-id) + checks; used by `dry_run_grasp.sh`; README "Daily quick start" = day-to-day commands |
| `dry_run.py`, `torque_off.py` | env without learner; emergency torque off (`python torque_off.py [port]`) |
| `configs/` | `residual_grasp_env.json` (= residual + grasp phase, episode_s 25, control ps5), `train_residual_sac.json`, `residual_env.json(+_mock)`, `train_dsrl_sac.json`, `dsrl_env.json(+_mock)` |

### Runtime patches (do not break them)
- actor: `make_robot_env` -> our env; `make_processors` (no LeRobot teleop, env resizes images with OpenCV);
  `step_env_and_process_transition` stores the EXECUTED action + intervention flag; `push_transitions_to_transport_queue`
  drops `r` episodes; `act_with_policy` hands Ctrl+C to the env; `make_policy` sets the initial std;
  4 torch threads; `os._exit` after cleanup (gRPC threads hang otherwise).
- learner `--residual_l2=<lambda>` (default 0 = off): actor loss + lambda*mean(sum a^2), a = SAMPLED executed action
  (penalising only tanh(mu) let the std explode, learner_8); logs `residual L2` every 200 actor updates (penalty, Q,
  |tanh(mean)|, executed |a|, std). Residual env only. `train_residual_sac.json` std_max 0.3 (was 10).
- learner: no C compiler on this computer -> torch.compile (DrQ augmentation) fails; run_learner sets
  TORCH_COMPILE_DISABLE=1 when no cc/gcc/clang is found.
- learner: empty "offline" buffer = human-intervention buffer (optimize_memory False; saving marks time breaks as
  episode ends, else LeRobot drops them); mixer online-only until >=64 intervention transitions; final checkpoint
  on ONE Ctrl+C; 6 torch threads.

## Commands
Learner (terminal 1, first; new `--output_dir` every run or FileExistsError):
```
conda activate hilserl
python ~/18842-hilserl/run_learner.py --config_path=$HOME/18842-hilserl/configs/train_residual_sac.json \
  --output_dir=$HOME/vials/outputs/hilserl_residual_v1/learner_N
```
Actor (terminal 2, after "Starting learner thread"; source env + camera exports first):
```
python ~/18842-hilserl/run_actor.py --config_path=$HOME/18842-hilserl/configs/train_residual_sac.json \
  --residual_config=$HOME/18842-hilserl/configs/residual_env.json \
  --output_dir=$HOME/vials/outputs/hilserl_residual_v1/actor_$(date +%H%M%S)
```
Place (hybrid SAC): `train_place_sac.json` (action shape 5, num_discrete_actions 3) + `--place_config=.../configs/place_env.json`,
same `--init_std` on BOTH (e.g. 0.3); `residual_init.py` also gives the discrete critic a +0.05 STAY bias at init
(argmax gripper has no exploration). Outputs `~/vials/outputs/hilserl_place_v1/`.
Place step_scale is 3 (demos: scale 2 clipped 13% of shoulder_lift steps, 3 -> 2.4% overall). 10 demos (ep_001-010,
405 transitions; ep_000 = old collector, gripper never opens, skipped) -> learner `--demos=$HOME/vials/outputs/hilserl_place/demos/place_demos.pt`.
DSRL: `train_dsrl_sac.json` + `--dsrl_config=.../configs/dsrl_env.json` instead of `--residual_config`, and
`--init_std=none` on BOTH. Mock test: `*_mock.json` env configs, `--policy.online_step_before_learning=4`.
Stop: actor first (`q` or ONE Ctrl+C, wait for `follower torque OFF (verified)`), then learner (ONE Ctrl+C, wait for
`final checkpoint saved`). A second Ctrl+C force-exits LeRobot and the replay buffer save is lost.
Leader calibration (thresholds for auto takeover):
`python leader_follow_test.py --mode=calibrate --policy=<diffusion path> --duration=60`.

## Current settings
- Residual: delta [3,3,3,3,3,6]; SAC gaussian_actor, resnet10 frozen encoder, 128x128 images, batch 256, utd 2,
  discount 0.97, temperature_init 1e-4, target_entropy -12, init std 0.1, learning after 100 transitions.
- `takeover` in env configs: `leader` (default) | `gamepad` | `none`. `residual_grasp_env.json` uses `gamepad`
  (user, 2026-12-05: the leader must not move): leader never connected; L1 = takeover, sticks = EE velocity via
  IK (`gamepad_intervention.py`, 5 cm/s, starts at the last command = no jump). Works on the real arm (2026-12-05).
- Intervention: `auto_takeover false`, `allow_handback false` = only space takes over, human keeps control until the
  episode ends. Human steps are stored with action = clip((leader - base)/delta, -1, 1), is_intervention true.
- DSRL: noise_dim 24, noise_bound 1.0, 16 ticks/step (~1.9 Hz), discount 0.99, target_entropy 0, temp 0.01,
  learning after 300 transitions; takeover currently = episode failure (reward 0, human part not stored) — the user
  does NOT want this; proposed alternative not built yet: invert human action chunks into noise w* by optimising
  through DDIM, store as intervention transitions.

- Grasp phase (2026-12-05, `grasp_phase: true`): thresholds from vials_all_v1 (621 demos): empty closed gripper
  state p99 4.1, holding p1-p99 10.8-19.0; detector replay switches in 586/621 demos at p50 7.4 s (~40% of the
  episode), still holding 1 s later 99.5%. Station B (t5 Diffusion, 2026-12-05): onset gripper 11.1 (cmd 1.3),
  auto switch in 2/2 episodes after 7.4-7.6 s at lift 3.4-3.5 cm (empty-close value on B not yet measured).
  Takeover during the grasp phase: human keeps control until g / R2, then hand_back + Diffusion reset.

## Lessons learned (facts measured here)
- Torch default threads in both learner and actor -> oversubscription: Diffusion 60-170 ms/tick, learner 2-4 opt/s.
  With 4/6 threads: Diffusion ~1.5 ms/tick (chunk generation ~60 ms every chunk), learner ~23 opt/s, actor 10 Hz.
- Env ticks run on a fixed 30 Hz clock so the actor's ~35 ms outside `step()` is absorbed; per-episode
  `episode N timing:` log shows where time goes.
- rerun must start BEFORE cameras open (a viewer spawned later inherits camera fds and keeps /dev/videoN busy).
  rerun gets half-size JPEGs; "Exceeded gRPC proxy server memory limit" is harmless.
- Auto takeover thresholds calibrated without RL noise give false takeovers (wrist_roll threshold 4.7 is the
  smallest); hence space-only takeover now.
- learner_5 (residual): after ~1800 steps the residual mean saturated at |a|~0.95-0.99 on all joints (+-3 units
  constant offset) -> worse + jitter. Causes: human labels clipped to +-1 (46% of data), only-success data (bad
  episodes discarded with r instead of esc), high updates per sample. Episodes 3-5 were best = pure Diffusion.
  Fix ideas offered, not done: L2 penalty on residual mean, takeover handling, DAgger fine-tune of the Diffusion.
- DSRL noise test (vials dataset, error vs demo / jerk): iid 7.6/0.14; noise shared over time (paper's pi0 trick)
  27-57 (broken); 24-dim projection bound 1.0 any value 6.5-7.0/0.13-0.19; bound 1.5 corners jerk 8-10.
  Different noise changes the chunk by only ~1.6 units on average.
- Gamepad (2026-12-05): Bluetooth was rfkill soft-blocked on station B (unblocked bluetooth only, Wi-Fi still
  blocked); CLI pairing via piped bluetoothctl hangs (desktop agent owns pairing) -> pair from GUI Settings. USB port
  3-9 gave `error -71` drop-outs; port 3-11 works. Wired DualSense = event21, readable via uaccess ACL.
- learner_8 (grasp phase + L2 on tanh(mu) only, 29 episodes, 2026-12-05): good until ~ep 20 (|da| 0.10-0.18), then
  shaking: pre-tanh std 0.02 (step 2000) -> 4-6 (step 4000) on arm joints while |tanh(mu)| ~0.12; alpha frozen ~5e-5
  (temperature_init 1e-4 -> tiny gradient). Fix: L2 on sampled action + std_max 0.3. Step-2000 ckpt = best state.
- learner_10 (fixed L2 + std cap, 50 eps, 2026-12-05): std stayed 0.001-0.008; q/pi_max ~1.0 at steps 4000-6000,
  1.65-1.73 from 8000 (overestimation, success dropped). Chosen checkpoint: learner_10/0006000.
- Leader is 5 V (weak); follower 12 V. Cleanup turns torque off with verification; a 2nd Ctrl+C during cleanup skips
  the move home and turns torque off immediately (support the arm).

## Status (2026-12-05)
Gamepad EE teleop written, tested offline only (IK round trip, fake robot loop); not yet on the arm, FK not yet
checked against a ruler. Next: real-arm test, then gamepad as intervention device in residual_env.
Residual pipeline runs on the real arm at ~9-10 Hz; it has not converged (see learner_5). DSRL implemented and
tested with mock hardware + real Diffusion offline, not yet on the arm. Possible next steps: residual L2 penalty /
better intervention labels, DSRL with noise inversion of human actions, DAgger on the Diffusion, `eval_residual.py`.
