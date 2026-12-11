# homunculus-g1-mujoco

CPU-friendly Unitree G1 walking and manipulation backend plugin for [`homunculus`](../../README.md) — the MuJoCo simulator counterpart to `homunculus-g1-real` (`g1-real` branch).

Runs a free-standing Unitree G1 (12-DoF legs under a pure-NumPy 50 Hz LSTM walking policy, dual 7-DoF arms, dual Dex3-1 hands, and a calibrated 640×480 RGB-D head camera) inside headless MuJoCo using the **exact same `homunculus` CLI** (`goal move`, `ground clearance`, `observe`, `doctor`) as the physical robot.

- **Zero PyTorch / zero ONNX Runtime:** runs Unitree's BSD-3-Clause walking actor exported to a 126 KB NumPy archive (`policies/motion.npz`, max error `5.7e-6` vs TorchScript), natively on Python 3.15.
- **CPU Docker & GPU-ready rendering:** physics runs faster than real-time on 1 CPU core; `MUJOCO_GL=egl` uses an NVIDIA GPU when available and falls back automatically to Mesa software EGL (`llvmpipe`) in CPU-only containers (e.g. Harbor / Oddish).
- **Deterministic stepped clock:** pauses physics completely while idle so LLM reasoning pauses never drift, trip the robot, or burn CPU.

---

## Install (`homunculus absorb`)

Install straight into your `homunculus` plugin overlay from this branch (no edits to core `homunculus`):

```bash
homunculus absorb "git+https://github.com/drewsungg/homunculus.git@g1-mujoco#subdirectory=packages/homunculus-g1-mujoco"
```

Or install editable from a local checkout:

```bash
uv pip install -e packages/homunculus-g1-mujoco
```

### Registering as `homunculus absorb g1-mujoco`

To enable short-name installation matching `homunculus absorb g1-edu` (from `g1-real`), add this entry to `src/homunculus/catalog.toml`:

```toml
[bodies.g1-mujoco]
ref = "g1-mujoco"
package = "homunculus-g1-mujoco"
subdirectory = "packages/homunculus-g1-mujoco"
aliases = ["g1-sim", "g1_mujoco", "unitree-g1-mujoco"]
backends = ["g1_mujoco"]
description = "Unitree G1 humanoid in CPU MuJoCo (pure-NumPy walking policy, arms, Dex3-1 hands, RGB-D head camera)"
```

---

## Quickstart (bare floor)

Without a `scene` argument, the plugin automatically loads `unitree_g1/g1_with_hands.xml` from `mujoco-menagerie` onto a flat floor:

```bash
homunculus service start --backend g1_mujoco
homunculus doctor
homunculus ground clearance --camera head
homunculus goal move --forward 0.8 --wait
homunculus goal move --turn 90 --wait
homunculus observe --camera head --save ./obs
homunculus service stop
```

---

## Exposed Resources, Profiles & Sensors

| Target | Profiles / Kind | Notes |
| --- | --- | --- |
| `base` | `base.planar_velocity/1` (`goal`, `stream`) + synthesized `base.planar_move/1` | 50 Hz RL walking controller (`brake_lead_s = 0.12`, full-gait `0.80 s` velocity smoothing when braking/standing); reports upright/fallen/height/tilt |
| `left_arm`, `right_arm` | `joints.trajectory/1`, `joints.smooth/1` | 7-DoF position servos matching `g1-real/body.toml` joint names & limits |
| `left_hand`, `right_hand` | `hand.posture/1` | 7-DoF Dex3-1 hands (`open`, `pinch`, `closed`) |
| `head` | RGB-D `camera` (`640x480` JPEG + aligned float32 `depth.npy`) | Mounted `0.12 m` forward, `0.43 m` up from `torso_link`, pitched `25°` down; publishes `sim_exact` intrinsics and live `world -> base_heading` / `world -> head` transforms for `ground clearance` |

---

## Custom Scenes & Harbor / Oddish Evals

Point `scene` at any compiled `.mjb` or `.xml` environment containing the G1 (or attach the G1 automatically onto a static `.xml` scene):

```bash
homunculus service start \
  --backend g1_mujoco \
  --backend-arg scene=/opt/sim/apartment_2bed_g1.mjb \
  --backend-arg task_config=/opt/sim/task_config.json \
  --backend-arg telemetry=/var/lib/sim/telemetry.json \
  --backend-arg clock_mode=stepped
```

### Backend arguments

| Argument | Default | Description |
| --- | --- | --- |
| `scene` | `None` | Path to a compiled `.mjb` or `.xml` scene (`None` spawns G1 on a bare floor). |
| `policy` | `policies/motion.npz` | Path to a `.npz` walking policy checkpoint (pure-NumPy LSTM actor). |
| `pose` | `0,0,0` | Initial `x,y,yaw_deg` spawn pose (overrides `task_config.robot_pose`). |
| `robot_id` | `g1` | Robot target ID registered with the service. |
| `clock_mode` | `stepped` | `stepped` (advance physics only while active/settling) or `realtime`. |
| `brake_lead_s` | `0.12` | Empirical braking coast lead time forwarded to `base.planar_move/1`. |
| `smooth` | `true` | Expose `joints.smooth/1` C2 quintic trajectories on arm groups. |
| `task_config` | `None` | JSON overlay for initial door hinge angles, freejoint prop poses, and watched rooms/bodies. |
| `telemetry` | `None` | Output JSON path for ground-truth verifier telemetry (falls, pelvis height/tilt, room entries, door hinge deltas, body displacements, camera captures). |
| `g1_xml` | `None` | Custom G1 MJCF XML path (defaults to `mujoco-menagerie`'s `g1_with_hands.xml`). |
| `settle_s` | `0.6` | Initial stance settle duration after load / `world.reset`. |

### Control & Calibration Notes

- **Braking & gait sway:** Unitree's RL walking policy steps in place at zero velocity with an `0.80 s` gait cycle. While standing/braking, `g1_mujoco` averages heading velocity over a full gait period (`0.80 s`) so stepping sway cancels cleanly and `PlanarMoveJudge` settles reliably (`brake_lead_s = 0.12 s`, `stop_speed_m_s = 0.10 m/s`).
- **World reset:** `homunculus manage world.reset` resets MuJoCo state, re-applies `task_config`, clears walking policy LSTM memory, resets telemetry, and re-settles the robot upright.

---

## Development & Tests

```bash
ruff check packages/homunculus-g1-mujoco
ruff format --check packages/homunculus-g1-mujoco
MUJOCO_GL=egl pytest \
  -o "filterwarnings=error" \
  -W "ignore:'__version__' is deprecated:DeprecationWarning" \
  packages/homunculus-g1-mujoco/tests tests/test_move.py
```

## License & Attribution

- Walking policy weights (`policies/motion.npz`) are exported from Unitree Robotics' `unitree_rl_gym` (`BSD-3-Clause`; see [`policies/LICENSE`](src/homunculus_g1_mujoco/policies/LICENSE)).
- Robot model assets are loaded at runtime from `mujoco-menagerie` when running without a precompiled `.mjb`.
