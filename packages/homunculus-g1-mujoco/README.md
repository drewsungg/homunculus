# homunculus-g1-mujoco

CPU-only Unitree G1 walking and manipulation backend plugin for [`homunculus`](../../README.md).

Runs a free-standing Unitree G1 (12-DoF legs under a pure-NumPy 50 Hz LSTM walking policy, dual 7-DoF arms, dual Dex3-1 hands, and a calibrated 640×480 RGB-D head camera) inside headless MuJoCo — on a bare floor out of the box or inside any compiled `.mjb` / `.xml` scene — using the standard `homunculus` CLI (`goal move`, `ground clearance`, `observe`, `doctor`).

## Install (`homunculus absorb`)

Install directly into your `homunculus` plugin overlay from the `g1-mujoco` branch:

```bash
homunculus absorb "git+https://github.com/drewsungg/homunculus.git@g1-mujoco#subdirectory=packages/homunculus-g1-mujoco"
```

*(Once registered in `src/homunculus/catalog.toml`, this shortens to `homunculus absorb g1-mujoco` — matching `homunculus absorb g1-edu` on the `g1-real` branch.)*

Or install editable from a local checkout:

```bash
uv pip install -e packages/homunculus-g1-mujoco
```

## Quickstart (bare floor)

```bash
homunculus service start --backend g1_mujoco
homunculus doctor
homunculus ground clearance --camera head
homunculus goal move --forward 0.8 --wait
homunculus goal move --turn 90 --wait
homunculus observe --camera head --save ./obs
```

## Custom scene & Harbor / Oddish evals

```bash
homunculus service start \
  --backend g1_mujoco \
  --backend-arg scene=/path/to/scene.mjb \
  --backend-arg task_config=/path/to/task_config.json \
  --backend-arg telemetry=/var/lib/sim/telemetry.json \
  --backend-arg clock_mode=stepped
```

### Backend arguments
- `scene`: optional `.mjb` or `.xml` path (default: flat floor + `unitree_g1` from `mujoco-menagerie`).
- `policy`: optional `.npz` LSTM weights path (default: bundled 126 KB BSD-3-Clause Unitree walking policy in `policies/motion.npz`; zero PyTorch / ONNX Runtime required).
- `pose`: initial `x,y,yaw_deg` spawn pose (overrides `task_config.robot_pose`).
- `clock_mode`: `stepped` (default; advances physics deterministically only while executing/settling so LLM thinking pauses never drift) or `realtime`.
- `brake_lead_s`: braking lead time forwarded to `base.planar_move/1` (default `0.12`).
- `task_config`: optional JSON scene overlay (initial door angles, body poses, watched rooms/bodies).
- `telemetry`: optional JSON output path for ground-truth verifier telemetry (falls, tilt, room entries, door hinge deltas, body displacements).

## Tests

```bash
ruff check packages/homunculus-g1-mujoco
ruff format --check packages/homunculus-g1-mujoco
MUJOCO_GL=egl pytest -o "filterwarnings=error" -W "ignore:'__version__' is deprecated:DeprecationWarning" packages/homunculus-g1-mujoco/tests
```
