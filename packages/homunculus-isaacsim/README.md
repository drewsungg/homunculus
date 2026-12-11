# homunculus-isaacsim

An **NVIDIA Isaac Sim backend** plugin for [homunculus](../../README.md). It implements the same `Backend` interface as upstream's `mujoco` backend so an agent or script can drive Isaac Sim robots through the exact same `homunculus` CLI (`describe`, `observe`, `goal move`, `goal joints`, `goal hand`, `stream`, `stop`, `manage`, `doctor`).

Supported capabilities:
- **Arms & grippers:** `joints.trajectory/1`, `joints.smooth/1`, `gripper.width/1`, `tool.pose.linear/1` (for rigs)
- **Dexterous hands:** `hand.posture/1`
- **Planar base:** `base.planar_velocity/1` (plus core `Runtime`'s automatic closed-loop `base.planar_move/1` / `homunculus goal move`) — supports either a planar carriage (`[base]`) or a free-standing walking base driven by an external TorchScript policy (`[base.walk]`)
- **Cameras:** RGB and aligned metric depth (`homunculus.cameras` specs or existing USD stage cameras), compatible with `homunculus ground clearance`
- **Authoring & world resets:** `world.reset`, `studio.snapshot`, `studio.restore`, `studio.apply_perturbation` (`push`, `move`), `studio.set_camera` / `studio.remove_camera`
- **Upstream & absorbed bodies (`body.toml` / `rig.toml`):** serves single-arm and multi-limb `homunculus.rigs` (e.g., `panda`) by compiling their MJCF/URDF to USD on startup

> **Embodiments & environments stay separate:** This package is robot-agnostic and ships only the generic `franka` demo config (no robot-specific weights or large scenes). Embodiment definitions live in their own absorbable packages/branches (such as `g1-real`), and furnished USD/MuJoCo environments live in [**`drewsungg/homunculus-envs`**](https://github.com/drewsungg/homunculus-envs).

---

## Verified Status

Tested on **Isaac Sim 6.2.0** (Windows 11, RTX 4080, driver 610.88, with the `homunculus` service running in WSL2). Not yet tested on Linux or Isaac Sim 5.x (5.1.0 crashes on NVIDIA 595/610 drivers in `rtx.scenedb.plugin.dll`).

| Target | What was verified |
| --- | --- |
| **Bundled `franka`** (Isaac Sim 6.2) | `goal joints` and `goal gripper`, final errors `< 0.002 rad` and `< 0.002 m` |
| **Upstream `panda` rig** (MJCF → USD, Isaac Sim 6.2) | Holds home, tool-pose goals land within `1 cm`, gripper closes to width, smooth moves finish, wrist + overlay cameras render with metric depth |
| **External humanoid configs in furnished USD scenes** (Isaac Sim 6.2) | Standing, walking, turning, arm/hand goals, RGB + metric depth (`0.47–5.50 m`), `world.reset`, and shove/fall recovery |
| **Stub simulator (`sim=stub`)** | Full protocol, joint/base/`goal move`/hand/camera/rig/snapshot/shutdown-abort path verified on any machine without Isaac Sim or a GPU (`pytest` + `smoke_worker.py`) |

---

## Architecture: Why Two Processes

`homunculus` requires **Python 3.15** (POSIX / WSL). Isaac Sim bundles its own **Python 3.12** (3.11 in 5.x) and cannot be imported into another interpreter. The backend therefore launches a worker under Isaac Sim's Python and communicates over a local TCP socket using newline-delimited JSON (`protocol.py`):

![System architecture showing the homunculus service, Isaac Sim backend, worker process, and homunculus-envs](docs/architecture.svg)

*Outlined boxes are upstream `homunculus`; green boxes and arrows are what this package and external environment/embodiment repos add.*

- `backend.py` owns everything belonging to `homunculus`: control clock, goal trajectories, judges, rig kinematics, and session state.
- `worker.py` + `isaac.py` own the simulator: loading the USD stage, applying joint targets, stepping PhysX, running an optional walking policy, and rendering cameras. (`stub.py` stands in for `isaac.py` in physics-free tests.)
- Worker-side modules (`worker.py`, `protocol.py`, `stub.py`, `isaac.py`) stay Python 3.10-compatible (enforced by AST checks in `tests/`).

---

## Quick Start

Install the plugin into your `homunculus` environment (from the repo root):

```bash
uv pip install -e packages/homunculus-isaacsim
```

### 1. Try without Isaac Sim or a GPU (stub mode)

```bash
homunculus service start --backend isaacsim --backend-arg sim=stub
```

### 2. Verify an Isaac Sim installation directly (no service)

`scripts/smoke_worker.py` exercises the worker wire protocol directly:

```bash
python packages/homunculus-isaacsim/scripts/smoke_worker.py \
  --sim isaac --python /path/to/isaac-sim/python
```

### 3. Start the service with Isaac Sim

```bash
homunculus service start --backend isaacsim \
  --backend-arg python=/path/to/isaac-sim/python.sh
```

`ISAACSIM_PYTHON` can be set instead of `python=`. For a pip install of Isaac Sim, point `python=` at that environment's `python`. First startup can take a few minutes while shaders/assets warm up (`startup_timeout_s`, default `600`).

**Windows Isaac Sim + WSL `homunculus`:** Run the `homunculus` service in WSL and pass [`scripts/wsl-windows-python.sh`](scripts/wsl-windows-python.sh) as `python=` (see comments in that script for setup).

### 4. Run an external robot/environment config

Point `robot=` at any `.toml` robot/scene config (or an absorbed `body.toml` / rig folder):

```bash
homunculus service start --backend isaacsim \
  --backend-arg python=/path/to/isaac-sim/python.sh \
  --backend-arg robot=/path/to/scene_robot.toml \
  --backend-arg gui=true

homunculus doctor
homunculus goal move --forward 1.0 --wait
homunculus goal move --turn -45 --wait
homunculus observe --camera head --save pictures
```

### Backend Options (`--backend-arg key=value`)

| Option | Default | Meaning |
| --- | --- | --- |
| `robot` | `franka` | Bundled config name (`franka`), upstream/absorbed rig name (`panda`, `ur5e`, etc.), or path to a `.toml` / body folder |
| `sim` | `isaac` | `isaac` (real Isaac Sim worker) or `stub` (no physics) |
| `python` | `$ISAACSIM_PYTHON` | Python executable used to launch the worker |
| `gui` | `false` | `true` opens the Isaac Sim viewport window |
| `smooth` | `false` | `true` enables `joints.smooth/1` |
| `authoring` | `false` | `true` enables `studio.snapshot`, `studio.restore`, `studio.apply_perturbation`, and live cameras |
| `scene` | — | Optional task MJCF scene around a rig (with `mount`, `mount_pos`, `mount_quat`) |
| `cameras` | — | Optional `.toml` camera overlay file |
| `clock_mode` | `realtime` | `realtime` or `stepped` |
| `robot_id` | config name | Override advertised target ID |
| `startup_timeout_s` | `600` | Maximum wait for worker startup and initial settle |

---

## Robot & Environment Configs

One generic demo config ships in [`src/homunculus_isaacsim/robots/`](src/homunculus_isaacsim/robots/):
- **`franka`** — Franka Emika Panda arm + gripper on a ground plane

**Robots and environments stay separate.** An environment's `.toml` can start with `extends = "path/to/robot.toml"` (or `extends = "franka"`) and specify only what belongs to the room: `scene`, `ground`, `pose`, and room cameras. Keys overlay table-by-table; setting a table key to `false` removes it.

### TOML Reference

| Key | Meaning |
| --- | --- |
| `extends` | Optional base config: a bundled robot name or a `.toml` path relative to the file |
| `usd` | Robot USD asset (`isaac:/Isaac/...` resolves under Isaac Sim's asset root; otherwise relative path or URL) |
| `prim_path` | Stage prim path for the robot (`articulation` overrides the articulation root if different) |
| `scene` | Optional USD stage to open before spawning the robot (path relative to the config) |
| `pose` | Optional `[x, y, z, yaw_deg]` start pose |
| `physics_dt` | Physics step in seconds (default `0.005`) |
| `ground` | `false` omits the default ground plane |
| `inertia_scale` | Multiplier on authored link inertias (needed for assets authored in wrong units) |
| `velocity_window_s` | Compute joint velocity from travel over this window (`0` uses raw simulator velocities) |
| `settle_wall_s` | Maximum wall seconds spent settling at start/reset (default `150`) |
| `[arm]`, `[arms.<side>]` | `joints`, `home`, optional `max_velocity`, `max_acceleration` |
| `[gripper]` | Sliding finger `joints`, `home`, `speed_m_s` (width = sum of finger positions) |
| `[hands.<side>]` | `joints`, `home`, `max_speed_rad_s`, and `[hands.<side>.postures]` |
| `[base]` | Root `link`, speed limits, `brake_lead_s`, judge tolerances, and carriage `max_force_n` / `max_torque_nm` |
| `[base.walk]` | Replaces carriage with an external TorchScript walking policy (`policy` path relative to config, `joints`, `stance`, `stiffness`, `damping`, `stiff`) |
| `[cameras.<name>]` | Either `prim` (existing USD camera) + `width`/`height`, or a `homunculus.cameras` spec (`parent_frame`, `pos_m`, `look_at_m`, `resolution`, lens, `role`, `depth`) |
| `[view]` | `eye` and `target` for the Isaac Sim GUI window |

*(Joint `lower` and `upper` bounds in TOML are only read by the stub simulator; Isaac Sim reads limits from the USD model.)*

### Carriage vs Walking Base

- **Carriage (`[base]` only):** Pins the root link to planar X/Y slides and a Z turntable with force-limited velocity drives. Walls stop it (`tracking_error`), and it cannot fall.
- **Walking (`[base.walk]`):** Stands free under an external TorchScript policy (referenced by path from the embodiment/scene config, not bundled in this package).
  - The worker tracks a moving reference pose with position/heading error + bias correction to prevent standing drift.
  - Base observations report `height_m`, `tilt_rad`, and `fallen`. A base goal on a fallen robot fails explicitly; `homunculus manage world.reset` stands it back up.

---

## Parity with Upstream's MuJoCo Backend

- **Rigs (`robot=panda` or a `body.toml` folder):** Compiled with MuJoCo on the service side to extract joints, home pose, servo gains, and kinematics (`rig.py`), flattened into one MJCF, and converted to USD inside Isaac Sim via `mujoco-usd-converter` (adding PhysX drives + default lighting). Requires `homunculus`'s `mujoco` extra.
- **Closed-loop `goal move` (`base.planar_move/1`):** Automatically synthesized by core `Runtime` over this backend's `base.planar_velocity/1` stream binding, honoring `[base].brake_lead_s`.
- **Unified cameras & depth:** Supports `homunculus.cameras` specs (`robot` vs `spectator` roles, lens presets, `depth = true`) and `cameras=<file.toml>` overlays. Depth is returned as a float32 `.npy` array in metres along the optical axis (zero outside `depth_range_m`).
- **Tool-pose goals (`tool.pose.linear/1`) & frame transforms:** Solved for single-arm rigs against the rig's MuJoCo model using joint positions measured in Isaac Sim.
- **Task scenes (`scene=<task.xml>`):** Replaces a rig's default props with a task MJCF mounted at `robot_mount` (or `mount`, `mount_pos`, `mount_quat`).
- **Authoring (`authoring=true`):** `studio.snapshot`, `studio.restore` (captures robot, loose rigid bodies, walking controller memory, and clock), `studio.apply_perturbation` (`push` and `move` on `robot` or any loose body prim path), and live `studio.set_camera` / `studio.remove_camera`.

---

## Known Limitations

- **Recovery & rough terrain:** No get-up policy (only `world.reset`), and `[base.walk]` policies are blind to stairs or uneven terrain.
- **Tool-pose goals on USD robots:** Kinematics currently come from a rig's MuJoCo model, so `goal pose` is available for rigs (`panda`, etc.) but not yet for pure USD configs (`franka`).
- **Studio web viewer & task Python hooks:** Studio and task graders/anchors expect an in-process `MjModel`/`MjData`, so they do not run on this backend.
- **Camera capture stalls physics:** `capture()` renders synchronously between steps (`0.2–0.5 s` at `640×480` on RTX 4080; ~`5 s` on first frame). Pinhole `fx` only (no lens distortion or non-square pixels).
- **No tactile/contact sensing** on grippers or hands, no tendon coupling for rigs, and snapshots restore non-robot articulations only as rigid bodies.
- **Deprecated Isaac Sim API:** `isaac.py` uses `isaacsim.core.api`, which Isaac Sim 6.x ships with deprecation notices.

---

## Field Notes: What the Runs Found

<details>
<summary>Hardware, PhysX, and Isaac Sim 6.2 gotchas handled inside the worker</summary>

- **Isaac Sim 5.1.0 + NVIDIA driver 610.88:** Crashes inside `rtx.scenedb.plugin.dll` before user code runs (known 595/610 driver issue). Isaac Sim 6.2.0 starts cleanly on the same driver.
- **Franka 6.2 inertias:** The bundled 6.2 Franka asset has link inertias ~10,000× too small (`~2e-6 kg·m²` on a 2.4 kg link); `inertia_scale = 10000.0` in `franka.toml` fixes joint tracking.
- **Units:** `dof_properties["maxVelocity"]` is reported in rad/s for revolute joints even though USD authors deg/s.
- **`World.step(render=True)` over-stepping:** With a GUI window open, `render=True` advances a full 1/60 s frame (>3 steps at `dt=0.005`), throwing off base velocity scaling. Stepping and rendering are kept strictly separate.
- **Initial 60 s PhysX slowdown:** In furnished scenes (~120+ loose bodies), steps take 250–400 ms for the first minute and then drop to 2–7 ms. The worker steps through this warm-up inside `load` and `reset` so all commands afterward run in real time.
- **USD transform sync overhead:** Writing every physics transform to USD costs ~5 ms/step (more than PhysX itself). The worker disables per-step USD writes and syncs transforms only before rendering.
- **Wrist/finger velocity chatter:** PhysX reports 0.1–0.4 rad/s noise on stationary light joints; `velocity_window_s = 0.05` derives velocity from finite travel so arm goals settle cleanly.
- **Long `world.reset` vs CLI timeout:** Resetting a furnished scene takes ~80 s (exceeding the CLI's 15 s request timeout and 60 s management limit). The backend runs resets asynchronously without stepping physics mid-reset; pass `--timeout 300` on the CLI.
- **Root velocity on `World.reset`:** `World.reset` does not zero a free-standing articulation's root velocity. The worker zeroes root velocity explicitly.
- **Camera warm-up without stepping physics:** Calling `app.update()` with the timeline playing advances PhysX uncounted. Camera warm-up now uses `World.render()` without stepping physics.
- **WSL → Windows socket flake:** A Windows worker occasionally fails its first TCP connect to WSL; the worker retries up to five times.

</details>

---

## Tests

```bash
uv run pytest packages/homunculus-isaacsim/tests
```

All tests pass without Isaac Sim or a GPU:
- End-to-end backend/runtime/`goal move`/rig/snapshot/shutdown-abort tests run against `stub.py`.
- `isaac.py` is exercised against `tests/fake_isaacsim` (matching Isaac Sim module signatures) and AST-checked for Python 3.10 compatibility across all worker files.

For real Isaac Sim verification, run `scripts/smoke_worker.py --sim isaac`.
