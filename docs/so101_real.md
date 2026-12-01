# SO-101 physical hardware backend (`so101_real`)

This branch adds the physical SO-101 hardware backend (`src/homunculus/backends/so101_real.py`)
on top of `v2-core`. It is kept on its own branch so `main` stays robot-agnostic; once split
into a standalone package (for example installed via `homunculus learn so101`), it can register
the same factory through the `homunculus.backends` entry-point group without modifying core.

## Requirements

- macOS with USB serial connection to the SO-101 Feetech STS3215 controller (`/dev/cu.usbmodem*`)
  and external barrel power connected.
- Optional USB wrist camera: `ffmpeg` on `PATH` (`brew install ffmpeg`) for macOS AVFoundation
  capture. Pass `--backend-arg camera=none` to run without a camera.
- Optional `[mujoco]` extra: enables nominal SO-101 forward kinematics (`Observation.transforms`)
  and damped least-squares IK (`tool.pose.linear/1` / `goal pose`). Without MuJoCo, joint and
  gripper control still run with zero external dependencies beyond core `homunculus`.

## Start the service

```sh
homunculus service start --backend so101_real
# Or with explicit options:
homunculus service start --backend so101_real \
  --backend-arg port=/dev/cu.usbmodem58FA0921681 \
  --backend-arg camera=USB2.0_CAM1 \
  --backend-arg torque_limit=750 \
  --backend-arg max_speed_ticks=1200
```

Supported `--backend-arg` options (out-of-range values fail startup immediately):

| Option | Default | Notes |
| --- | --- | --- |
| `port` | auto-detect | Pings servo ID 1 on `/dev/cu.usbmodem*` when omitted |
| `camera` | `USB2.0_CAM1` | AVFoundation device name, or `none` to disable |
| `robot_id` | `so101-real` | Target name (kept verbatim) |
| `calibration` | `$HOMUNCULUS_HOME/calibration/<robot_id>.json` | Optional `RobotCalibration` JSON |
| `baud` | `1000000` | Allowed `9600..2000000` |
| `torque_limit` | `750` | Allowed `100..1000` (75% max torque by default) |
| `max_speed_ticks` | `1200` | Allowed `100..3000` (~1.84 rad/s at 1200) |
| `width`, `height`, `fps` | `640`, `480`, `30` | Camera capture format |

## Safety behavior

- **Torque starts OFF at boot.** On the first motion goal or `homunculus manage torque.on`,
  `Goal_Position` is written to the current measured angle before enabling torque so the arm
  never jumps to a stale register value.
- **Concurrent `arm` (servos 1–5) and `gripper` (servo 6):** arm moves, arm failures, and arm
  stops never release a clamping preload held by `homunculus goal grasp`.
- **Live torque management:** `homunculus manage torque.off` and `torque.on` declare
  `scope="live"`, stopping active motion while keeping your session and `context_id` intact.
- **Fail-closed reads & clean teardown:** failed serial reads suppress open-loop `Goal_Position`
  writes, and `ExitStack` teardown disables torque before closing the serial port and camera.
- **Honest camera grounding:** without a calibrated `cameras.wrist_cam` entry in the
  `RobotCalibration` file, `wrist_cam` reports `calibration="uncalibrated"` with `null`
  intrinsics/pose and refuses `ground project`/`unproject` with `uncalibrated_sensor`.

## Sim-to-real comparison

Run the MuJoCo `so101` rig and `so101-real` side by side with separate service homes, record
paired moves, and compare them with `homunculus diff`:

```sh
homunculus service start so101 --backend-arg smooth=true --home ~/.homunculus/svc-sim
homunculus service start --backend so101_real --home ~/.homunculus/svc-real

homunculus -t so101 session open
homunculus -t so101 goal joints shoulder_pan=0.3 elbow_flex=0.5 --duration 1.5 --wait --save ./trace-sim

homunculus -t so101-real session open
homunculus -t so101-real goal joints shoulder_pan=0.3 elbow_flex=0.5 --duration 1.5 --wait --save ./trace-real

homunculus diff ./trace-sim ./trace-real
```
