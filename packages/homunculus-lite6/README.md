# UFactory Lite 6 physical hardware backend (`lite6_real`)

This branch adds a backend for a physical UFactory Lite 6 arm
(`src/homunculus/backends/lite6_real.py`) on top of `so101-real`. Like `so101_real`, it is kept
off `main` so the core stays robot-agnostic; it can later move to its own package and register
the same factory through the `homunculus.backends` entry-point group.

## Requirements

- A Lite 6 controller reachable over Ethernet (default `192.168.1.194`, TCP port 502). On a Mac
  with a USB Ethernet adapter, give the adapter an address on the arm's subnet and, if Wi-Fi uses
  the same subnet, a host route to the arm.
- The app that runs `homunculus` (Terminal, an IDE, an agent host) needs macOS **Local Network**
  permission (System Settings > Privacy & Security > Local Network). Without it every LAN
  connection is refused and the service fails at startup with
  `cannot connect to the Lite 6 controller ... connect socket failed`.
- The `[lite6]` extra, which installs UFactory's official `xarm-python-sdk`. It is imported only
  when this backend starts; without it startup fails with a message naming the extra.
- Optional USB wrist camera: `ffmpeg` on `PATH` (`brew install ffmpeg`). Pass
  `--backend-arg camera=none` to run without it.

MuJoCo is not used. Tool poses, the `tcp` frame and straight-line moves come from the
controller's own forward and inverse kinematics.

## Install and start

```sh
git checkout lite6-real
uv build
uv tool install --python 3.15 --force "dist/homunculus-0.1.0-py3-none-any.whl[lite6]"

homunculus service start --backend lite6_real
homunculus describe
homunculus observe
homunculus observe --camera wrist_cam
homunculus service stop
```

Supported `--backend-arg` options (out-of-range values fail startup immediately):

| Option | Default | Notes |
| --- | --- | --- |
| `ip` | `192.168.1.194` | Controller address |
| `interface` | `auto` | Network interface to pin the controller connection to (macOS), e.g. `en13`. `auto` pins only when two interfaces share the arm's subnet (Wi-Fi and the robot cable both on 192.168.1.x) and picks the one that reaches port 502. `none` leaves routing to the OS |
| `camera` | `USB2.0_CAM1` | AVFoundation device name, or `none` |
| `trim_bottom` | `4` | Rows cut off the bottom of each frame before turning it; the B0454 sends a corrupt green last row in 4:3 modes |
| `camera_rotate` | `0` | `0`, `90`, `180` or `270`, clockwise, applied by ffmpeg. 90 and 270 swap width and height |
| `width`, `height`, `fps` | `1280`, `960`, `30` | Capture format, before rotation. 1280x960 is the sensor's full 4:3 field; 16:9 modes such as 1280x720 crop the top and bottom. Live video runs at `fps` |
| `robot_id` | `lite6-real` | Target name |
| `calibration` | `$HOMUNCULUS_HOME/calibration/<robot_id>.json` | Optional `RobotCalibration` JSON |
| `gripper` | `lite` | `lite`: Gripper Lite operations; `none`: no gripper |
| `max_joint_speed` | `0.5` rad/s | Allowed `0.05..3.14` |
| `max_joint_acc` | `1.5` rad/s² | Allowed `0.1..20` |
| `max_tcp_speed` | `0.1` m/s | Allowed `0.005..0.5` |
| `max_tcp_acc` | `0.5` m/s² | Allowed `0.05..5` |

The mounted Arducam board gives an image turned about 90 degrees. Try
`--backend-arg camera_rotate=90` or `270` and keep the one that looks upright. Camera
calibration intrinsics apply to the rotated image.

## What it offers

- Resource `arm`: `joint1`..`joint6`, radians. Ranges are the SDK's Lite 6 ranges
  (J1, J4, J6 ±360°; J2 ±150°; J3 −3.5°..300°; J5 ±124°). A calibration file may narrow them,
  never widen them.
- `joints.smooth/1` (what `homunculus goal joints NAME=VALUE` uses), `joints.trajectory/1`
  with one segment (`goal joints ... --duration S`), and `tool.pose.linear/1` for the `tcp` in
  `world` (the arm's base frame).
- Each goal is one mode-0 command (`set_servo_angle` or `set_position`, `wait=False`) that the
  controller plans itself. Its speed and acceleration are chosen so the controller's trapezoid
  lasts as long as the runtime's reference and stays within 2.3% (joints) of it, then clamped
  to the `max_*` args. Goals do not replace a running goal; they queue behind it.
- The `arm` sample has `positions`, `velocities` (differences of measured angles), `tool`
  (the controller's FK), `controller_state`, `controller_mode`, `error_code`, `warn_code`,
  `motion_enabled` and, with `gripper=lite`, `gripper_lite: {commanded, measured: false}`.
- Operations (`homunculus manage OP`, operator only): `recover`, `motion.enable`, and with
  `gripper=lite` `gripper.open`, `gripper.close`, `gripper.stop`. The Gripper Lite has no
  feedback, so its state is only ever what was last commanded (`unknown` at startup).
- `wrist_cam`: JPEG frames, `uncalibrated` unless the calibration file has a `wrist_cam` entry
  whose `parent_frame` is `world` or `tcp`.

## Safety behaviour

- **Read-only until asked.** Startup, `describe`, `observe` and shutdown only read state. The
  first motion goal or `manage motion.enable` sends `motion_enable(True)`, `set_mode(0)`,
  `set_state(0)`.
- **Verdicts come from measurements.** The runtime decides every goal from joint angles read
  with `get_servo_angle` (and, for tool goals, the controller's FK of them). The controller
  saying it finished is never enough.
- **Fail closed on faults.** Every reading checks `get_err_warn_code`. A non-zero error or
  warning makes the `arm` sample invalid: running goals fail, the stop cannot be confirmed so
  the resource becomes `faulted`, and no goal is admitted until `manage recover`
  (`clean_error`, `clean_warn`, `set_state(4)`).
- **Stop holds.** `stop` sends `set_state(4)`: the controller drops its queue and holds the arm
  where it is. A later goal re-arms it with `set_mode(0)`, `set_state(0)`.
- **Teardown** stops the arm if this backend enabled it, closes the camera, then disconnects.
  It never sends `motion_enable(False)`; there is deliberately no `motion.disable` operation.
  Use UFactory Studio if you need to switch the motors off.

## Not yet verified on hardware

- That the controller's mode-0 joint move is a synchronized trapezoid driven by the speed and
  acceleration of the joint that moves furthest, as the timing assumes. If it is not, goals fail
  with `path_tolerance_violated` (0.15 rad) rather than move badly.
- How fast a `tool.pose.linear/1` goal that only turns the tool runs: the backend sends at least
  5 mm/s and relies on the controller to scale rotation with it.
- Read latency: each reading is four request/reply calls, so the loop runs at 20 Hz.
