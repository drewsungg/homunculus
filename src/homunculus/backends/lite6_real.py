"""Real UFactory Lite 6 backend for homunculus: the official xArm SDK over Ethernet + macOS AVFoundation wrist camera.

Serve directly or as a background daemon:

    homunculus service start --backend lite6_real
    homunculus serve --backend lite6_real --backend-arg ip=192.168.1.194

Needs the `[lite6]` extra (`xarm-python-sdk`), imported only when this backend starts.

Optional --backend-arg flags:
    ip=192.168.1.194              (controller address; the SDK talks TCP port 502)
    camera=USB2.0_CAM1            (AVFoundation device name, or 'none' to disable)
    camera_rotate=0               (0|90|180|270, clockwise, applied by ffmpeg before anything sees the image)
    width=1280 height=960 fps=30  (camera capture format, before rotation)
    robot_id=lite6-real           (default: lite6-real)
    calibration=/path/to/cal.json (optional RobotCalibration JSON; default $HOMUNCULUS_HOME/calibration/<robot_id>.json)
    gripper=lite                  (lite: UFactory Gripper Lite open/close/stop operations; none: no gripper)
    gripper_pulse_s=0             (seconds to energize the gripper; 0 keeps it energized until stop)
    max_joint_speed=0.5           (rad/s, 0.05..3.14)
    max_joint_acc=1.5             (rad/s^2, 0.1..20)
    max_tcp_speed=0.1             (m/s, 0.005..0.5)
    max_tcp_acc=0.5               (m/s^2, 0.05..5)

Safety defaults:
- Connecting reads state only. Motion stays disabled until the first motion goal or `manage motion.enable`, which
  send motion_enable(True), set_mode(0), set_state(0) in that order.
- Every goal is one position-mode (mode 0) command, planned by the controller. Its speed and acceleration are chosen
  so the controller's trapezoid tracks the runtime's reference, and are always clamped to the backend args above.
- `Runtime` owns every verdict (`reports_goal_samples = False`) and decides it from joint angles measured with
  get_servo_angle (and, for tool goals, the controller's forward kinematics of those angles), never from time.
- Every reading checks the controller's error and warning codes. A non-zero code makes every sample invalid, which
  fails running goals and refuses new ones until an operator runs `manage recover`.
- stop() sends set_state(4): the controller drops its command queue and holds the arm where it is.
- Service shutdown (`ExitStack` teardown) stops the arm if this backend enabled it, closes the camera, then
  disconnects. It never disables the motors.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import math
import secrets
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import warnings
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from ..kinematics import load_calibration, resolve_transform
from ..models import (
    BackendInfo,
    CameraImage,
    ClockInfo,
    Contract,
    FrameTransform,
    JointLimit,
    JointTrajectoryGoal,
    JointTrajectoryLimits,
    OperationSpec,
    ProfileBinding,
    RobotCalibration,
    RobotError,
    Sample,
    SensorInfo,
    ToolPoseGoal,
    ToolPoseLimits,
)
from ..profiles import ActivityStatus, PosePath, Reading, Trapezoid
from ..runtime import (
    Backend,
    BackendFacts,
    Clock,
    Feedback,
    Frame,
    ResourceSpec,
    StartupError,
    SystemClock,
)
from ..smooth import MODE0_SMOOTH_SHAPE, JointSmoothGoal, JointSmoothLimits, solve_smooth

log = logging.getLogger(__name__)

PERIOD_S = 0.05  # 20 Hz: each reading is four request/reply round trips to the controller
VIDEO_FPS = 15.0

# XCONF.Robot.Type.XARM6_X9 in xarm-python-sdk: what a Lite 6 controller reports as its device type.
LITE6_DEVICE_TYPE = 9

JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
# Joint ranges in radians, copied from xarm-python-sdk 1.18.11 XCONF.Robot.JOINT_LIMITS[6][XARM6_X9]. They agree with
# the Lite 6 manual: J1, J4, J6 +-360 deg; J2 +-150 deg; J3 -3.5..300 deg; J5 +-124 deg. A calibration file may narrow
# them, never widen them.
JOINT_RANGES: tuple[tuple[float, float], ...] = (
    (-2 * math.pi, 2 * math.pi),
    (-2.6179938779914944, 2.6179938779914944),
    (-0.061086523819801536, 5.235987755982989),
    (-2 * math.pi, 2 * math.pi),
    (-2.1642082724729685, 2.1642082724729685),
    (-2 * math.pi, 2 * math.pi),
)

# Controller states (XArmAPI.get_state): 1 moving, 2 sleeping (ready, idle), 3 paused, 4 stopped, 5 stopped (other).
_MOVING_STATES = (1, 3)
_STOPPED_STATES = (4, 5)

# A rest-to-rest reference of duration T over a distance D is followed by one controller trapezoid of the same
# duration T whose acceleration is K * D / T^2. These K keep the trapezoid's speed and acceleration at or below the
# reference's peaks (so within the binding's limits) and minimise the largest gap between the two paths:
# - joints.smooth/1 quintic (peak speed 1.875 D/T, peak acceleration 5.77 D/T^2): K = 4.02 gives speed 1.875 D/T
#   and stays within 2.3% of D of the reference.
# - joints.trajectory/1 and tool.pose.linear/1 cubic (peak speed 1.5 D/T, acceleration 6 D/T^2): K = 4.86 gives
#   speed 1.41 D/T and stays within 0.8% of D.
_CUBIC_K = 4.86


def rpy_to_xyzw(roll: float, pitch: float, yaw: float) -> list[float]:
    """xArm roll/pitch/yaw (fixed X, then Y, then Z: R = Rz(yaw) Ry(pitch) Rx(roll)) as an xyzw quaternion."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def xyzw_to_rpy(q: Sequence[float]) -> tuple[float, float, float]:
    x, y, z, w = q
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


class XArmLike(Protocol):
    """The part of xarm.wrapper.XArmAPI this backend uses. Units: radians, millimetres."""

    @property
    def device_type(self) -> int: ...
    @property
    def axis(self) -> int: ...
    @property
    def mode(self) -> int: ...
    @property
    def connected(self) -> bool: ...

    def get_version(self) -> tuple[int, str]: ...
    def get_state(self) -> tuple[int, int]: ...
    def get_err_warn_code(self) -> tuple[int, list[int]]: ...
    def get_servo_angle(
        self, servo_id: int | None = None, is_radian: bool | None = None
    ) -> tuple[int, list[float]]: ...
    def get_position(self, is_radian: bool | None = None) -> tuple[int, list[float]]: ...
    def get_inverse_kinematics(
        self, pose: list[float], input_is_radian: bool | None = None, return_is_radian: bool | None = None
    ) -> tuple[int, list[float]]: ...
    def motion_enable(self, enable: bool = True) -> int: ...
    def set_mode(self, mode: int = 0) -> int: ...
    def set_state(self, state: int = 0) -> int: ...
    def set_servo_angle(self, **kwargs: Any) -> int: ...
    def set_position(self, **kwargs: Any) -> int: ...
    def clean_error(self) -> int: ...
    def clean_warn(self) -> int: ...
    def open_lite6_gripper(self, sync: bool = True) -> int: ...
    def close_lite6_gripper(self, sync: bool = True) -> int: ...
    def stop_lite6_gripper(self, sync: bool = True) -> int: ...
    def connect(self) -> None: ...
    def disconnect(self) -> None: ...


class _CameraSource(Protocol):
    device: str
    width: int
    height: int

    def latest(self, timeout_s: float = 3.0) -> tuple[bytes, float]: ...


# macOS IP_BOUND_IF: pins a socket to one network interface whatever the routing table says.
_IP_BOUND_IF = 25


def _ifconfig_ipv4() -> list[tuple[str, int, int]]:
    """(interface, address, netmask) for every IPv4 address `ifconfig` lists."""
    try:
        out = subprocess.run(
            [shutil.which("ifconfig") or "/sbin/ifconfig"], capture_output=True, text=True, timeout=5, check=True
        ).stdout
    except OSError, subprocess.SubprocessError:
        return []
    found: list[tuple[str, int, int]] = []
    name = ""
    for line in out.splitlines():
        if line and not line[0].isspace():
            name = line.split(":", 1)[0]
            continue
        parts = line.split()
        if len(parts) >= 4 and parts[0] == "inet" and parts[2] == "netmask":
            addr = int.from_bytes(socket.inet_aton(parts[1]), "big")
            found.append((name, addr, int(parts[3], 16)))
    return found


def _reaches(interface: str, ip: str, timeout_s: float = 1.0) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.IPPROTO_IP, _IP_BOUND_IF, socket.if_nametoindex(interface))
        probe.settimeout(timeout_s)
        try:
            probe.connect((ip, 502))
        except OSError:
            return False
        return True


def _pick_interface(ip: str, requested: str) -> str | None:
    """The interface to pin the controller connection to, or None to leave routing to the OS.

    Pinning matters when two interfaces share the arm's subnet (Wi-Fi and the robot cable both on
    192.168.1.x): the OS then sends everything for that subnet out of the primary one, Wi-Fi.
    """
    if requested in ("none", "off"):
        return None
    if sys.platform != "darwin":
        if requested != "auto":
            raise StartupError("lite6_real backend option interface= only works on macOS")
        return None
    if requested != "auto":
        try:
            socket.if_nametoindex(requested)
        except OSError:
            raise StartupError(
                f"lite6_real backend option interface={requested!r}: no such network interface"
            ) from None
        return requested
    target = int.from_bytes(socket.inet_aton(ip), "big")
    candidates = [name for name, addr, mask in _ifconfig_ipv4() if mask and addr & mask == target & mask]
    if len(candidates) < 2:
        return None
    return next((name for name in candidates if _reaches(name, ip)), None)


class _BoundSocketModule:
    """Stands in for the `socket` module inside the SDK so every IPv4 TCP socket it opens is pinned."""

    def __init__(self, interface: str) -> None:
        self._index = socket.if_nametoindex(interface)

    def __getattr__(self, name: str) -> Any:
        return getattr(socket, name)

    def socket(self, family: int = socket.AF_INET, type: int = socket.SOCK_STREAM, *args: Any) -> socket.socket:
        sock = socket.socket(family, type, *args)
        if family == socket.AF_INET:
            sock.setsockopt(socket.IPPROTO_IP, _IP_BOUND_IF, self._index)
        return sock


@contextlib.contextmanager
def _open_xarm(ip: str, interface: str | None = None) -> Iterator[XArmLike]:
    """Connect with the official SDK, check it is a Lite 6, and disconnect when the block ends."""
    try:
        with warnings.catch_warnings():
            # The SDK has invalid escape sequences that Python 3.12+ warns about while compiling it.
            warnings.simplefilter("ignore", SyntaxWarning)
            from xarm.core.comm import socket_port
            from xarm.wrapper import XArmAPI
    except ImportError:
        raise StartupError(
            "lite6_real needs UFactory's xarm-python-sdk: install homunculus with the [lite6] extra, "
            'for example `uv tool install --python 3.15 "homunculus[lite6] @ ..."`'
        ) from None
    via = f" over {interface}" if interface else ""
    with contextlib.ExitStack() as stack:
        if interface is not None:
            stack.callback(setattr, socket_port, "socket", socket_port.socket)
            socket_port.socket = _BoundSocketModule(interface)
        arm = XArmAPI(ip, is_radian=True, do_not_open=True)
        stack.callback(arm.disconnect)
        try:
            arm.connect()
        except Exception as error:
            raise StartupError(f"cannot connect to the Lite 6 controller at {ip}:502{via}: {error}") from error
        if not arm.connected:
            raise StartupError(f"cannot connect to the Lite 6 controller at {ip}:502{via}")
        if arm.device_type != LITE6_DEVICE_TYPE or arm.axis != 6:
            raise StartupError(
                f"the controller at {ip} reports device_type={arm.device_type} axis={arm.axis}; "
                f"lite6_real only drives a Lite 6 (device_type={LITE6_DEVICE_TYPE}, 6 axes)"
            )
        yield arm


class _FFmpegCamera:
    """One capture process shared by snapshots and video, started by the first request."""

    IDLE_S = 2.0
    STALE_S = 2.0
    STARTUP_S = 6.0

    def __init__(self, device: str, width: int, height: int, fps: int, clock: Clock, command: list[str]) -> None:
        self.device, self.width, self.height, self.fps = device, width, height, fps
        self._clock = clock
        self._command = command
        self._condition = threading.Condition()
        self._requested_until = 0.0
        self._closing = False
        self._latest: tuple[bytes, float] | None = None
        self._error: str | None = None
        self._thread = threading.Thread(target=self._reader, name="lite6-camera")

    def __enter__(self) -> _FFmpegCamera:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        self._thread.join()

    def _reader(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closing or self._requested_until > self._clock.now())
                if self._closing:
                    return
            try:
                with (
                    tempfile.TemporaryFile() as stderr,
                    subprocess.Popen(self._command, stdout=subprocess.PIPE, stderr=stderr, bufsize=0) as proc,
                ):
                    try:
                        self._read_frames(proc)
                    except OSError as error:
                        stderr.seek(max(0, stderr.seek(0, 2) - 1024))
                        detail = stderr.read().decode(errors="replace").strip()
                        if detail:
                            raise OSError(f"{error}: {detail}") from error
                        raise
                    finally:
                        if proc.poll() is None:
                            proc.kill()
            except OSError as error:
                with self._condition:
                    self._error = str(error)
                    self._latest = None
                    self._requested_until = 0.0
                    self._condition.notify_all()

    def _read_frames(self, proc: subprocess.Popen[bytes]) -> None:
        stdout = proc.stdout
        if stdout is None:
            raise RuntimeError("ffmpeg stdout was not piped")
        buf = bytearray()
        last_frame = self._clock.now()
        got_frame = False
        while True:
            with self._condition:
                now = self._clock.now()
                if self._closing or now >= self._requested_until:
                    self._latest = None
                    self._condition.notify_all()
                    return
            stale_limit = self.STALE_S if got_frame else self.STARTUP_S
            if now - last_frame >= stale_limit:
                raise OSError(f"camera {self.device!r} stopped delivering fresh frames")
            ready, _, _ = select.select([stdout], [], [], 0.2)
            if not ready:
                continue
            chunk = stdout.read(65536)
            if not chunk:
                raise OSError(f"ffmpeg ended the stream for {self.device!r}")
            buf.extend(chunk)
            while True:
                start = buf.find(b"\xff\xd8")
                if start < 0:
                    del buf[:-1]  # Keep a possible JPEG marker split across reads.
                    break
                del buf[:start]
                end = buf.find(b"\xff\xd9", 2)
                if end < 0:
                    break
                frame = bytes(buf[:end + 2])
                del buf[:end + 2]
                got_frame = True
                last_frame = self._clock.now()
                with self._condition:
                    self._latest = (frame, last_frame)
                    self._condition.notify_all()

    def latest(self, timeout_s: float | None = None) -> tuple[bytes, float]:
        with self._condition:
            self._error = None
            wait_s = (self.STARTUP_S if self._latest is None else 3.0) if timeout_s is None else timeout_s
            self._requested_until = self._clock.now() + max(self.IDLE_S, wait_s)
            self._condition.notify_all()
            self._condition.wait_for(
                lambda: self._closing or self._error is not None or (
                    self._latest is not None and self._clock.now() - self._latest[1] < self.STALE_S
                ),
                timeout=wait_s,
            )
            if self._error is not None:
                raise RobotError("backend_error", self._error)
            if self._latest is None or self._clock.now() - self._latest[1] >= self.STALE_S or self._closing:
                raise RobotError("backend_error", f"camera {self.device!r} has no fresh frame")
            self._requested_until = self._clock.now() + self.IDLE_S
            return self._latest


# ffmpeg filters that turn the sensor image clockwise by the given angle.
_ROTATE_FILTERS = {90: "transpose=1", 180: "hflip,vflip", 270: "transpose=2"}


def ffmpeg_camera_command(
    ffmpeg: str, device: str, width: int, height: int, fps: int, rotate: int, trim_bottom: int = 0
) -> list[str]:
    # The B0454 sends a corrupt (solid green) last row in its 4:3 modes, so the bottom rows can be cut
    # before the image is turned.
    filters = ([f"crop=iw:ih-{trim_bottom}:0:0"] if trim_bottom else []) + ([_ROTATE_FILTERS[rotate]] if rotate else [])
    rotation = ["-vf", ",".join(filters)] if filters else []
    return [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "avfoundation",
        "-framerate",
        str(fps),
        "-video_size",
        f"{width}x{height}",
        "-i",
        f"{device}:none",
        *rotation,
        "-f",
        "mjpeg",
        "-q:v",
        "5",
        "-",
    ]


def _ffmpeg_camera(
    device: str, width: int, height: int, fps: int, rotate: int, clock: Clock, trim_bottom: int
) -> _FFmpegCamera:
    if sys.platform != "darwin":
        raise StartupError(f"lite6_real camera capture currently supports macOS only (got {sys.platform!r})")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise StartupError("ffmpeg is required for the Lite 6 wrist camera (install with `brew install ffmpeg`)")
    cmd = ffmpeg_camera_command(ffmpeg, device, width, height, fps, rotate, trim_bottom)
    kept_h = height - trim_bottom
    out_w, out_h = (kept_h, width) if rotate in (90, 270) else (width, kept_h)
    return _FFmpegCamera(device, out_w, out_h, fps, clock, cmd)


@dataclass(frozen=True)
class _ArmMove:
    """One controller move in flight. `duration_s` is the reference's length: until then the goal is executing."""

    activity_id: str
    started_s: float
    duration_s: float


@dataclass(frozen=True)
class _JointSegment:
    target: list[float]
    duration_s: float
    blend_radius_rad: float | None = None


@dataclass(frozen=True)
class _Reading:
    positions: list[float]
    tool_mm_rad: list[float]
    state: int
    error_code: int
    warn_code: int


def _parse_int_arg(name: str, raw: str, *, low: int, high: int) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise StartupError(f"lite6_real backend option {name}={raw!r} must be an integer") from None
    if not low <= value <= high:
        raise StartupError(f"lite6_real backend option {name}={value} is out of range ({low}..{high})")
    return value


def _parse_float_arg(name: str, raw: str, *, low: float, high: float) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise StartupError(f"lite6_real backend option {name}={raw!r} must be a number") from None
    if not (math.isfinite(value) and low <= value <= high):
        raise StartupError(f"lite6_real backend option {name}={value:g} is out of range ({low:g}..{high:g})")
    return value


def robots(
    ip: str = "192.168.1.194",
    interface: str = "auto",
    camera: str = "USB2.0_CAM1",
    camera_rotate: str = "0",
    trim_bottom: str = "4",
    width: str = "1280",
    height: str = "960",
    fps: str = "30",
    robot_id: str = "lite6-real",
    calibration: str = "",
    gripper: str = "lite",
    gripper_pulse_s: str = "0",
    max_joint_speed: str = "0.5",
    max_joint_acc: str = "1.5",
    max_tcp_speed: str = "0.1",
    max_tcp_acc: str = "0.5",
) -> dict[str, Backend]:
    """What `--backend lite6_real` serves."""
    rotate = _parse_int_arg("camera_rotate", camera_rotate, low=0, high=270)
    if rotate not in (0, 90, 180, 270):
        raise StartupError(f"lite6_real backend option camera_rotate={rotate} must be 0, 90, 180 or 270")
    if gripper not in ("lite", "none"):
        raise StartupError(f"lite6_real backend option gripper={gripper!r} must be 'lite' or 'none'")
    limits = {
        "max_joint_speed": _parse_float_arg("max_joint_speed", max_joint_speed, low=0.05, high=math.pi),
        "max_joint_acc": _parse_float_arg("max_joint_acc", max_joint_acc, low=0.1, high=20.0),
        "max_tcp_speed": _parse_float_arg("max_tcp_speed", max_tcp_speed, low=0.005, high=0.5),
        "max_tcp_acc": _parse_float_arg("max_tcp_acc", max_tcp_acc, low=0.05, high=5.0),
    }
    trim = _parse_int_arg("trim_bottom", trim_bottom, low=0, high=64)
    width_int = _parse_int_arg("width", width, low=64, high=4096)
    height_int = _parse_int_arg("height", height, low=64, high=4096)
    fps_int = _parse_int_arg("fps", fps, low=1, high=120)
    pulse = _parse_float_arg("gripper_pulse_s", gripper_pulse_s, low=0, high=5)
    cam_name = None if camera.strip().lower() in ("", "none", "off", "false") else camera.strip()
    cal_path = Path(calibration).expanduser().resolve() if calibration.strip() else None
    clock = SystemClock()
    with contextlib.ExitStack() as stack:
        arm = stack.enter_context(_open_xarm(ip.strip(), _pick_interface(ip.strip(), interface.strip())))
        cam = (
            stack.enter_context(_ffmpeg_camera(cam_name, width_int, height_int, fps_int, rotate, clock, trim))
            if cam_name is not None
            else None
        )
        backend = Lite6RealBackend(
            clock,
            arm,
            ip=ip.strip(),
            robot_id=robot_id,
            camera=cam,
            camera_rotate=rotate,
            calibration_path=cal_path,
            gripper=gripper == "lite",
            gripper_pulse_s=pulse,
            **limits,
        )
        backend.adopt(stack.pop_all())
    return {robot_id: backend}


class Lite6RealBackend(Backend):
    reports_goal_samples = False

    def __init__(
        self,
        clock: Clock,
        arm: XArmLike,
        *,
        ip: str = "192.168.1.194",
        robot_id: str = "lite6-real",
        camera: _CameraSource | None = None,
        camera_rotate: int = 0,
        calibration_path: Path | None = None,
        gripper: bool = True,
        gripper_pulse_s: float = 0,
        max_joint_speed: float = 0.5,
        max_joint_acc: float = 1.5,
        max_tcp_speed: float = 0.1,
        max_tcp_acc: float = 0.5,
    ) -> None:
        self._clock = clock
        self._arm = arm
        self._ip = ip
        self._robot_id = robot_id
        self._camera = camera
        self._camera_rotate = camera_rotate
        self._gripper = gripper
        self._gripper_pulse_s = gripper_pulse_s
        self._max_joint_speed = max_joint_speed
        self._max_joint_acc = max_joint_acc
        self._max_tcp_speed = max_tcp_speed
        self._max_tcp_acc = max_tcp_acc
        self._instance = secrets.token_hex(4)
        self._world_id = f"{robot_id}-{self._instance}"
        self._started_host = clock.now()
        self._last = self._started_host
        self._time = 0.0
        # What close() runs. adopt() adds the camera and connection that robots() opened, released after this stop.
        self._stack = contextlib.ExitStack()

        self._calibration, self._calibration_sha = load_calibration(robot_id, calibration_path)
        self._low, self._high = self._joint_ranges(self._calibration)
        cam_cal = self._calibration.cameras.get("wrist_cam") if self._calibration else None
        if cam_cal is not None and cam_cal.parent_frame not in ("world", "tcp"):
            raise StartupError(
                f"calibrated camera wrist_cam is mounted on {cam_cal.parent_frame!r}; "
                "lite6_real knows the frames 'world' and 'tcp' (the controller's tool centre point)"
            )

        code, version = arm.get_version()
        if code != 0:
            raise StartupError(f"the Lite 6 controller at {ip} did not report its firmware version (code {code})")
        self._firmware = version
        self._enabled = False  # whether this backend has sent motion_enable/set_mode(0)/set_state(0)
        self._gripper_command = "unknown"  # what was last sent; the Gripper Lite reports nothing back
        self._gripper_off_at: float | None = None
        self._motion: _ArmMove | None = None
        self._still_for = 0.0
        self._fault: str | None = None
        self._transforms_lock = threading.Lock()
        self._latest_transforms: list[FrameTransform] = []

        first = self._read()
        if first is None:
            raise StartupError(f"failed initial state read from the Lite 6 controller at {ip}")
        self._reading = first
        self._positions = list(first.positions)
        self._velocities = [0.0] * len(JOINTS)
        self._latest_transforms = self._transforms(first)
        self._reconnect: float | Future[None] | Literal["recover"] | None = None
        self._connections = self._stack.enter_context(
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="lite6-connect")
        )
        self._stack.callback(self._safe_stop)

        joint_limits = [
            JointLimit(
                name=name,
                unit="rad",
                min_position=low,
                max_position=high,
                max_velocity=max_joint_speed,
                max_acceleration=max_joint_acc,
            )
            for name, low, high in zip(JOINTS, self._low, self._high, strict=True)
        ]
        self._trajectory_limits = JointTrajectoryLimits(
            profile="joints.trajectory/1",
            joints=joint_limits,
            max_points=8,
            max_duration_s=60.0,
            start_position_tolerance=0.02,
            start_velocity_tolerance=0.05,
            path_tolerance=0.15,
            goal_tolerance=0.01,
            settle_velocity=0.02,
            settle_time_s=0.2,
            max_settle_wait_s=2.0,
            max_blend_radius_rad=0.02,
        )
        self._smooth_limits = JointSmoothLimits(
            profile="joints.smooth/1",
            joints=joint_limits,
            max_duration_s=60.0,
            start_position_tolerance=0.02,
            path_tolerance=0.15,
            goal_tolerance=0.01,
            settle_velocity=0.02,
            settle_time_s=0.2,
            max_settle_wait_s=2.0,
            reference_curve="lite6_mode0_trapezoid",
        )
        self._tool_limits = ToolPoseLimits(
            profile="tool.pose.linear/1",
            control_point="tcp",
            frames=["world"],
            # Lite 6 reach is 440 mm; the SDK refuses targets outside x, y +-500 mm and z -150..750 mm.
            workspace_min_m=[-0.44, -0.44, -0.10],
            workspace_max_m=[0.44, 0.44, 0.60],
            min_speed_m_s=0.005,
            max_speed_m_s=max_tcp_speed,
            default_speed_m_s=min(0.05, max_tcp_speed),
            max_rotation_rate_rad_s=min(0.5, max_joint_speed),
            path_tolerance_m=0.02,
            position_tolerance_m=0.003,
            max_position_tolerance_m=0.02,
            orientation_tolerance_rad=0.02,
            max_orientation_tolerance_rad=0.2,
            settle_time_s=0.2,
            max_settle_wait_s=3.0,
            lite6_mode0_acceleration_m_s2=max_tcp_acc,
        )

    def adopt(self, resources: contextlib.ExitStack) -> None:
        """Take over what robots() opened (camera, connection). close() stops the arm first, then releases them."""
        resources.enter_context(self._stack.pop_all())
        self._stack = resources

    @staticmethod
    def _joint_ranges(cal: RobotCalibration | None) -> tuple[list[float], list[float]]:
        low = [r[0] for r in JOINT_RANGES]
        high = [r[1] for r in JOINT_RANGES]
        if cal is None:
            return low, high
        unknown = sorted((set(cal.joint_min_override) | set(cal.joint_max_override)) - set(JOINTS))
        if unknown:
            raise StartupError(f"calibration names joints the Lite 6 does not have: {', '.join(unknown)}")
        for i, name in enumerate(JOINTS):
            lo = cal.joint_min_override.get(name, low[i])
            hi = cal.joint_max_override.get(name, high[i])
            if lo < low[i] or hi > high[i] or lo >= hi:
                raise StartupError(
                    f"calibration range for {name} ({lo:g}..{hi:g} rad) must lie inside the Lite 6 range "
                    f"{low[i]:g}..{high[i]:g} rad"
                )
            low[i], high[i] = lo, hi
        return low, high

    # ------------------------------------------------------------------
    # Talking to the controller
    # ------------------------------------------------------------------

    def _read(self) -> _Reading | None:
        """One reading: measured joints, the controller's FK of them, state, error and warning codes."""
        code, angles = self._arm.get_servo_angle(is_radian=True)
        if code != 0 or len(angles) < len(JOINTS):
            return None
        code, pose = self._arm.get_position(is_radian=True)
        if code != 0 or len(pose) < 6:
            return None
        code, state = self._arm.get_state()
        if code != 0:
            return None
        code, codes = self._arm.get_err_warn_code()
        if code != 0 or len(codes) < 2:
            return None
        values = [*angles[: len(JOINTS)], *pose[:6]]
        if not all(math.isfinite(v) for v in values):
            return None
        return _Reading(
            positions=[float(a) for a in angles[: len(JOINTS)]],
            tool_mm_rad=[float(p) for p in pose[:6]],
            state=int(state),
            error_code=int(codes[0]),
            warn_code=int(codes[1]),
        )

    def _check(self, what: str, code: int) -> None:
        if code != 0:
            raise RobotError("backend_error", f"the Lite 6 controller refused {what} (code {code})", sdk_code=code)

    def _require_healthy(self) -> None:
        reading = self._reading
        if reading.error_code or reading.warn_code:
            raise RobotError(
                "start_condition_failed",
                f"the Lite 6 controller reports error {reading.error_code}, warning {reading.warn_code}; "
                "clear the cause, then run `manage recover`",
                error_code=reading.error_code,
                warn_code=reading.warn_code,
            )
        if self._fault is not None:
            raise RobotError("start_condition_failed", self._fault)

    def _reconnect_arm(self) -> None:
        self._arm.disconnect()
        self._arm.connect()
        if not self._arm.connected or self._arm.device_type != LITE6_DEVICE_TYPE or self._arm.axis != 6:
            self._arm.disconnect()
            raise StartupError(f"{self._ip} did not reconnect as a six-axis Lite 6")

    def _enable(self) -> None:
        """Make the controller accept moves: motors on, position mode (0), ready state (0). Safe to repeat."""
        self._require_healthy()
        code, state = self._arm.get_state()
        self._check("get_state", code)
        if not self._enabled or state in _STOPPED_STATES:
            self._enabled = False
            self._check("motion_enable(True)", self._arm.motion_enable(enable=True))
        # 2 is ready and idle. Anything else (stopped after a stop or at boot) needs position mode and state 0 again.
        if self._arm.mode != 0 or state != 2:
            self._check("set_mode(0)", self._arm.set_mode(0))
            self._check("set_state(0)", self._arm.set_state(state=0))
            code, state = self._arm.get_state()
            self._check("get_state", code)
        if state in _STOPPED_STATES:
            raise RobotError("backend_error", f"the Lite 6 controller stayed in state {state} after set_state(0)")
        self._enabled = True

    def _stop_gripper(self) -> None:
        self._check("stop_lite6_gripper", self._arm.stop_lite6_gripper(sync=False))
        self._gripper_command = "stopped"
        self._gripper_off_at = None

    def _safe_stop(self) -> None:
        try:
            self.stop(["arm"])
        except (RobotError, OSError) as error:
            log.warning("failed to stop the Lite 6 during shutdown: %s", error)

    # ------------------------------------------------------------------
    # Backend
    # ------------------------------------------------------------------

    def describe(self) -> BackendFacts:
        limits_text = f"joint speed <= {self._max_joint_speed:g} rad/s, acceleration <= {self._max_joint_acc:g} rad/s^2"
        bindings = [
            ProfileBinding(
                profile="joints.smooth/1",
                target="arm",
                role="arm",
                resources=["arm"],
                modes=["goal"],
                controller="lite6_xarm_mode0",
                assistance=(
                    "one controller-planned joint move (mode 0) timed to the auto-timed quintic; "
                    f"{limits_text}; no collision avoidance beyond the controller's own collision detection"
                ),
                stop_deadline_wall_s=1.5,
                limits=self._smooth_limits,
            ),
            ProfileBinding(
                profile="joints.trajectory/1",
                target="arm",
                role="arm",
                resources=["arm"],
                modes=["goal"],
                controller="lite6_xarm_mode0",
                assistance=(
                    "mode-0 joint waypoints with optional controller blending; requested timing and the "
                    f"interior waypoints are approximate and checked against measured feedback; {limits_text}"
                ),
                stop_deadline_wall_s=1.5,
                limits=self._trajectory_limits,
            ),
            ProfileBinding(
                profile="tool.pose.linear/1",
                target="arm",
                role="arm",
                resources=["arm"],
                modes=["goal"],
                controller="lite6_xarm_linear",
                assistance=(
                    "the controller's own straight-line move and inverse kinematics (set_position, mode 0); "
                    f"TCP speed <= {self._max_tcp_speed:g} m/s, acceleration <= {self._max_tcp_acc:g} m/s^2"
                ),
                stop_deadline_wall_s=1.5,
                limits=self._tool_limits,
            ),
        ]
        sensors = [
            SensorInfo(
                id="arm",
                kind="joint_state",
                provenance="sensed",
                description=(
                    f"6 joint angles from get_servo_angle on the Lite 6 at {self._ip}, the controller's forward "
                    "kinematics of them as the tool pose, and its state, error and warning codes"
                ),
            )
        ]
        if self._camera is not None:
            cam_cal = (
                "calibrated" if (self._calibration and "wrist_cam" in self._calibration.cameras) else "uncalibrated"
            )
            sensors.append(
                SensorInfo(
                    id="wrist_cam",
                    kind="camera",
                    provenance="sensed",
                    description=(
                        f"{self._camera.width}x{self._camera.height} RGB as JPEG from USB wrist camera "
                        f"{self._camera.device!r}, turned {self._camera_rotate} deg clockwise ({cam_cal})"
                    ),
                    video_fps=float(getattr(self._camera, "fps", VIDEO_FPS)),
                )
            )
        management = [OperationSpec(name="recover", scope="live"), OperationSpec(name="motion.enable", scope="live")]
        if self._gripper:
            management += [
                OperationSpec(name="gripper.open", scope="live"),
                OperationSpec(name="gripper.close", scope="live"),
                OperationSpec(name="gripper.stop", scope="live"),
            ]
        revisions = {"robot_description": "lite6_real/xarm-sdk", "ip": self._ip, "firmware": self._firmware}
        if self._calibration_sha is not None:
            revisions["calibration_sha256"] = self._calibration_sha
        gripper_text = (
            " Gripper Lite: open/close/stop by `manage`; its state is what was commanded, never measured."
            if self._gripper
            else ""
        )
        return BackendFacts(
            info=BackendInfo(
                kind="lite6_real",
                physics="real",
                notice=(
                    f"Physical UFactory Lite 6 at {self._ip} (firmware {self._firmware}). Commands move real "
                    f"hardware. Motion is disabled until the first goal or `manage motion.enable`.{gripper_text}"
                ),
                versions={"firmware": self._firmware},
            ),
            world_id=self._world_id,
            mode="position_control",
            clock_mode="realtime",
            clocks=[
                ClockInfo(
                    id="lite6_host",
                    epoch=self._world_id,
                    description="monotonic host seconds since the Lite 6 hardware backend started",
                )
            ],
            frames=["world"],
            sensors=sensors,
            revisions=revisions,
            resources=[ResourceSpec(id="arm", role="arm", joints=list(JOINTS), controller="lite6_xarm_mode0")],
            bindings=bindings,
            concurrent=[],
            management=management,
            period_s=PERIOD_S,
            stop_requires_session=False,
        )

    def apply(self, activity_id: str, contract: Contract) -> None:
        self._require_healthy()
        if self._reading.state in _MOVING_STATES:
            raise RobotError("resource_busy", "the Lite 6 controller is still executing a move", resource="arm")
        action = contract.action
        if isinstance(action, JointSmoothGoal):
            reading = Reading(
                values={
                    "positions": dict(zip(JOINTS, self._positions, strict=True)),
                    "velocities": dict(zip(JOINTS, self._velocities, strict=True)),
                },
                time_s=self._time,
            )
            plan = solve_smooth(action, contract.limits, reading)
            target = list(self._positions)
            for name, value in zip(plan.joints, plan.sample(plan.duration_s)[0], strict=True):
                target[JOINTS.index(name)] = value
            self._move_joints(activity_id, [_JointSegment(target, plan.duration_s)], shape=MODE0_SMOOTH_SHAPE)
        elif isinstance(action, JointTrajectoryGoal):
            slots = [JOINTS.index(name) for name in action.joints]
            segments = []
            for i, (start, end) in enumerate(itertools.pairwise(action.points), start=1):
                target = list(self._positions)
                for slot, value in zip(slots, end.positions, strict=True):
                    target[slot] = value
                radius = action.blend_radius_rad if i < len(action.points) - 1 else None
                segments.append(
                    _JointSegment(target=target, duration_s=end.time_s - start.time_s, blend_radius_rad=radius)
                )
            self._move_joints(activity_id, segments, shape=_CUBIC_K)
        elif isinstance(action, ToolPoseGoal):
            self._move_tool(activity_id, action, contract.limits)
        else:
            raise RobotError("unsupported_profile", f"lite6_real does not implement {action.profile}")

    def _move_joints(
        self, activity_id: str, segments: list[_JointSegment], *, shape: float
    ) -> None:
        previous = self._positions
        commands = []
        for segment in segments:
            target, duration = segment.target, segment.duration_s
            for name, value, low, high in zip(JOINTS, target, self._low, self._high, strict=True):
                if not low <= value <= high:
                    raise RobotError(
                        "invalid_request", f"{name}={value:.4f} rad is outside {low:g}..{high:g} rad", joint=name
                    )
            distance = max(abs(t - q) for t, q in zip(target, previous, strict=True))
            if distance > 1e-4 and duration > 0:
                commands.append((segment, Trapezoid.timed(distance, duration, shape)))
            previous = target
        self._enable()
        self._motion = _ArmMove(activity_id, self._time, sum(segment.duration_s for segment in segments))
        self._still_for = 0.0
        for index, (segment, trapezoid) in enumerate(commands):
            radius = segment.blend_radius_rad
            if radius is not None and index + 1 < len(commands):
                radius = min(radius, 0.25 * min(trapezoid.distance, commands[index + 1][1].distance))
            else:
                radius = None
            self._check(
                "set_servo_angle",
                self._arm.set_servo_angle(
                    angle=segment.target,
                    speed=min(trapezoid.speed, self._max_joint_speed),
                    mvacc=min(trapezoid.acceleration, self._max_joint_acc),
                    is_radian=True,
                    wait=False,
                    radius=radius,
                ),
            )

    def _move_tool(self, activity_id: str, action: ToolPoseGoal, limits: ToolPoseLimits) -> None:
        start_m, start_xyzw = self._tool_pose(self._reading)
        path = PosePath.from_goal(action, limits, start_m, start_xyzw)
        roll, pitch, yaw = xyzw_to_rpy(action.orientation_xyzw)
        x, y, z = (1000.0 * v for v in action.position_m)
        code, solution = self._arm.get_inverse_kinematics(
            [x, y, z, roll, pitch, yaw], input_is_radian=True, return_is_radian=True
        )
        if code != 0:
            raise RobotError(
                "start_condition_failed", f"the Lite 6 controller has no inverse kinematics for that pose (code {code})"
            )
        if len(solution) < len(JOINTS) or not all(math.isfinite(value) for value in solution[:len(JOINTS)]):
            raise RobotError("backend_error", "the Lite 6 returned an invalid inverse kinematics solution")
        for name, value, low, high in zip(JOINTS, solution[:len(JOINTS)], self._low, self._high, strict=True):
            if not low <= value <= high:
                raise RobotError(
                    "start_condition_failed",
                    f"reaching that pose needs {name}={value:.3f} rad, outside {low:g}..{high:g} rad",
                    joint=name,
                )
        if path.trapezoid.distance:
            self._enable()
            self._check(
                "set_position",
                self._arm.set_position(
                    x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw,
                    speed=1000.0 * path.trapezoid.speed, mvacc=1000.0 * path.trapezoid.acceleration,
                    is_radian=True, wait=False,
                ),
            )
        self._motion = _ArmMove(activity_id, self._time, path.duration_s if path.trapezoid.distance else 0.0)
        self._still_for = 0.0

    def stop(self, resources: Sequence[str]) -> None:
        if "arm" not in resources:
            return
        arm_active = self._enabled or self._motion is not None or self._reading.state in _MOVING_STATES
        gripper_active = self._gripper and (
            self._gripper_off_at is not None or self._gripper_command in ("open", "closed")
        )
        self._still_for = 0.0
        if (arm_active or gripper_active) and (isinstance(self._reconnect, Future) or not self._arm.connected):
            raise RobotError("backend_error", "cannot confirm stop while the Lite 6 is disconnected")
        try:
            if arm_active:
                self._check("set_state(4)", self._arm.set_state(state=4))
                self._enabled = False
            self._motion = None
        finally:
            # Both stops must be attempted even if the first SDK call fails.
            if gripper_active:
                self._stop_gripper()

    def manage(self, operation: str, parameters: dict[str, Any]) -> dict[str, Any]:
        if isinstance(self._reconnect, Future) or not self._arm.connected:
            raise RobotError("backend_error", "wait for the Lite 6 to reconnect before issuing a command")
        if operation == "recover":
            if self._reconnect not in (None, "recover"):
                raise RobotError("backend_error", "wait for the Lite 6 to reconnect before recovery")
            self._check("clean_error", self._arm.clean_error())
            self._check("clean_warn", self._arm.clean_warn())
            self.stop(["arm"])
            self._enabled = False
            code, codes = self._arm.get_err_warn_code()
            self._check("get_err_warn_code", code)
            self._reconnect = None
            return {"error_code": codes[0], "warn_code": codes[1], "motion_enabled": self._enabled}
        if operation == "motion.enable":
            self._enable()
            return {"motion_enabled": True}
        if self._gripper and operation in ("gripper.open", "gripper.close", "gripper.stop"):
            command = operation.removeprefix("gripper.")
            if command == "stop":
                self._stop_gripper()
            else:
                self._require_healthy()
                send = self._arm.open_lite6_gripper if command == "open" else self._arm.close_lite6_gripper
                self._gripper_off_at = self._clock.now() + self._gripper_pulse_s
                self._check(f"{command}_lite6_gripper", send(sync=False))
                self._gripper_command = "open" if command == "open" else "closed"
                if not self._gripper_pulse_s:
                    self._gripper_off_at = None
            return {"gripper_commanded": self._gripper_command, "measured": False}
        raise RobotError("unsupported_operation", f"lite6_real has no management operation {operation!r}")

    def capture(self, sensor: str) -> list[Frame]:
        if sensor != "wrist_cam" or self._camera is None:
            raise RobotError("unsupported_sensor", f"no camera named {sensor!r}")
        jpeg, captured_host = self._camera.latest()
        capture_s = max(0.0, captured_host - self._started_host)
        common: dict[str, Any] = {
            "kind": "rgb",
            "media_type": "image/jpeg",
            "width": self._camera.width,
            "height": self._camera.height,
            "clock_id": "lite6_host",
            "clock_epoch": self._world_id,
            "capture_time_ns": str(round(capture_s * 1e9)),
        }
        cam_cal = self._calibration.cameras.get("wrist_cam") if self._calibration else None
        if cam_cal is None:
            return [Frame(image=CameraImage(**common, calibration="uncalibrated"), data=jpeg)]
        with self._transforms_lock:
            transforms = self._latest_transforms
        cam_pose, _ = resolve_transform(transforms, "wrist_cam", "world")
        image = CameraImage(
            **common,
            calibration="calibrated",
            focal_px=list(cam_cal.focal_px),
            principal_px=list(cam_cal.principal_px),
            camera_pose=cam_pose,
        )
        return [Frame(image=image, data=jpeg)]

    @staticmethod
    def _tool_pose(reading: _Reading) -> tuple[list[float], list[float]]:
        x, y, z, roll, pitch, yaw = reading.tool_mm_rad
        return [x / 1000.0, y / 1000.0, z / 1000.0], rpy_to_xyzw(roll, pitch, yaw)

    def _transforms(self, reading: _Reading) -> list[FrameTransform]:
        position, xyzw = self._tool_pose(reading)
        transforms = [
            FrameTransform(
                parent="world", child="tcp", position_m=position, orientation_xyzw=xyzw, calibration="nominal"
            )
        ]
        cam_cal = self._calibration.cameras.get("wrist_cam") if self._calibration else None
        if cam_cal is not None:
            transforms.append(
                FrameTransform(
                    parent=cam_cal.parent_frame,
                    child="wrist_cam",
                    position_m=list(cam_cal.position_m),
                    orientation_xyzw=list(cam_cal.orientation_xyzw),
                    calibration="calibrated",
                )
            )
        return transforms

    def advance(self) -> Feedback:
        now = self._clock.now()
        dt = max(0.0, now - self._last)
        self._last = now
        self._time = now - self._started_host

        context_reset_reason = None
        if isinstance(reconnect := self._reconnect, Future):
            if reconnect.done():
                if (error := reconnect.exception()) is not None:
                    log.warning("Lite 6 reconnect failed: %s", error)
                    self._reconnect = now + 3.0
                else:
                    self._reconnect = "recover"
                    context_reset_reason = "lite6_reconnected"
        elif isinstance(reconnect, float):
            if now >= reconnect:
                self._reconnect = self._connections.submit(self._reconnect_arm)
        elif not self._arm.connected:
            self._reconnect = now + 3.0

        connected = self._reconnect in (None, "recover") and self._arm.connected
        if connected and self._gripper_off_at is not None and now >= self._gripper_off_at:
            self._stop_gripper()
        reading = self._read() if connected else None
        valid = reading is not None
        activities: dict[str, ActivityStatus] = {}
        if reading is None:
            self._fault = "the controller did not answer a state read"
            self._still_for = 0.0
        else:
            if dt > 0:
                self._velocities = [(q - p) / dt for q, p in zip(reading.positions, self._positions, strict=True)]
            self._positions = list(reading.positions)
            self._reading = reading
            if reading.error_code or reading.warn_code or reading.state in _STOPPED_STATES:
                self._enabled = False
            if reading.error_code or reading.warn_code:
                # Fail closed: nothing measured while the controller reports a fault counts.
                valid = False
                self._fault = f"controller error {reading.error_code}, warning {reading.warn_code}"
            elif self._reconnect == "recover":
                valid = False
                self._fault = "the Lite 6 reconnected; run `manage recover` before moving"
            else:
                self._fault = None
            moving = reading.state in _MOVING_STATES
            still = not moving and all(abs(v) <= self._smooth_limits.settle_velocity for v in self._velocities)
            self._still_for = self._still_for + dt if still else 0.0

        if self._motion is not None and valid and reading is not None:
            motion = self._motion
            elapsed = self._time - motion.started_s
            if reading.state in _STOPPED_STATES and elapsed < motion.duration_s:
                self._motion = None
                activities[motion.activity_id] = ActivityStatus(
                    "failed",
                    {"controller_state": reading.state},
                    error="backend_error",
                    detail=f"the Lite 6 controller stopped the move (state {reading.state})",
                )
            elif elapsed >= motion.duration_s and reading.state not in _MOVING_STATES:
                activities[motion.activity_id] = ActivityStatus("finishing")
            else:
                activities[motion.activity_id] = ActivityStatus("executing")
        elif self._motion is not None:
            activities[self._motion.activity_id] = ActivityStatus("executing")

        transforms = self._transforms(self._reading)
        with self._transforms_lock:
            self._latest_transforms = transforms
        position, xyzw = self._tool_pose(self._reading)
        values: dict[str, Any] = {
            "positions": dict(zip(JOINTS, self._positions, strict=True)),
            "velocities": dict(zip(JOINTS, self._velocities, strict=True)),
            "tool": {"frame_id": "world", "position_m": position, "orientation_xyzw": xyzw},
            "controller_state": self._reading.state,
            "controller_mode": self._arm.mode if connected else None,
            "error_code": self._reading.error_code,
            "warn_code": self._reading.warn_code,
            "motion_enabled": self._enabled,
        }
        if self._fault is not None:
            values["fault"] = self._fault
        if self._gripper:
            values["gripper_lite"] = {"commanded": self._gripper_command, "measured": False}
        ts = str(round(self._time * 1e9))
        return Feedback(
            execution_time_s=self._time,
            samples={
                "arm": Sample(
                    source=f"lite6_real:{self._ip}:arm",
                    provenance="sensed",
                    clock_id="lite6_host",
                    clock_epoch=self._world_id,
                    capture_time_ns=ts,
                    valid=valid,
                    values=values,
                )
            },
            activities=activities,
            stopped={"arm": self._motion is None and self._still_for >= self._smooth_limits.settle_time_s},
            holding={"arm": dict(zip(JOINTS, self._positions, strict=True))},
            transforms=transforms,
            lag_s=0.0,
            context_reset_reason=context_reset_reason,
        )

    def close(self) -> None:
        self._stack.close()
