"""Real SO-101 hardware backend for homunculus: Feetech STS3215 serial bus + macOS AVFoundation wrist camera.

Serve directly or as a background daemon:

    homunculus service start --backend so101_real
    homunculus serve --backend so101_real --backend-arg port=/dev/cu.usbmodem58FA0921681

Optional --backend-arg flags:
    port=/dev/cu.usbmodem...      (auto-detected on macOS if omitted)
    camera=USB2.0_CAM1            (AVFoundation device name, or 'none' to disable)
    robot_id=so101-real           (default: so101-real)
    calibration=/path/to/cal.json (optional RobotCalibration JSON; default $HOMUNCULUS_HOME/calibration/<robot_id>.json)
    baud=1000000                  (default: 1000000)
    torque_limit=750              (100..1000, default: 750 = 75% max torque)
    max_speed_ticks=1200          (hardware speed cap in ticks/s, default: 1200 ~ 1.84 rad/s)
    width=640 height=480 fps=30   (camera capture format)

Safety defaults:
- Torque starts OFF at boot so the arm does not twitch when the service starts.
- On the first motion goal (or `manage torque.on`), Goal_Position is written to the current
  measured position BEFORE Torque_Enable=1 so the arm never jumps to a stale register value.
- Arm (5 DOF) and gripper (1 DOF) are separate concurrent resources: arm moves and arm stops never
  release the gripper's clamping preload.
- `Runtime` owns all motion verdicts (`reports_goal_samples = False`).
- Service shutdown (`ExitStack` teardown) disables torque before closing the serial bus and camera.
"""

from __future__ import annotations

import contextlib
import fcntl
import glob
import logging
import math
import os
import secrets
import select
import shutil
import struct
import subprocess
import sys
import termios
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Self

from ..grasp import GripperGraspGoal, GripperGraspLimits
from ..kinematics import ModelKinematics, load_calibration, resolve_transform
from ..models import (
    BackendInfo,
    CameraImage,
    ClockInfo,
    Contract,
    FrameTransform,
    GripperWidthGoal,
    GripperWidthLimits,
    JointLimit,
    JointTrajectoryGoal,
    JointTrajectoryLimits,
    OperationSpec,
    Pose,
    ProfileBinding,
    RobotCalibration,
    RobotError,
    Sample,
    SensorInfo,
    ToolPoseGoal,
    ToolPoseLimits,
)
from ..profiles import ActivityStatus, JointReference, PosePath, Reading, sample_trajectory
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
from ..smooth import JointSmoothGoal, JointSmoothLimits, SmoothPlan, solve_smooth

log = logging.getLogger(__name__)

# macOS 64-bit _IOW('T', 2, speed_t) for non-standard baud rates like 1,000,000 bps.
_IOSSIOSPEED = 0x80085402

# Feetech STS3215 protocol constants (SCS/STS Protocol 0, little-endian).
_INST_PING = 0x01
_INST_READ = 0x02
_INST_WRITE = 0x03
_INST_SYNC_WRITE = 0x83
_BROADCAST_ID = 0xFE

_REG_TORQUE_ENABLE = 0x28
_REG_ACCELERATION = 0x29
_REG_GOAL_POSITION = 0x2A
_REG_GOAL_SPEED = 0x2E
_REG_TORQUE_LIMIT = 0x30
_REG_PRESENT_POSITION = 0x38  # 8 bytes: pos(2), speed(2), load(2), volt(1), temp(1)

_TICKS_PER_REV = 4096
_TICK_CENTER = 2048
_RAD_PER_TICK = (2.0 * math.pi) / _TICKS_PER_REV
_TICK_PER_RAD = _TICKS_PER_REV / (2.0 * math.pi)

PERIOD_S = 0.02  # 50 Hz control loop
VIDEO_FPS = 15.0

# Default SO-101 hinge-to-gap linear approximation until per-unit calibration overrides it.
_DEFAULT_GRIPPER_EMPTY_RAD = -0.10
_DEFAULT_GRIPPER_OPEN_RAD = 1.65
_DEFAULT_GRIPPER_MAX_WIDTH_M = 0.085


@dataclass(frozen=True)
class _ServoSpec:
    id: int
    name: str
    low: float
    high: float


# Lower bound on shoulder_lift (-1.95 rad) allows starting cleanly from the relaxed mechanical stop (~-1.82 rad).
_ARM_SERVOS: tuple[_ServoSpec, ...] = (
    _ServoSpec(1, "shoulder_pan", -1.92, 1.92),
    _ServoSpec(2, "shoulder_lift", -1.95, 1.75),
    _ServoSpec(3, "elbow_flex", -1.69, 1.69),
    _ServoSpec(4, "wrist_flex", -1.66, 1.66),
    _ServoSpec(5, "wrist_roll", -2.74, 2.84),
)
_GRIPPER_SERVO = _ServoSpec(6, "gripper", -0.20, 1.75)
_ALL_SERVOS: tuple[_ServoSpec, ...] = (*_ARM_SERVOS, _GRIPPER_SERVO)


def _ticks_to_rad(ticks: int) -> float:
    return (ticks - _TICK_CENTER) * _RAD_PER_TICK


def _rad_to_ticks(rad: float) -> int:
    return max(0, min(_TICKS_PER_REV - 1, round(_TICK_CENTER + rad * _TICK_PER_RAD)))


def _decode_sign_mag(raw: int, sign_bit: int) -> int:
    mask = (1 << sign_bit) - 1
    mag = raw & mask
    return -mag if (raw & (1 << sign_bit)) else mag


def _make_packet(servo_id: int, instruction: int, params: bytes = b"") -> bytes:
    length = len(params) + 2
    checksum = (~(servo_id + length + instruction + sum(params))) & 0xFF
    return bytes([0xFF, 0xFF, servo_id, length, instruction]) + params + bytes([checksum])


class _ServoBus(Protocol):
    port: str

    def ping(self, servo_id: int, timeout_s: float = 0.025) -> bool: ...
    def read_regs(self, servo_id: int, addr: int, count: int, timeout_s: float = 0.02) -> bytes | None: ...
    def sync_write(self, addr: int, items: Sequence[tuple[int, bytes]]) -> None: ...


class _CameraSource(Protocol):
    device: str
    width: int
    height: int

    def latest(self, timeout_s: float = 3.0) -> tuple[bytes, float]: ...


class _STS3215Bus:
    """Zero-dependency Feetech STS3215 serial driver for macOS, owned by a `with` block."""

    def __init__(self, port: str, *, baud: int = 1_000_000, clock: Clock) -> None:
        if sys.platform != "darwin":
            raise StartupError(f"so101_real serial driver currently supports macOS only (got {sys.platform!r})")
        self.port = port
        self.baud = baud
        self._clock = clock
        self._lock = threading.Lock()
        try:
            fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        except OSError as error:
            raise StartupError(f"cannot open serial port {port!r}: {error}") from None
        try:
            flags = fcntl.fcntl(fd, fcntl.F_GETFL)
            fcntl.fcntl(fd, fcntl.F_SETFL, flags & ~os.O_NONBLOCK)
            attrs = termios.tcgetattr(fd)
            attrs[0] = 0
            attrs[1] = 0
            attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
            attrs[3] = 0
            attrs[6][termios.VMIN] = 0
            attrs[6][termios.VTIME] = 0
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
            fcntl.ioctl(fd, _IOSSIOSPEED, struct.pack("Q", baud))
            termios.tcflush(fd, termios.TCIOFLUSH)
        except OSError as error:
            os.close(fd)
            raise StartupError(f"failed to configure serial port {port!r} at {baud} baud: {error}") from None
        self._fd: int = fd

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            fd, self._fd = self._fd, -1
            if fd >= 0:
                os.close(fd)

    def _read_reply(self, expected_id: int, timeout_s: float = 0.02) -> bytes | None:
        buf = bytearray()
        deadline = self._clock.now() + timeout_s
        while True:
            remaining = deadline - self._clock.now()
            if remaining <= 0:
                return None
            ready, _, _ = select.select([self._fd], [], [], remaining)
            if not ready:
                return None
            chunk = os.read(self._fd, 256)
            if not chunk:
                return None
            buf.extend(chunk)
            idx = buf.find(b"\xff\xff")
            if idx < 0:
                if len(buf) > 1:
                    del buf[:-1]
                continue
            if idx > 0:
                del buf[:idx]
            if len(buf) >= 4:
                pkt_len = buf[3]
                total = 4 + pkt_len
                if len(buf) >= total:
                    pkt = bytes(buf[:total])
                    del buf[:total]
                    if pkt[2] == expected_id and ((~sum(pkt[2:-1])) & 0xFF) == pkt[-1]:
                        return pkt

    def ping(self, servo_id: int, timeout_s: float = 0.025) -> bool:
        with self._lock:
            termios.tcflush(self._fd, termios.TCIFLUSH)
            os.write(self._fd, _make_packet(servo_id, _INST_PING))
            return self._read_reply(servo_id, timeout_s) is not None

    def read_regs(self, servo_id: int, addr: int, count: int, timeout_s: float = 0.02) -> bytes | None:
        with self._lock:
            termios.tcflush(self._fd, termios.TCIFLUSH)
            os.write(self._fd, _make_packet(servo_id, _INST_READ, bytes([addr, count])))
            pkt = self._read_reply(servo_id, timeout_s)
            if pkt is not None and len(pkt) >= 6 + count:
                return pkt[5 : 5 + count]
            return None

    def sync_write(self, addr: int, items: Sequence[tuple[int, bytes]]) -> None:
        if not items:
            return
        data_len = len(items[0][1])
        payload = bytearray([addr, data_len])
        for servo_id, data in items:
            if len(data) != data_len:
                raise ValueError("all sync_write payloads must have identical length")
            payload.append(servo_id)
            payload.extend(data)
        pkt = _make_packet(_BROADCAST_ID, _INST_SYNC_WRITE, bytes(payload))
        with self._lock:
            os.write(self._fd, pkt)


def _detect_port(baud: int, clock: Clock) -> str:
    """Find the macOS USB serial port where SO-101 servo ID 1 answers PING."""
    ports = sorted(glob.glob("/dev/cu.usbmodem*"))
    if not ports:
        raise StartupError("no macOS USB serial port found (/dev/cu.usbmodem*)")
    for port in ports:
        try:
            with _STS3215Bus(port, baud=baud, clock=clock) as bus:
                if bus.ping(1, timeout_s=0.04):
                    return port
        except StartupError:
            continue
    raise StartupError(
        f"no Feetech STS3215 servo (ID 1) answered on {', '.join(ports)} at {baud} baud — "
        "check that the external barrel power supply is plugged in"
    )


class _FFmpegCamera:
    """Live MJPEG reader over an active ffmpeg AVFoundation subprocess (created by `_open_ffmpeg_camera`)."""

    def __init__(
        self, device: str, width: int, height: int, fps: int, clock: Clock, proc: subprocess.Popen[bytes]
    ) -> None:
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self._clock = clock
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._latest: tuple[bytes, float] | None = None
        self._error: str | None = None
        self._proc = proc
        self._thread = threading.Thread(target=self._reader, name="so101-camera")
        self._thread.start()

    def _reader(self) -> None:
        stdout = self._proc.stdout
        if stdout is None:
            return
        buf = bytearray()
        try:
            while not self._stop.is_set():
                chunk = stdout.read(16384)
                if not chunk:
                    break
                buf.extend(chunk)
                while True:
                    start = buf.find(b"\xff\xd8")
                    if start < 0:
                        buf.clear()
                        break
                    if start > 0:
                        del buf[:start]
                    end = buf.find(b"\xff\xd9", 2)
                    if end < 0:
                        break
                    frame = bytes(buf[: end + 2])
                    del buf[: end + 2]
                    now = self._clock.now()
                    with self._lock:
                        self._latest = (frame, now)
                    self._ready.set()
        finally:
            if not self._stop.is_set():
                stderr_text = ""
                if self._proc.stderr is not None:
                    with contextlib.suppress(OSError):
                        stderr_text = self._proc.stderr.read().decode(errors="replace").strip()
                with self._lock:
                    self._error = stderr_text or f"camera stream from {self.device!r} ended unexpectedly"
                self._ready.set()

    def latest(self, timeout_s: float = 3.0) -> tuple[bytes, float]:
        if not self._ready.wait(timeout=timeout_s):
            raise RobotError("backend_error", f"camera {self.device!r} produced no frame within {timeout_s:g} s")
        with self._lock:
            if self._latest is None:
                raise RobotError("backend_error", self._error or f"camera {self.device!r} failed")
            return self._latest

    def close(self) -> None:
        self._stop.set()
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=1.0)
        for pipe in (self._proc.stdout, self._proc.stderr):
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()
        self._thread.join(timeout=2.0)


@contextlib.contextmanager
def _open_ffmpeg_camera(device: str, width: int, height: int, fps: int, clock: Clock) -> Iterator[_FFmpegCamera]:
    """Scope the ffmpeg subprocess and reader thread strictly to a `with` block."""
    if sys.platform != "darwin":
        raise StartupError(f"so101_real camera capture currently supports macOS only (got {sys.platform!r})")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise StartupError("ffmpeg is required for the SO-101 wrist camera (install with `brew install ffmpeg`)")
    cmd = [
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
        "-f",
        "mjpeg",
        "-q:v",
        "4",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    try:
        cam = _FFmpegCamera(device, width, height, fps, clock, proc)
    except BaseException:
        proc.kill()
        proc.wait(timeout=1.0)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()
        raise
    try:
        yield cam
    finally:
        cam.close()


@dataclass(frozen=True)
class _HoldingGoal:
    """Reference reached its endpoint; holding final reference while Runtime confirms settle."""

    activity_id: str


@dataclass(frozen=True)
class _ArmTrajectoryMotion:
    activity_id: str
    started_s: float
    columns: list[int]
    action: JointTrajectoryGoal


@dataclass(frozen=True)
class _ArmSmoothMotion:
    activity_id: str
    started_s: float
    columns: list[int]
    plan: SmoothPlan


@dataclass(frozen=True)
class _ArmPoseMotion:
    activity_id: str
    started_s: float
    path: PosePath


@dataclass(frozen=True)
class _GripperMotion:
    activity_id: str
    target_rad: float
    speed_rad_s: float
    tolerance_rad: float


_ArmActivity = _ArmTrajectoryMotion | _ArmSmoothMotion | _ArmPoseMotion | _HoldingGoal
_GripperActivity = _GripperMotion | _HoldingGoal


def _load_so101_kinematics(calibration: RobotCalibration | None) -> ModelKinematics | None:
    try:
        import mujoco
        import mujoco_menagerie
    except ImportError:
        return None
    try:
        model_path = mujoco_menagerie.get("robotstudio_so101").path() / "so101.xml"
        mj_model = mujoco.MjModel.from_xml_path(str(model_path))
    except (OSError, ValueError, RuntimeError, KeyError, mujoco.FatalError) as error:
        log.warning("could not load robotstudio_so101 kinematics model: %s", error)
        return None
    return ModelKinematics(
        mj_model,
        joint_names=[s.name for s in _ALL_SERVOS],
        tool_frame="gripperframe",
        camera_names=("wrist_cam",),
        calibration="nominal",
        camera_overrides=calibration.cameras if calibration else None,
    )


def _parse_int_arg(name: str, raw: str, *, low: int, high: int) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise StartupError(f"so101_real backend option {name}={raw!r} must be an integer") from None
    if not low <= value <= high:
        raise StartupError(f"so101_real backend option {name}={value} is out of range ({low}..{high})")
    return value


def robots(
    port: str = "",
    camera: str = "USB2.0_CAM1",
    robot_id: str = "so101-real",
    calibration: str = "",
    baud: str = "1000000",
    torque_limit: str = "750",
    max_speed_ticks: str = "1200",
    width: str = "640",
    height: str = "480",
    fps: str = "30",
) -> dict[str, Backend]:
    """What `--backend so101_real` serves."""
    clock = SystemClock()
    baud_int = _parse_int_arg("baud", baud, low=9600, high=2_000_000)
    torque_int = _parse_int_arg("torque_limit", torque_limit, low=100, high=1000)
    speed_int = _parse_int_arg("max_speed_ticks", max_speed_ticks, low=100, high=3000)
    width_int = _parse_int_arg("width", width, low=64, high=4096)
    height_int = _parse_int_arg("height", height, low=64, high=4096)
    fps_int = _parse_int_arg("fps", fps, low=1, high=120)
    resolved_port = port.strip() or _detect_port(baud_int, clock)
    cam_name = None if camera.strip().lower() in ("", "none", "off", "false") else camera.strip()
    cal_path = Path(calibration).expanduser().resolve() if calibration.strip() else None
    return {
        robot_id: SO101RealBackend(
            clock,
            port=resolved_port,
            robot_id=robot_id,
            baud=baud_int,
            camera_device=cam_name,
            calibration_path=cal_path,
            torque_limit=torque_int,
            max_speed_ticks=speed_int,
            cam_width=width_int,
            cam_height=height_int,
            cam_fps=fps_int,
        )
    }


class SO101RealBackend(Backend):
    reports_goal_samples = False

    def __init__(
        self,
        clock: Clock,
        *,
        port: str = "",
        robot_id: str = "so101-real",
        baud: int = 1_000_000,
        camera_device: str | None = "USB2.0_CAM1",
        calibration_path: Path | None = None,
        torque_limit: int = 750,
        max_speed_ticks: int = 1200,
        cam_width: int = 640,
        cam_height: int = 480,
        cam_fps: int = 30,
        bus: _ServoBus | None = None,
        camera: _CameraSource | None = None,
        kinematics: ModelKinematics | None = None,
    ) -> None:
        self._clock = clock
        self._robot_id = robot_id
        self._baud = baud
        self._torque_limit = torque_limit
        self._max_speed_ticks = max_speed_ticks
        self._instance = secrets.token_hex(4)
        self._world_id = f"{robot_id}-{self._instance}"
        self._started_host = clock.now()
        self._last = self._started_host
        self._time = 0.0

        self._calibration, self._calibration_sha = load_calibration(robot_id, calibration_path)
        cal = self._calibration
        self._servos = (
            tuple(
                _ServoSpec(
                    id=s.id,
                    name=s.name,
                    low=cal.joint_min_override.get(s.name, s.low),
                    high=cal.joint_max_override.get(s.name, s.high),
                )
                for s in _ALL_SERVOS
            )
            if cal is not None
            else _ALL_SERVOS
        )
        self._gripper_empty_rad = (
            cal.gripper_empty_rad if cal and cal.gripper_empty_rad is not None else _DEFAULT_GRIPPER_EMPTY_RAD
        )
        self._gripper_open_rad = (
            cal.gripper_open_rad if cal and cal.gripper_open_rad is not None else _DEFAULT_GRIPPER_OPEN_RAD
        )
        self._gripper_max_width_m = (
            cal.gripper_max_width_m if cal and cal.gripper_max_width_m is not None else _DEFAULT_GRIPPER_MAX_WIDTH_M
        )
        if self._gripper_open_rad <= self._gripper_empty_rad:
            raise StartupError(
                f"invalid gripper calibration: gripper_open_rad ({self._gripper_open_rad}) "
                f"must exceed gripper_empty_rad ({self._gripper_empty_rad})"
            )
        if self._gripper_max_width_m <= 0.0:
            raise StartupError(f"invalid gripper calibration: gripper_max_width_m ({self._gripper_max_width_m}) <= 0")

        self._ids = tuple(s.id for s in self._servos)
        self._names = tuple(s.name for s in self._servos)
        self._arm_names = self._names[:5]
        count = len(self._servos)
        self._low = [s.low for s in self._servos]
        self._high = [s.high for s in self._servos]
        self._positions = [0.0] * count
        self._velocities = [0.0] * count
        self._loads = [0.0] * count
        self._voltages = [0.0] * count
        self._temps = [0.0] * count
        self._torque_enabled = False
        self._arm_motion: _ArmActivity | None = None
        self._gripper_motion: _GripperActivity | None = None
        self._arm_still_for = 0.0
        self._gripper_still_for = 0.0
        self._transforms_lock = threading.Lock()
        self._latest_transforms: list[FrameTransform] = []

        with contextlib.ExitStack() as stack:
            if bus is None:
                self._bus: _ServoBus = stack.enter_context(_STS3215Bus(port, baud=baud, clock=clock))
            else:
                self._bus = bus
            self._port = self._bus.port
            # Register torque-off AFTER bus entry so LIFO teardown disables torque before closing the bus.
            stack.callback(self._safe_disable_torque)

            missing = [f"{s.id} ({s.name})" for s in self._servos if not self._bus.ping(s.id, timeout_s=0.04)]
            if missing:
                raise StartupError(
                    f"SO-101 servos did not reply on {self._port}: {', '.join(missing)}. "
                    "Check external barrel power and 3-pin bus cables."
                )
            self._read_all(initial=True)

            if camera is not None:
                self._camera: _CameraSource | None = camera
            elif camera_device is not None:
                self._camera = stack.enter_context(
                    _open_ffmpeg_camera(camera_device, cam_width, cam_height, cam_fps, clock)
                )
            else:
                self._camera = None

            self._reference = list(self._positions)
            self._reference_velocity = [0.0] * count
            self._reference_acceleration = [0.0] * count
            self._kinematics = kinematics if kinematics is not None else _load_so101_kinematics(self._calibration)
            cam_cal = self._calibration.cameras.get("wrist_cam") if self._calibration else None
            if cam_cal is not None and cam_cal.parent_frame != "world" and self._kinematics is None:
                raise StartupError(
                    f"calibrated camera wrist_cam is mounted on {cam_cal.parent_frame!r}, "
                    "which requires MuJoCo kinematics to resolve into 'world'"
                )
            if self._kinematics is not None:
                self._latest_transforms = self._kinematics.forward(self._all_positions_map())

            self._arm_limits = JointTrajectoryLimits(
                profile="joints.trajectory/1",
                joints=[
                    JointLimit(
                        name=s.name,
                        unit="rad",
                        min_position=s.low,
                        max_position=s.high,
                        max_velocity=1.5,
                        max_acceleration=4.0,
                    )
                    for s in self._servos[:5]
                ],
                max_points=64,
                max_duration_s=30.0,
                start_position_tolerance=0.08,
                start_velocity_tolerance=0.15,
                path_tolerance=0.25,
                goal_tolerance=0.08,
                settle_velocity=0.08,
                settle_time_s=0.2,
                max_settle_wait_s=2.0,
            )
            self._gripper_width_limits = GripperWidthLimits(
                profile="gripper.width/1",
                min_width_m=0.0,
                max_width_m=self._gripper_max_width_m,
                speed_m_s=0.06,
                goal_tolerance_m=0.006,
                settle_time_s=0.2,
                complete_on=["width_reached"],
            )
            self._gripper_speed_rad_s = (
                self._gripper_width_limits.speed_m_s
                / self._gripper_max_width_m
                * (self._gripper_open_rad - self._gripper_empty_rad)
            )
            self._gripper_grasp_limits = GripperGraspLimits(
                profile="gripper.grasp/1",
                max_width_m=self._gripper_max_width_m,
                empty_width_m=0.008,
                still_tolerance_m=0.003,
                settle_time_s=0.25,
            )
            self._tool_limits: ToolPoseLimits | None = None
            if self._kinematics is not None:
                self._tool_limits = ToolPoseLimits(
                    profile="tool.pose.linear/1",
                    control_point="gripperframe",
                    frames=["world"],
                    workspace_min_m=[-0.5, -0.5, -0.05],
                    workspace_max_m=[0.5, 0.5, 0.55],
                    min_speed_m_s=0.01,
                    max_speed_m_s=0.3,
                    default_speed_m_s=0.10,
                    max_rotation_rate_rad_s=1.0,
                    path_tolerance_m=0.08,
                    position_tolerance_m=0.025,
                    max_position_tolerance_m=0.06,
                    orientation_tolerance_rad=0.25,
                    max_orientation_tolerance_rad=0.6,
                    settle_time_s=0.2,
                    max_settle_wait_s=2.0,
                )
            self._stack = stack.pop_all()

    def _rad_to_width_m(self, rad: float) -> float:
        frac = max(0.0, min(1.0, (rad - self._gripper_empty_rad) / (self._gripper_open_rad - self._gripper_empty_rad)))
        return frac * self._gripper_max_width_m

    def _width_m_to_rad(self, width_m: float) -> float:
        frac = max(0.0, min(1.0, width_m / self._gripper_max_width_m))
        return self._gripper_empty_rad + frac * (self._gripper_open_rad - self._gripper_empty_rad)

    def _read_all(self, *, initial: bool = False) -> bool:
        all_ok = True
        for i, servo in enumerate(self._servos):
            raw = self._bus.read_regs(servo.id, _REG_PRESENT_POSITION, 8, timeout_s=0.015)
            if raw is None or len(raw) < 8:
                all_ok = False
                if initial:
                    raise StartupError(f"failed initial state read from SO-101 servo ID {servo.id} ({servo.name})")
                continue
            pos_ticks, spd_raw, load_raw = struct.unpack("<HHH", raw[:6])
            self._positions[i] = _ticks_to_rad(pos_ticks)
            self._velocities[i] = _decode_sign_mag(spd_raw, 15) * _RAD_PER_TICK
            self._loads[i] = _decode_sign_mag(load_raw, 10) / 10.0
            self._voltages[i] = raw[6] / 10.0
            self._temps[i] = float(raw[7])
        return all_ok

    def _enable_torque(self) -> None:
        if self._torque_enabled:
            return
        self._read_all()
        self._reference = [
            max(lo, min(hi, pos)) for pos, lo, hi in zip(self._positions, self._low, self._high, strict=True)
        ]
        self._bus.sync_write(
            _REG_GOAL_POSITION,
            [(sid, struct.pack("<H", _rad_to_ticks(self._reference[i]))) for i, sid in enumerate(self._ids)],
        )
        self._bus.sync_write(_REG_ACCELERATION, [(sid, bytes([40])) for sid in self._ids])
        self._bus.sync_write(_REG_GOAL_SPEED, [(sid, struct.pack("<H", self._max_speed_ticks)) for sid in self._ids])
        self._bus.sync_write(_REG_TORQUE_LIMIT, [(sid, struct.pack("<H", self._torque_limit)) for sid in self._ids])
        self._bus.sync_write(_REG_TORQUE_ENABLE, [(sid, bytes([1])) for sid in self._ids])
        self._torque_enabled = True

    def _disable_torque(self) -> None:
        self._arm_motion = None
        self._gripper_motion = None
        self._reference_velocity = [0.0] * len(self._servos)
        self._reference_acceleration = [0.0] * len(self._servos)
        self._bus.sync_write(_REG_TORQUE_ENABLE, [(sid, bytes([0])) for sid in self._ids])
        self._torque_enabled = False
        self._arm_still_for = 0.0
        self._gripper_still_for = 0.0

    def _safe_disable_torque(self) -> None:
        if not self._torque_enabled:
            return
        try:
            self._disable_torque()
        except OSError as error:
            log.warning("failed to disable SO-101 torque during shutdown: %s", error)

    def _write_references(self) -> None:
        clamped = [max(lo, min(hi, ref)) for ref, lo, hi in zip(self._reference, self._low, self._high, strict=True)]
        self._reference = clamped
        self._bus.sync_write(
            _REG_GOAL_POSITION,
            [(sid, struct.pack("<H", _rad_to_ticks(clamped[i]))) for i, sid in enumerate(self._ids)],
        )

    def describe(self) -> BackendFacts:
        bindings: list[ProfileBinding] = [
            ProfileBinding(
                profile="joints.trajectory/1",
                target="arm",
                role="arm",
                resources=["arm"],
                modes=["goal"],
                controller="so101_sts3215_position",
                assistance=(
                    f"Feetech STS3215 hardware position control on {self._port} "
                    f"(torque_limit={self._torque_limit}/1000, max_speed={self._max_speed_ticks} ticks/s); "
                    "no collision avoidance"
                ),
                stop_deadline_wall_s=1.0,
                limits=self._arm_limits,
                replaceable=True,
            ),
            ProfileBinding(
                profile="joints.smooth/1",
                target="arm",
                role="arm",
                resources=["arm"],
                modes=["goal"],
                controller="so101_sts3215_position",
                assistance=(
                    f"auto-timed C2 quintic trajectory on physical SO-101 STS3215 servos ({self._port}); "
                    "no collision avoidance"
                ),
                stop_deadline_wall_s=1.0,
                limits=JointSmoothLimits(
                    profile="joints.smooth/1",
                    joints=self._arm_limits.joints,
                    max_duration_s=self._arm_limits.max_duration_s,
                    start_position_tolerance=self._arm_limits.start_position_tolerance,
                    path_tolerance=self._arm_limits.path_tolerance,
                    goal_tolerance=self._arm_limits.goal_tolerance,
                    settle_velocity=self._arm_limits.settle_velocity,
                    settle_time_s=self._arm_limits.settle_time_s,
                    max_settle_wait_s=self._arm_limits.max_settle_wait_s,
                ),
                replaceable=True,
            ),
            ProfileBinding(
                profile="gripper.width/1",
                target="gripper",
                role="gripper",
                resources=["gripper"],
                modes=["goal"],
                controller="so101_sts3215_gripper",
                assistance="hinge jaw mapped to gap width_m; no force control",
                stop_deadline_wall_s=1.0,
                limits=self._gripper_width_limits,
                replaceable=True,
            ),
            ProfileBinding(
                profile="gripper.grasp/1",
                target="gripper",
                role="gripper",
                resources=["gripper"],
                modes=["goal"],
                controller="so101_sts3215_gripper",
                assistance="closes jaw smoothly and retains squeezing preload until opened",
                stop_deadline_wall_s=1.0,
                limits=self._gripper_grasp_limits,
            ),
        ]
        if self._tool_limits is not None:
            bindings.append(
                ProfileBinding(
                    profile="tool.pose.linear/1",
                    target="arm",
                    role="arm",
                    resources=["arm"],
                    modes=["goal"],
                    controller="so101_sts3215_ik",
                    assistance="damped least-squares Jacobian IK on 5 arm joints using nominal SO-101 kinematics",
                    stop_deadline_wall_s=1.0,
                    limits=self._tool_limits,
                )
            )

        sensors = [
            SensorInfo(
                id="arm",
                kind="joint_state",
                provenance="sensed",
                description=(
                    f"5-DOF arm joint positions, velocities, loads, voltages, and temps from STS3215 servos 1..5 "
                    f"on {self._port}"
                ),
            ),
            SensorInfo(
                id="gripper",
                kind="joint_state",
                provenance="sensed",
                description=(
                    f"hinge gripper angle, calibrated width_m, load, voltage, and temp from servo 6 on {self._port}"
                ),
            ),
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
                        f"{self._camera.device!r} ({cam_cal})"
                    ),
                    video_fps=VIDEO_FPS,
                )
            )
        revisions = {"robot_description": "so101_real/sts3215", "port": self._port}
        if self._calibration_sha is not None:
            revisions["calibration_sha256"] = self._calibration_sha
        return BackendFacts(
            info=BackendInfo(
                kind="so101_real",
                physics="real",
                notice=(
                    f"Physical SO-101 arm on {self._port} (Feetech STS3215 @ {self._baud} bps, "
                    f"torque_limit={self._torque_limit}/1000). Commands move real hardware."
                ),
                versions={"protocol": "sts3215-v0"},
            ),
            world_id=self._world_id,
            mode="position_control",
            clock_mode="realtime",
            clocks=[
                ClockInfo(
                    id="so101_host",
                    epoch=self._world_id,
                    description="monotonic host seconds since the SO-101 hardware backend started",
                )
            ],
            frames=["world"],
            sensors=sensors,
            revisions=revisions,
            resources=[
                ResourceSpec(id="arm", role="arm", joints=list(self._arm_names), controller="so101_sts3215_position"),
                ResourceSpec(
                    id="gripper", role="gripper", joints=[self._servos[5].name], controller="so101_sts3215_gripper"
                ),
            ],
            bindings=bindings,
            concurrent=[["arm", "gripper"]],
            management=[
                OperationSpec(name="recover", scope="live"),
                OperationSpec(name="torque.off", scope="live"),
                OperationSpec(name="torque.on", scope="live"),
            ],
            period_s=PERIOD_S,
        )

    def _arm_reference(self) -> JointReference:
        return JointReference(
            positions=dict(zip(self._arm_names, self._reference[:5], strict=True)),
            velocities=dict(zip(self._arm_names, self._reference_velocity[:5], strict=True)),
            accelerations=dict(zip(self._arm_names, self._reference_acceleration[:5], strict=True)),
        )

    def _all_positions_map(self) -> dict[str, float]:
        return dict(zip(self._names, self._positions, strict=True))

    def apply(self, activity_id: str, contract: Contract) -> None:
        self._enable_torque()
        action = contract.action
        if isinstance(action, JointTrajectoryGoal):
            cols = [self._arm_names.index(name) for name in action.joints]
            self._arm_motion = _ArmTrajectoryMotion(activity_id, self._time, cols, action)
        elif isinstance(action, JointSmoothGoal):
            reading = Reading(
                values={
                    "positions": dict(zip(self._arm_names, self._positions[:5], strict=True)),
                    "velocities": dict(zip(self._arm_names, self._velocities[:5], strict=True)),
                },
                time_s=self._time,
                reference=self._arm_reference()
                if (self._arm_motion is not None and not isinstance(self._arm_motion, _HoldingGoal))
                else None,
            )
            plan = solve_smooth(action, contract.limits, reading)
            cols = [self._arm_names.index(name) for name in plan.joints]
            self._arm_motion = _ArmSmoothMotion(activity_id, self._time, cols, plan)
        elif isinstance(action, ToolPoseGoal):
            if self._kinematics is None or self._tool_limits is None:
                raise RobotError("unsupported_profile", "tool.pose.linear/1 requires MuJoCo kinematics")
            cur_pos, cur_quat = self._kinematics.tool_pose(self._all_positions_map())
            path = PosePath.from_goal(action, contract.limits, cur_pos, cur_quat)
            self._arm_motion = _ArmPoseMotion(activity_id, self._time, path)
        elif isinstance(action, GripperWidthGoal):
            target_rad = self._width_m_to_rad(action.width_m)
            self._gripper_motion = _GripperMotion(activity_id, target_rad, self._gripper_speed_rad_s, 1e-4)
        elif isinstance(action, GripperGraspGoal):
            squeeze_rad = max(self._servos[5].low, self._gripper_empty_rad - 0.08)
            self._gripper_motion = _GripperMotion(activity_id, squeeze_rad, self._gripper_speed_rad_s, 1e-3)
        else:
            raise RobotError("unsupported_profile", f"so101_real does not implement {action.profile}")

    def stop(self, resources: Sequence[str]) -> None:
        self._read_all()
        if "arm" in resources:
            self._arm_motion = None
            self._reference[:5] = [
                max(lo, min(hi, pos))
                for pos, lo, hi in zip(self._positions[:5], self._low[:5], self._high[:5], strict=True)
            ]
            self._reference_velocity[:5] = [0.0] * 5
            self._reference_acceleration[:5] = [0.0] * 5
            self._arm_still_for = 0.0
        if "gripper" in resources:
            self._gripper_motion = None
            self._reference[5] = max(self._low[5], min(self._high[5], self._positions[5]))
            self._reference_velocity[5] = 0.0
            self._reference_acceleration[5] = 0.0
            self._gripper_still_for = 0.0
        if self._torque_enabled:
            self._write_references()

    def manage(self, operation: str, parameters: dict[str, Any]) -> dict[str, Any]:
        if operation == "recover":
            self.stop(parameters.get("resources", ["arm", "gripper"]))
            return {"torque_enabled": self._torque_enabled}
        if operation == "torque.off":
            self._disable_torque()
            return {"torque_enabled": False}
        if operation == "torque.on":
            self._enable_torque()
            return {"torque_enabled": True}
        raise RobotError("unsupported_operation", f"so101_real has no management operation {operation!r}")

    def capture(self, sensor: str) -> list[Frame]:
        if sensor != "wrist_cam" or self._camera is None:
            raise RobotError("unsupported_sensor", f"no camera named {sensor!r}")
        jpeg, captured_host = self._camera.latest()
        capture_s = max(0.0, captured_host - self._started_host)
        w, h = self._camera.width, self._camera.height
        cam_cal = self._calibration.cameras.get("wrist_cam") if self._calibration else None
        if cam_cal is None:
            image = CameraImage(
                kind="rgb",
                media_type="image/jpeg",
                width=w,
                height=h,
                clock_id="so101_host",
                clock_epoch=self._world_id,
                capture_time_ns=str(round(capture_s * 1e9)),
                calibration="uncalibrated",
            )
            return [Frame(image=image, data=jpeg)]

        if cam_cal.parent_frame == "world":
            cam_pose = Pose(
                frame_id="world",
                position_m=list(cam_cal.position_m),
                orientation_xyzw=list(cam_cal.orientation_xyzw),
            )
        else:
            with self._transforms_lock:
                transforms = self._latest_transforms
            cam_pose, _ = resolve_transform(transforms, "wrist_cam", "world")
        image = CameraImage(
            kind="rgb",
            media_type="image/jpeg",
            width=w,
            height=h,
            clock_id="so101_host",
            clock_epoch=self._world_id,
            capture_time_ns=str(round(capture_s * 1e9)),
            calibration="calibrated",
            focal_px=list(cam_cal.focal_px),
            principal_px=list(cam_cal.principal_px),
            camera_pose=cam_pose,
        )
        return [Frame(image=image, data=jpeg)]

    def advance(self) -> Feedback:
        now = self._clock.now()
        dt = max(0.0, now - self._last)
        self._last = now
        self._time = now - self._started_host

        valid = self._read_all()
        previous_velocity = list(self._reference_velocity)
        rates = [0.0] * len(self._servos)
        activities: dict[str, ActivityStatus] = {}
        wrote = False

        if self._arm_motion is not None:
            motion = self._arm_motion
            if isinstance(motion, _HoldingGoal):
                activities[motion.activity_id] = ActivityStatus("finishing")
            elif not valid:
                activities[motion.activity_id] = ActivityStatus("executing")
            else:
                elapsed = self._time - motion.started_s
                if isinstance(motion, _ArmTrajectoryMotion):
                    ref, vel = sample_trajectory(motion.action.points, elapsed)
                    for col, pos_val, vel_val in zip(motion.columns, ref, vel, strict=True):
                        self._reference[col] = pos_val
                        rates[col] = vel_val
                    done_ref = elapsed >= motion.action.points[-1].time_s
                elif isinstance(motion, _ArmSmoothMotion):
                    ref, vel = motion.plan.sample(elapsed)
                    for col, pos_val, vel_val in zip(motion.columns, ref, vel, strict=True):
                        self._reference[col] = pos_val
                        rates[col] = vel_val
                    done_ref = elapsed >= motion.plan.duration_s
                else:
                    ref_pos, ref_quat = motion.path.reference(elapsed)
                    seed = dict(zip(self._names, self._reference, strict=True))
                    kin = self._kinematics
                    if kin is None:
                        raise RobotError("unsupported_profile", "tool.pose.linear/1 requires MuJoCo kinematics")
                    solved = kin.ik_step(
                        seed,
                        ref_pos,
                        ref_quat,
                        joint_names=self._arm_names,
                        joint_limits={s.name: (s.low, s.high) for s in self._servos[:5]},
                        damping=0.03,
                        max_iters=10,
                        rot_weight=0.3,
                        step_limit=0.08,
                    )
                    prev_arm = self._reference[:5]
                    next_arm = [solved[name] for name in self._arm_names]
                    self._reference[:5] = next_arm
                    if dt > 0:
                        rates[:5] = [(nxt - prv) / dt for nxt, prv in zip(next_arm, prev_arm, strict=True)]
                    done_ref = elapsed >= motion.path.duration_s and all(
                        abs(nxt - prv) <= 1e-4 for nxt, prv in zip(next_arm, prev_arm, strict=True)
                    )
                if done_ref:
                    self._arm_motion = _HoldingGoal(motion.activity_id)
                activities[motion.activity_id] = ActivityStatus("finishing" if done_ref else "executing")
                wrote = True

        if self._gripper_motion is not None:
            g_motion = self._gripper_motion
            if isinstance(g_motion, _HoldingGoal):
                activities[g_motion.activity_id] = ActivityStatus("finishing")
            elif not valid:
                activities[g_motion.activity_id] = ActivityStatus("executing")
            else:
                delta = g_motion.target_rad - self._reference[5]
                step = g_motion.speed_rad_s * dt if dt > 0 else abs(delta)
                move = max(-step, min(step, delta))
                self._reference[5] += move
                rates[5] = move / dt if dt > 0 else 0.0
                done_ref = abs(g_motion.target_rad - self._reference[5]) <= g_motion.tolerance_rad
                if done_ref:
                    self._gripper_motion = _HoldingGoal(g_motion.activity_id)
                activities[g_motion.activity_id] = ActivityStatus("finishing" if done_ref else "executing")
                wrote = True

        if valid and wrote and self._torque_enabled:
            self._write_references()
        elif valid and not self._torque_enabled:
            self._reference = list(self._positions)

        self._reference_velocity = rates
        self._reference_acceleration = (
            [(r - p) / dt for r, p in zip(rates, previous_velocity, strict=True)] if dt > 0 else [0.0] * len(rates)
        )

        arm_still = all(abs(v) <= self._arm_limits.settle_velocity for v in self._velocities[:5])
        self._arm_still_for = self._arm_still_for + dt if arm_still else 0.0
        grip_still = abs(self._velocities[5]) <= self._arm_limits.settle_velocity
        self._gripper_still_for = self._gripper_still_for + dt if grip_still else 0.0

        all_pos = self._all_positions_map()
        kin_snap = self._kinematics.snapshot(all_pos) if self._kinematics is not None else None
        transforms = kin_snap.transforms if kin_snap is not None else []
        with self._transforms_lock:
            self._latest_transforms = transforms
        arm_values: dict[str, Any] = {
            "positions": dict(zip(self._arm_names, self._positions[:5], strict=True)),
            "velocities": dict(zip(self._arm_names, self._velocities[:5], strict=True)),
            "loads_pct": dict(zip(self._arm_names, self._loads[:5], strict=True)),
            "voltages_v": dict(zip(self._arm_names, self._voltages[:5], strict=True)),
            "temperatures_c": dict(zip(self._arm_names, self._temps[:5], strict=True)),
            "torque_enabled": self._torque_enabled,
        }
        if kin_snap is not None and kin_snap.tool_pose is not None:
            tool_pos, tool_quat = kin_snap.tool_pose
            arm_values["tool"] = {"frame_id": "world", "position_m": tool_pos, "orientation_xyzw": tool_quat}

        g_name = self._servos[5].name
        gripper_values: dict[str, Any] = {
            "positions": {g_name: self._positions[5]},
            "velocities": {g_name: self._velocities[5]},
            "width_m": self._rad_to_width_m(self._positions[5]),
            "loads_pct": {g_name: self._loads[5]},
            "voltages_v": {g_name: self._voltages[5]},
            "temperatures_c": {g_name: self._temps[5]},
            "torque_enabled": self._torque_enabled,
        }
        ts = str(round(self._time * 1e9))
        return Feedback(
            execution_time_s=self._time,
            samples={
                "arm": Sample(
                    source=f"so101_real:{self._port}:arm",
                    provenance="sensed",
                    clock_id="so101_host",
                    clock_epoch=self._world_id,
                    capture_time_ns=ts,
                    valid=valid,
                    values=arm_values,
                ),
                "gripper": Sample(
                    source=f"so101_real:{self._port}:gripper",
                    provenance="sensed",
                    clock_id="so101_host",
                    clock_epoch=self._world_id,
                    capture_time_ns=ts,
                    valid=valid,
                    values=gripper_values,
                ),
            },
            activities=activities,
            stopped={
                "arm": self._arm_motion is None and self._arm_still_for >= self._arm_limits.settle_time_s,
                "gripper": self._gripper_motion is None
                and self._gripper_still_for >= self._gripper_width_limits.settle_time_s,
            },
            holding={
                "arm": dict(zip(self._arm_names, self._reference[:5], strict=True)),
                "gripper": {g_name: self._reference[5]},
            },
            references={"arm": self._arm_reference()},
            transforms=transforms,
            lag_s=0.0,
        )

    def close(self) -> None:
        self._stack.close()
