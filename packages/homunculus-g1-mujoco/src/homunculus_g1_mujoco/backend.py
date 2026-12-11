"""Unitree G1 CPU MuJoCo backend for homunculus.

Runs a free-standing walking Unitree G1 (with arms, Dex3-1 hands, and head RGB-D camera) inside
either a compiled `.mjb`, a MuJoCo `.xml` scene, or an empty floor. Exposes the exact Layer-0
`homunculus` interface (`base.planar_velocity/1` with `goal` + `stream` so core `Runtime`
auto-synthesizes `base.planar_move/1` / `homunculus goal move`, `joints.trajectory/1`,
`joints.smooth/1`, `hand.posture/1`, RGB-D `observe`, `ground clearance`, and `doctor`).
"""

from __future__ import annotations

import io
import json
import math
import os
import secrets
import struct
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, assert_never

import mujoco
import numpy as np
from PIL import Image

from homunculus.models import (
    BackendInfo,
    BaseVelocityLimits,
    BaseVelocityTarget,
    CameraImage,
    ClockInfo,
    FrameTransform,
    HandPostureLimits,
    JointLimit,
    JointTrajectoryLimits,
    OperationSpec,
    Pose,
    ProfileBinding,
    RobotError,
    Sample,
    SensorInfo,
)
from homunculus.profiles import (
    ActivityStatus,
    JointPathJudge,
    JointReference,
    PostureJudge,
    VelocityJudge,
)
from homunculus.runtime import (
    Backend,
    BackendFacts,
    Clock,
    Feedback,
    Frame,
    GoalCommand,
    ResourceSpec,
    StartupError,
    SystemClock,
)
from homunculus.smooth import JointSmoothLimits
from homunculus.studio_host import ManualClock

from .policy import (
    CONTROL_DT,
    DEFAULT_POLICY,
    LEG_JOINTS,
    LEG_KD,
    LEG_KP,
    LEG_STANCE,
    WAIST_JOINTS,
    UnitreeWalkPolicy,
)

PERIOD_S = 0.02  # 50 Hz matches Unitree's walking policy tick
MAX_CATCH_UP_S = 0.1
STOP_DEADLINE_WALL_S = 5.0
PREFIX = "g1/"
ZERO_VELOCITY = {"forward_m_s": 0.0, "left_m_s": 0.0, "yaw_rate_rad_s": 0.0}

# Canonical G1 EDU arm & hand definitions matching packages/homunculus-g1-real/body.toml
ARM_SPECS: dict[str, dict[str, Any]] = {
    "left_arm": {
        "joints": [
            "left_shoulder_pitch_joint",
            "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint",
            "left_elbow_joint",
            "left_wrist_roll_joint",
            "left_wrist_pitch_joint",
            "left_wrist_yaw_joint",
        ],
        "home": [0.2, 0.2, 0.0, 0.9, 0.0, 0.0, 0.0],
        "lower": [-2.989, -1.488, -2.518, -0.947, -1.872, -1.514, -1.514],
        "upper": [2.570, 2.151, 2.518, 1.994, 1.872, 1.514, 1.514],
        "max_velocity": 1.2,
        "max_acceleration": 4.0,
    },
    "right_arm": {
        "joints": [
            "right_shoulder_pitch_joint",
            "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint",
            "right_elbow_joint",
            "right_wrist_roll_joint",
            "right_wrist_pitch_joint",
            "right_wrist_yaw_joint",
        ],
        "home": [0.2, -0.2, 0.0, 0.9, 0.0, 0.0, 0.0],
        "lower": [-2.989, -2.151, -2.518, -0.947, -1.872, -1.514, -1.514],
        "upper": [2.570, 1.488, 2.518, 1.994, 1.872, 1.514, 1.514],
        "max_velocity": 1.2,
        "max_acceleration": 4.0,
    },
}

HAND_SPECS: dict[str, dict[str, Any]] = {
    "left_hand": {
        "joints": [
            "left_hand_thumb_0_joint",
            "left_hand_thumb_1_joint",
            "left_hand_thumb_2_joint",
            "left_hand_index_0_joint",
            "left_hand_index_1_joint",
            "left_hand_middle_0_joint",
            "left_hand_middle_1_joint",
        ],
        "home": [0.0] * 7,
        "postures": {
            "open": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "pinch": [0.0, 0.4, 0.8, -0.9, -0.9, 0.0, 0.0],
            "closed": [0.0, 0.6, 1.2, -1.2, -1.4, -1.2, -1.4],
        },
        "max_speed_rad_s": 1.5,
    },
    "right_hand": {
        "joints": [
            "right_hand_thumb_0_joint",
            "right_hand_thumb_1_joint",
            "right_hand_thumb_2_joint",
            "right_hand_index_0_joint",
            "right_hand_index_1_joint",
            "right_hand_middle_0_joint",
            "right_hand_middle_1_joint",
        ],
        "home": [0.0] * 7,
        "postures": {
            "open": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "pinch": [0.0, -0.4, -0.8, 0.9, 0.9, 0.0, 0.0],
            "closed": [0.0, -0.6, -1.2, 1.2, 1.4, 1.2, 1.4],
        },
        "max_speed_rad_s": 1.5,
    },
}


def _parse_bool(name: str, value: bool | str) -> bool:
    if isinstance(value, bool):
        return value
    low = value.strip().lower()
    if low in ("true", "1", "yes"):
        return True
    if low in ("false", "0", "no"):
        return False
    raise StartupError(f"backend option {name}={value!r} must be 'true' or 'false'")


def _parse_pose(raw: str | Sequence[float] | None) -> tuple[float, float, float]:
    if raw is None:
        return (0.0, 0.0, 0.0)
    parts = [float(p) for p in raw.replace(",", " ").split()] if isinstance(raw, str) else [float(p) for p in raw]
    if len(parts) != 3:
        raise StartupError(f"pose must be 3 numbers (x, y, yaw_deg), got {raw!r}")
    return (parts[0], parts[1], parts[2])


def _rot_to_quat_xyzw(mat: np.ndarray) -> list[float]:
    """Convert a 3x3 rotation matrix to a unit [x, y, z, w] quaternion."""
    m = mat
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (float(m[2, 1] - m[1, 2])) / s
        y = (float(m[0, 2] - m[2, 0])) / s
        z = (float(m[1, 0] - m[0, 1])) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + float(m[0, 0] - m[1, 1] - m[2, 2])) * 2.0
        w = (float(m[2, 1] - m[1, 2])) / s
        x = 0.25 * s
        y = (float(m[0, 1] + m[1, 0])) / s
        z = (float(m[0, 2] + m[2, 0])) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + float(m[1, 1] - m[0, 0] - m[2, 2])) * 2.0
        w = (float(m[0, 2] - m[2, 0])) / s
        x = (float(m[0, 1] + m[1, 0])) / s
        y = 0.25 * s
        z = (float(m[1, 2] + m[2, 1])) / s
    else:
        s = math.sqrt(1.0 + float(m[2, 2] - m[0, 0] - m[1, 1])) * 2.0
        w = (float(m[1, 0] - m[0, 1])) / s
        x = (float(m[0, 2] + m[2, 0])) / s
        y = (float(m[1, 2] + m[2, 1])) / s
        z = 0.25 * s
    norm = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    return [x / norm, y / norm, z / norm, w / norm]


def _npy_bytes(arr: np.ndarray) -> bytes:
    """Serialize a contiguous 2D float32 numpy array to .npy format 1.0."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    h, w = f32.shape
    header = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({h}, {w}), }}"
    header += " " * (-(10 + len(header) + 1) % 64) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode("latin1") + f32.tobytes()


def _quat_tilt_deg(wxyz: np.ndarray) -> float:
    _w, x, y, _z = float(wxyz[0]), float(wxyz[1]), float(wxyz[2]), float(wxyz[3])
    cos_t = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    return math.degrees(math.acos(cos_t))


def build_g1_model(
    scene_path: Path | None,
    *,
    pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
    g1_xml: Path | None = None,
) -> mujoco.MjModel:
    """Load a compiled `.mjb` directly, or compose `scene.xml` + Menagerie G1 with hands + head camera."""
    if scene_path is not None and scene_path.suffix.lower() == ".mjb":
        return mujoco.MjModel.from_binary_path(str(scene_path))

    if scene_path is None:
        spec = mujoco.MjSpec.from_string(
            '<mujoco model="g1_floor">'
            '<option timestep="0.002" integrator="implicitfast"/>'
            '<visual><global offwidth="1280" offheight="720"/></visual>'
            "<worldbody>"
            '<light pos="0 0 4" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>'
            '<geom name="floor" type="plane" size="30 30 0.1" rgba="0.78 0.78 0.78 1"/>'
            "</worldbody>"
            "</mujoco>"
        )
    else:
        spec = mujoco.MjSpec.from_file(str(scene_path))

    if g1_xml is None:
        import mujoco_menagerie

        g1_xml = mujoco_menagerie.get("unitree_g1").path() / "g1_with_hands.xml"
    if not g1_xml.is_file():
        raise StartupError(f"G1 model XML not found at {g1_xml}")

    robot_spec = mujoco.MjSpec.from_file(str(g1_xml))
    x0, y0, yaw_deg = pose
    yaw0 = math.radians(yaw_deg)
    frame = spec.worldbody.add_frame(pos=[x0, y0, 0.0], quat=[math.cos(yaw0 / 2.0), 0.0, 0.0, math.sin(yaw0 / 2.0)])
    spec.attach(robot_spec, prefix=PREFIX, frame=frame)

    torso = next((b for b in spec.bodies if b.name == PREFIX + "torso_link"), None)
    if torso is None:
        raise StartupError("attached G1 model has no 'g1/torso_link' body")
    # Head RGB-D camera: 0.12 m forward, 0.43 m up from torso_link, pitched 25 deg down (matches walk_g1.py)
    pitch = math.radians(25.0)
    forward = np.array([math.cos(pitch), 0.0, -math.sin(pitch)], dtype=np.float64)
    up = np.array([math.sin(pitch), 0.0, math.cos(pitch)], dtype=np.float64)
    right = np.cross(forward, up)
    fovy = 2.0 * math.degrees(math.atan(math.tan(math.radians(50.0)) * 480.0 / 640.0))
    torso.add_camera(name="head", pos=[0.12, 0.0, 0.43], xyaxes=[*right.tolist(), *up.tolist()], fovy=fovy)
    return spec.compile()


@dataclass
class _Motion:
    activity_id: str
    started: float
    columns: list[int]
    judge: JointPathJudge | PostureJudge

    @property
    def active(self) -> bool:
        return self.judge.status is None or self.judge.status.phase in ("executing", "finishing")


@dataclass
class _Group:
    spec: ResourceSpec
    limits: JointTrajectoryLimits | HandPostureLimits
    qpos_adr: np.ndarray
    dof_adr: np.ndarray
    act_ids: np.ndarray
    home: list[float]
    still_speed: float
    settle_time_s: float
    reference: list[float] = field(default_factory=list)
    reference_velocity: list[float] = field(default_factory=list)
    reference_acceleration: list[float] = field(default_factory=list)
    motion: _Motion | None = None
    still_for: float = 0.0


@dataclass
class _BaseMotion:
    activity_id: str
    judge: VelocityJudge | None  # None for open-ended track() streams judged by Runtime's PlanarMoveJudge
    command: BaseVelocityTarget

    @property
    def active(self) -> bool:
        if self.judge is None:
            return True
        return self.judge.status is None or self.judge.status.phase in ("executing", "finishing")


@dataclass
class _Base:
    spec: ResourceSpec
    limits: BaseVelocityLimits
    motion: _BaseMotion | None = None
    still_for: float = 0.0


class _Telemetry:
    """Ground-truth episode telemetry recorded outside /workspace for verifier grading."""

    def __init__(self, path: Path | None, task_cfg: dict[str, Any], model: mujoco.MjModel) -> None:
        self._path = path
        self._cfg = task_cfg
        self._model = model
        self._last_flush = 0.0
        self._last_sample_t = -1.0
        self.reset(model, None)

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData | None) -> None:
        self.trajectory: list[dict[str, float]] = []
        self.cameras_captured: list[dict[str, Any]] = []
        self.min_pelvis_z = 10.0
        self.max_tilt_deg = 0.0
        self.fallen = False
        self.doors: dict[str, dict[str, float]] = {}
        self.bodies: dict[str, dict[str, Any]] = {}
        self.rooms_entered: dict[str, bool] = dict.fromkeys(self._cfg.get("rooms", {}), False)
        self.room_min_dist: dict[str, float] = dict.fromkeys(self._cfg.get("rooms", {}), 999.0)
        self.robot_contacts: dict[str, float] = {}
        self._last_sample_t = -1.0
        if data is not None:
            for jname in self._cfg.get("watch_doors", ()):
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                if jid >= 0:
                    deg = math.degrees(float(data.qpos[model.jnt_qposadr[jid]]))
                    self.doors[jname] = {
                        "initial_deg": round(deg, 3),
                        "final_deg": round(deg, 3),
                        "max_abs_delta_deg": 0.0,
                        "max_abs_omega_deg_s": 0.0,
                    }
            for bname in self._cfg.get("watch_bodies", ()):
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
                if bid >= 0:
                    pos = [round(float(v), 4) for v in data.xpos[bid]]
                    self.bodies[bname] = {
                        "initial_pos": pos,
                        "final_pos": list(pos),
                        "max_disp_m": 0.0,
                        "max_tilt_deg": 0.0,
                    }

    def record_step(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        pose: tuple[float, float, float],
        height: float,
        tilt_deg: float,
        fallen: bool,
        robot_body_ids: set[int],
    ) -> None:
        self.min_pelvis_z = min(self.min_pelvis_z, height)
        self.max_tilt_deg = max(self.max_tilt_deg, tilt_deg)
        if fallen:
            self.fallen = True
        x, y, yaw = pose
        if data.time - self._last_sample_t >= 0.2 - 1e-6:
            self._last_sample_t = float(data.time)
            self.trajectory.append(
                {
                    "t": round(float(data.time), 3),
                    "x": round(x, 4),
                    "y": round(y, 4),
                    "yaw_deg": round(math.degrees(yaw), 2),
                    "z": round(height, 4),
                    "tilt_deg": round(tilt_deg, 2),
                }
            )
        for room, box in self._cfg.get("rooms", {}).items():
            x0, y0, x1, y1 = (float(v) for v in box)
            dx = max(x0 - x, 0.0, x - x1)
            dy = max(y0 - y, 0.0, y - y1)
            dist = math.hypot(dx, dy)
            self.room_min_dist[room] = min(self.room_min_dist[room], dist)
            if dist <= 0.0:
                self.rooms_entered[room] = True
        for jname, stats in self.doors.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                deg = math.degrees(float(data.qpos[model.jnt_qposadr[jid]]))
                omega = abs(math.degrees(float(data.qvel[model.jnt_dofadr[jid]])))
                stats["final_deg"] = round(deg, 3)
                stats["max_abs_delta_deg"] = round(max(stats["max_abs_delta_deg"], abs(deg - stats["initial_deg"])), 3)
                stats["max_abs_omega_deg_s"] = round(max(stats["max_abs_omega_deg_s"], omega), 3)
        for bname, stats in self.bodies.items():
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                pos = [float(v) for v in data.xpos[bid]]
                init = stats["initial_pos"]
                disp = math.dist(pos[:2], init[:2])
                btilt = _quat_tilt_deg(data.xquat[bid])
                stats["final_pos"] = [round(v, 4) for v in pos]
                stats["max_disp_m"] = round(max(stats["max_disp_m"], disp), 4)
                stats["max_tilt_deg"] = round(max(stats["max_tilt_deg"], btilt), 2)
        # Contact force tracking against non-floor environment bodies
        force_buf = np.zeros(6, dtype=np.float64)
        for idx in range(data.ncon):
            con = data.contact[idx]
            b1 = int(model.geom_bodyid[con.geom1])
            b2 = int(model.geom_bodyid[con.geom2])
            if (b1 in robot_body_ids) == (b2 in robot_body_ids):
                continue
            other = b2 if b1 in robot_body_ids else b1
            if other == 0:
                continue  # worldbody (floor/walls)
            other_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, other) or f"body_{other}"
            mujoco.mj_contactForce(model, data, idx, force_buf)
            mag = float(np.linalg.norm(force_buf[:3]))
            if mag > self.robot_contacts.get(other_name, 0.0):
                self.robot_contacts[other_name] = round(mag, 2)

        now = time.monotonic()
        if self._path is not None and now - self._last_flush >= 1.0:
            self.flush()

    def record_capture(self, camera: str, sim_time_s: float, pose: tuple[float, float, float]) -> None:
        self.cameras_captured.append(
            {
                "t": round(sim_time_s, 3),
                "camera": camera,
                "x": round(pose[0], 4),
                "y": round(pose[1], 4),
                "yaw_deg": round(math.degrees(pose[2]), 2),
            }
        )
        self.flush()

    def snapshot(self) -> dict[str, Any]:
        return {
            "fallen": self.fallen,
            "min_pelvis_z": round(self.min_pelvis_z, 4),
            "max_tilt_deg": round(self.max_tilt_deg, 2),
            "doors": self.doors,
            "bodies": self.bodies,
            "rooms_entered": self.rooms_entered,
            "room_min_dist": {k: round(v, 4) for k, v in self.room_min_dist.items()},
            "robot_contacts": self.robot_contacts,
            "cameras_captured": self.cameras_captured,
            "trajectory": self.trajectory,
        }

    def flush(self) -> None:
        if self._path is None:
            return
        self._last_flush = time.monotonic()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.snapshot(), indent=2), encoding="utf-8")
        os.replace(tmp, self._path)


def robots(
    scene: str | None = None,
    policy: str | None = None,
    pose: str | None = None,
    robot_id: str = "g1",
    clock_mode: Literal["stepped", "realtime"] = "stepped",
    brake_lead_s: float | str = 0.12,
    smooth: bool | str = True,
    task_config: str | None = None,
    telemetry: str | None = None,
    g1_xml: str | None = None,
    settle_s: float | str = 0.6,
) -> dict[str, Backend]:
    """Backend factory for `--backend g1_mujoco`."""
    if clock_mode not in ("stepped", "realtime"):
        raise StartupError(f"clock_mode={clock_mode!r} must be 'stepped' or 'realtime'")
    clock: Clock = ManualClock() if clock_mode == "stepped" else SystemClock()
    task_cfg: dict[str, Any] = {}
    if task_config is not None:
        cfg_path = Path(task_config).expanduser().resolve()
        if not cfg_path.is_file():
            raise StartupError(f"task_config {cfg_path} not found")
        task_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    start_pose = _parse_pose(pose if pose is not None else task_cfg.get("robot_pose"))
    return {
        robot_id: G1MuJoCoBackend(
            clock=clock,
            scene=Path(scene).expanduser().resolve() if scene else None,
            policy_path=Path(policy).expanduser().resolve() if policy else DEFAULT_POLICY,
            pose=start_pose,
            clock_mode=clock_mode,
            brake_lead_s=float(brake_lead_s),
            smooth=_parse_bool("smooth", smooth),
            task_config=task_cfg,
            telemetry_path=Path(telemetry).expanduser().resolve() if telemetry else None,
            g1_xml=Path(g1_xml).expanduser().resolve() if g1_xml else None,
            settle_s=float(settle_s),
        )
    }


class G1MuJoCoBackend(Backend):
    """CPU MuJoCo backend for a walking Unitree G1 with arms, hands, and calibrated RGB-D head camera."""

    reports_goal_samples = True

    def __init__(
        self,
        *,
        clock: Clock,
        scene: Path | None = None,
        policy_path: Path = DEFAULT_POLICY,
        pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
        clock_mode: Literal["stepped", "realtime"] = "stepped",
        brake_lead_s: float = 0.12,
        smooth: bool = True,
        task_config: dict[str, Any] | None = None,
        telemetry_path: Path | None = None,
        g1_xml: Path | None = None,
        settle_s: float = 0.6,
    ) -> None:
        self._clock = clock
        self._clock_mode = clock_mode
        self._smooth = smooth
        self._pose = pose
        self._task_config = dict(task_config or {})
        self._settle_s = settle_s
        self._lock = threading.RLock()
        self._instance = secrets.token_hex(4)
        self._world = 0
        self._last: float | None = None
        self._behind = 0.0
        self._lag = 0.0

        self._model = build_g1_model(scene, pose=pose, g1_xml=g1_xml)
        self._data = mujoco.MjData(self._model)
        self._policy = UnitreeWalkPolicy(policy_path)
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}

        # Configure the 12 leg actuators with Unitree's walking gains
        self._legs_q = np.array([self._model.joint(PREFIX + n).qposadr[0] for n in LEG_JOINTS], dtype=int)
        self._legs_v = np.array([self._model.joint(PREFIX + n).dofadr[0] for n in LEG_JOINTS], dtype=int)
        self._legs_u = np.array([self._model.actuator(PREFIX + n).id for n in LEG_JOINTS], dtype=int)
        self._model.actuator_gainprm[self._legs_u, 0] = LEG_KP
        self._model.actuator_biasprm[self._legs_u, 1] = -LEG_KP
        self._model.actuator_biasprm[self._legs_u, 2] = -LEG_KD

        self._waist_u = np.array([self._model.actuator(PREFIX + n).id for n in WAIST_JOINTS], dtype=int)

        free_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, PREFIX + "floating_base_joint")
        if free_id < 0:
            free_id = next(
                j
                for j in range(self._model.njnt)
                if self._model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                and (mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith(PREFIX)
            )
        self._fq = int(self._model.jnt_qposadr[free_id])
        self._fv = int(self._model.jnt_dofadr[free_id])
        self._pelvis_body = int(self._model.jnt_bodyid[free_id])
        self._robot_body_ids = {
            b
            for b in range(self._model.nbody)
            if (mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(PREFIX)
        }
        self._policy_every = max(1, round(CONTROL_DT / float(self._model.opt.timestep)))
        self._sim_steps = 0
        self._pose_hist: deque[tuple[float, float, float, float]] = deque()

        self._groups = self._build_groups()
        self._base = _Base(
            spec=ResourceSpec(id="base", role="mobile_base", joints=[], controller="g1_mujoco_walk"),
            limits=BaseVelocityLimits(
                profile="base.planar_velocity/1",
                control_point="pelvis",
                frames=["base_heading"],
                max_forward_m_s=0.45,
                max_left_m_s=0.25,
                max_yaw_rate_rad_s=0.7,
                max_goal_duration_s=15.0,
                min_update_validity_wall_s=0.05,
                max_update_validity_wall_s=2.0,
                transient_s=1.0,
                max_tracking_error_m_s=0.18,
                max_tracking_error_rad_s=0.35,
                max_tracking_error_ratio=0.35,
                max_tracking_error_duration_s=1.5,
                tracking_window_s=0.6,
                stop_speed_m_s=0.10,
                stop_yaw_rate_rad_s=0.15,
                settle_time_s=0.35,
                brake_lead_s=brake_lead_s,
            ),
        )
        self._cameras = self._discover_cameras()
        self._orig_geom_rgba = self._model.geom_rgba.copy()
        self._orig_geom_contype = self._model.geom_contype.copy()
        self._orig_geom_conaffinity = self._model.geom_conaffinity.copy()
        self._orig_body_pos = self._model.body_pos.copy()
        self._orig_body_quat = self._model.body_quat.copy()
        self._telemetry = _Telemetry(telemetry_path, self._task_config, self._model)
        self._reset_world()

    def _build_groups(self) -> dict[str, _Group]:
        groups: dict[str, _Group] = {}
        for gid, spec in ARM_SPECS.items():
            joints = list(spec["joints"])
            q_adr = np.array([self._model.joint(PREFIX + j).qposadr[0] for j in joints], dtype=int)
            d_adr = np.array([self._model.joint(PREFIX + j).dofadr[0] for j in joints], dtype=int)
            u_ids = np.array([self._model.actuator(PREFIX + j).id for j in joints], dtype=int)
            limits = JointTrajectoryLimits(
                profile="joints.trajectory/1",
                joints=[
                    JointLimit(
                        name=name,
                        unit="rad",
                        min_position=lo,
                        max_position=hi,
                        max_velocity=spec["max_velocity"],
                        max_acceleration=spec["max_acceleration"],
                    )
                    for name, lo, hi in zip(joints, spec["lower"], spec["upper"], strict=True)
                ],
                max_points=64,
                max_duration_s=30.0,
                start_position_tolerance=0.08,
                start_velocity_tolerance=0.2,
                path_tolerance=0.15,
                goal_tolerance=0.03,
                settle_velocity=0.06,
                settle_time_s=0.2,
            )
            groups[gid] = _Group(
                spec=ResourceSpec(id=gid, role=gid, joints=joints, controller="g1_mujoco_arm_position"),
                limits=limits,
                qpos_adr=q_adr,
                dof_adr=d_adr,
                act_ids=u_ids,
                home=list(spec["home"]),
                still_speed=0.06,
                settle_time_s=0.2,
            )
        for gid, spec in HAND_SPECS.items():
            joints = list(spec["joints"])
            # Some G1 variants omit hand joints; skip cleanly if absent.
            if any(mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, PREFIX + j) < 0 for j in joints):
                continue
            q_adr = np.array([self._model.joint(PREFIX + j).qposadr[0] for j in joints], dtype=int)
            d_adr = np.array([self._model.joint(PREFIX + j).dofadr[0] for j in joints], dtype=int)
            u_ids = np.array([self._model.actuator(PREFIX + j).id for j in joints], dtype=int)
            postures = {pname: dict(zip(joints, angles, strict=True)) for pname, angles in spec["postures"].items()}
            limits = HandPostureLimits(
                profile="hand.posture/1",
                postures=postures,
                max_speed_rad_s=spec["max_speed_rad_s"],
                goal_tolerance_rad=0.08,
                settle_time_s=0.2,
            )
            groups[gid] = _Group(
                spec=ResourceSpec(id=gid, role=gid, joints=joints, controller="g1_mujoco_hand_position"),
                limits=limits,
                qpos_adr=q_adr,
                dof_adr=d_adr,
                act_ids=u_ids,
                home=list(spec["home"]),
                still_speed=0.08,
                settle_time_s=0.2,
            )
        return groups

    def _discover_cameras(self) -> dict[str, dict[str, Any]]:
        cams: dict[str, dict[str, Any]] = {}
        for cam_id in range(self._model.ncam):
            name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_CAMERA, cam_id)
            if not name:
                continue
            is_head = name == "head"
            cams[name] = {
                "id": cam_id,
                "width": 640,
                "height": 480,
                "depth": is_head,
                "role": "robot" if is_head else "spectator",
            }
        return cams

    def _world_id(self) -> str:
        return f"g1-mujoco-world-{self._instance}-{self._world}"

    def _root_pose_height_tilt(self) -> tuple[tuple[float, float, float], float, float]:
        fq = self._fq
        w, x, y, z = (float(self._data.qpos[fq + 3 + i]) for i in range(4))
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        tilt_rad = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y))))
        return (
            (float(self._data.qpos[fq]), float(self._data.qpos[fq + 1]), yaw),
            float(self._data.qpos[fq + 2]),
            tilt_rad,
        )

    def _base_velocity_heading(self, yaw: float) -> tuple[float, float, float]:
        """Full-gait-cycle (0.8 s) smoothed heading-frame velocity when braking/standing, short window when moving."""
        if len(self._pose_hist) >= 2:
            t1, x1, y1, yaw1 = self._pose_hist[-1]
            # Use full 0.8 s gait period when braking/idle (cancels stepping-in-place sway cleanly),
            # and a responsive 0.15 s window while actively commanded.
            target_win = 0.15 if (self._base.motion is not None and self._base.motion.active) else 0.78
            t0, x0, y0, yaw0 = self._pose_hist[0]
            for sample in self._pose_hist:
                if t1 - sample[0] >= target_win - 1e-9:
                    t0, x0, y0, yaw0 = sample
                else:
                    break
            dt = t1 - t0
            if dt >= 0.05:
                vx_w = (x1 - x0) / dt
                vy_w = (y1 - y0) / dt
                d_yaw = (yaw1 - yaw0 + math.pi) % (2.0 * math.pi) - math.pi
                c, s = math.cos(yaw), math.sin(yaw)
                return (c * vx_w + s * vy_w, -s * vx_w + c * vy_w, d_yaw / dt)
        fv = self._fv
        vx_w = float(self._data.qvel[fv])
        vy_w = float(self._data.qvel[fv + 1])
        wz = float(self._data.qvel[fv + 5])
        c, s = math.cos(yaw), math.sin(yaw)
        return (c * vx_w + s * vy_w, -s * vx_w + c * vy_w, wz)

    def _gravity_in_body(self) -> np.ndarray:
        fq = self._fq
        w, x, y, z = (float(self._data.qpos[fq + 3 + i]) for i in range(4))
        return np.array([2.0 * (-z * x + w * y), -2.0 * (z * y + w * x), 1.0 - 2.0 * (w * w + z * z)], dtype=np.float64)

    def _apply_task_overlay(self) -> None:
        """Apply per-task door angles, body poses, and hidden/visible props without reloading .mjb."""
        self._model.geom_rgba[:] = self._orig_geom_rgba
        self._model.geom_contype[:] = self._orig_geom_contype
        self._model.geom_conaffinity[:] = self._orig_geom_conaffinity
        self._model.body_pos[:] = self._orig_body_pos
        self._model.body_quat[:] = self._orig_body_quat

        # Robot start pose override (works on precompiled .mjb regardless of compile-time pose)
        x0, y0, yaw_deg = self._pose
        yaw0 = math.radians(yaw_deg)
        fq = self._fq
        self._data.qpos[fq] = x0
        self._data.qpos[fq + 1] = y0
        self._data.qpos[fq + 2] = 0.80
        self._data.qpos[fq + 3 : fq + 7] = [math.cos(yaw0 / 2.0), 0.0, 0.0, math.sin(yaw0 / 2.0)]

        for jname, deg in self._task_config.get("joints_deg", {}).items():
            jid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                self._data.qpos[self._model.jnt_qposadr[jid]] = math.radians(float(deg))

        for bname, spec in self._task_config.get("bodies", {}).items():
            bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid < 0:
                continue
            visible = bool(spec.get("visible", True))
            if not visible:
                for gid in range(self._model.ngeom):
                    if int(self._model.geom_bodyid[gid]) == bid:
                        self._model.geom_rgba[gid, 3] = 0.0
                        self._model.geom_contype[gid] = 0
                        self._model.geom_conaffinity[gid] = 0
            if "pos" in spec:
                pos = [float(v) for v in spec["pos"]]
                yaw_b = math.radians(float(spec.get("yaw_deg", 0.0)))
                quat = [math.cos(yaw_b / 2.0), 0.0, 0.0, math.sin(yaw_b / 2.0)]
                # Free-joint body vs static/mocap body
                jnum = int(self._model.body_jntnum[bid])
                jadr = int(self._model.body_jntadr[bid])
                if jnum == 1 and self._model.jnt_type[jadr] == mujoco.mjtJoint.mjJNT_FREE:
                    qadr = int(self._model.jnt_qposadr[jadr])
                    self._data.qpos[qadr : qadr + 3] = pos
                    self._data.qpos[qadr + 3 : qadr + 7] = quat
                else:
                    self._model.body_pos[bid] = pos
                    self._model.body_quat[bid] = quat

    def _reset_world(self) -> None:
        with self._lock:
            mujoco.mj_resetData(self._model, self._data)
            self._apply_task_overlay()
            self._data.qpos[self._legs_q] = LEG_STANCE
            self._data.ctrl[:] = 0.0
            self._data.ctrl[self._legs_u] = LEG_STANCE
            self._data.ctrl[self._waist_u] = 0.0
            for group in self._groups.values():
                self._data.qpos[group.qpos_adr] = group.home
                self._data.ctrl[group.act_ids] = group.home
                group.reference = list(group.home)
                group.reference_velocity = [0.0] * len(group.home)
                group.reference_acceleration = [0.0] * len(group.home)
                group.motion = None
                group.still_for = group.settle_time_s
            self._base.motion = None
            self._base.still_for = self._base.limits.settle_time_s
            self._policy.reset()
            self._sim_steps = 0
            self._behind = 0.0
            self._lag = 0.0
            self._last = None
            mujoco.mj_forward(self._model, self._data)

            # Settle standing G1 before recording baseline telemetry and handing over to the agent.
            n_settle = round(self._settle_s / float(self._model.opt.timestep))
            for _ in range(n_settle):
                self._step_physics_once(np.zeros(3, dtype=np.float64))
            self._data.time = 0.0
            self._pose_hist.clear()
            p0, _, _ = self._root_pose_height_tilt()
            self._pose_hist.append((0.0, p0[0], p0[1], p0[2]))
            self._world += 1
            self._telemetry.reset(self._model, self._data)
            self._telemetry.flush()

    def _step_physics_once(self, want_vel: np.ndarray) -> None:
        if self._sim_steps % self._policy_every == 0:
            pose, _, _ = self._root_pose_height_tilt()
            ang_vel = self._data.qvel[self._fv + 3 : self._fv + 6].copy()
            leg_targets = self._policy.compute_leg_targets(
                pose_xy_yaw=np.array(pose, dtype=np.float64),
                ang_vel_body=ang_vel,
                gravity_body=self._gravity_in_body(),
                leg_q=self._data.qpos[self._legs_q].copy(),
                leg_v=self._data.qvel[self._legs_v].copy(),
                want_vel=want_vel,
            )
            self._data.ctrl[self._legs_u] = leg_targets
        self._data.ctrl[self._waist_u] = 0.0
        for group in self._groups.values():
            self._data.ctrl[group.act_ids] = group.reference
        mujoco.mj_step(self._model, self._data)
        self._sim_steps += 1

    def describe(self) -> BackendFacts:
        bindings: list[ProfileBinding] = [
            ProfileBinding(
                profile="base.planar_velocity/1",
                target="base",
                role="mobile_base",
                resources=["base"],
                modes=["goal", "stream"],
                controller="g1_mujoco_walk",
                assistance=(
                    "Unitree G1 walks on its own legs under a 50 Hz RL policy with drift-canceling pose feedback; "
                    "obstacles can stop or trip it, and it can fall (world.reset stands it up); "
                    "no collision avoidance"
                ),
                stop_deadline_wall_s=STOP_DEADLINE_WALL_S,
                limits=self._base.limits,
            )
        ]
        for gid, group in self._groups.items():
            limits = group.limits
            match limits:
                case JointTrajectoryLimits():
                    bindings.append(
                        ProfileBinding(
                            profile="joints.trajectory/1",
                            target=gid,
                            role=gid,
                            resources=[gid],
                            modes=["goal"],
                            controller=group.spec.controller,
                            assistance="MuJoCo position servos; no collision avoidance",
                            stop_deadline_wall_s=STOP_DEADLINE_WALL_S,
                            limits=limits,
                            replaceable=True,
                        )
                    )
                    if self._smooth:
                        bindings.append(
                            ProfileBinding(
                                profile="joints.smooth/1",
                                target=gid,
                                role=gid,
                                resources=[gid],
                                modes=["goal"],
                                controller=group.spec.controller,
                                assistance=(
                                    "auto-timed C2 quintic path on MuJoCo position servos; no collision avoidance"
                                ),
                                stop_deadline_wall_s=STOP_DEADLINE_WALL_S,
                                limits=JointSmoothLimits(
                                    profile="joints.smooth/1",
                                    joints=limits.joints,
                                    max_duration_s=limits.max_duration_s,
                                    start_position_tolerance=limits.start_position_tolerance,
                                    path_tolerance=limits.path_tolerance,
                                    goal_tolerance=limits.goal_tolerance,
                                    settle_velocity=limits.settle_velocity,
                                    settle_time_s=limits.settle_time_s,
                                ),
                                replaceable=True,
                            )
                        )
                case HandPostureLimits():
                    bindings.append(
                        ProfileBinding(
                            profile="hand.posture/1",
                            target=gid,
                            role=gid,
                            resources=[gid],
                            modes=["goal"],
                            controller=group.spec.controller,
                            assistance="each finger joint is driven toward the named posture at fixed speed",
                            stop_deadline_wall_s=STOP_DEADLINE_WALL_S,
                            limits=limits,
                            replaceable=True,
                        )
                    )
                case _:
                    assert_never(limits)

        specs = [self._base.spec, *(g.spec for g in self._groups.values())]
        sensors = [
            SensorInfo(
                id="base",
                kind="base_state",
                provenance="simulation_ground_truth",
                description="G1 pelvis pose in world, heading-frame velocity, height, tilt, and fallen state",
            ),
            *(
                SensorInfo(
                    id=gid,
                    kind="joint_state",
                    provenance="simulation_ground_truth",
                    description=f"joint positions and velocities of {gid}",
                )
                for gid in self._groups
            ),
            *(
                SensorInfo(
                    id=cname,
                    kind="camera" if cinfo["role"] == "robot" else "spectator_camera",
                    provenance="simulation_ground_truth",
                    description=(
                        f"{cinfo['width']}x{cinfo['height']} "
                        f"{'RGB + aligned metric depth' if cinfo['depth'] else 'RGB'} rendered by MuJoCo"
                    ),
                )
                for cname, cinfo in self._cameras.items()
            ),
        ]
        frames = ["world", "base_heading", *(c for c, info in self._cameras.items() if info["role"] == "robot")]
        return BackendFacts(
            info=BackendInfo(
                kind="g1_mujoco",
                physics="simulated",
                notice="Unitree G1 running in CPU MuJoCo under a pure-NumPy 12-leg walking policy.",
                versions={"mujoco": mujoco.__version__},
                notes=[
                    "Head camera is pitched 25 deg down on the torso; "
                    "use `homunculus ground clearance` before walking.",
                    "Walking policy steps in place at zero velocity; "
                    "closed-loop `goal move` handles ramp-up and braking.",
                ],
            ),
            world_id=self._world_id(),
            mode="walking_and_position_control",
            clock_mode=self._clock_mode,
            clocks=[
                ClockInfo(
                    id="mujoco_sim",
                    epoch=self._world_id(),
                    description=f"MuJoCo simulation time ({self._clock_mode}), zero at world reset",
                )
            ],
            frames=frames,
            sensors=sensors,
            revisions={"robot_description": "unitree-g1-mujoco", "calibration": "sim_exact"},
            resources=specs,
            bindings=bindings,
            concurrent=[[spec.id for spec in specs]],
            management=[
                OperationSpec(name="recover", scope="live"),
                OperationSpec(name="world.reset", scope="context_reset"),
            ],
            period_s=PERIOD_S,
        )

    def apply(self, activity_id: str, contract: GoalCommand) -> None:
        with self._lock:
            if isinstance(contract.judge, VelocityJudge):
                self._base.motion = _BaseMotion(activity_id, contract.judge, contract.judge.command)
                return
            group = self._groups[contract.resources[0]]
            if isinstance(contract.judge, JointPathJudge):
                columns = [group.spec.joints.index(name) for name in contract.judge.joints]
            else:
                columns = list(range(len(group.spec.joints)))
            group.motion = _Motion(activity_id, float(self._data.time), columns, contract.judge)

    def track(self, activity_id: str, target: str, setpoint: BaseVelocityTarget, limits: BaseVelocityLimits) -> None:
        with self._lock:
            if self._base.motion is not None and self._base.motion.activity_id == activity_id:
                self._base.motion.command = setpoint
                if self._base.motion.judge is not None:
                    self._base.motion.judge.command = setpoint
            else:
                self._base.motion = _BaseMotion(activity_id, None, setpoint)

    def stop(self, resources: Sequence[str]) -> None:
        with self._lock:
            for rid in resources:
                if rid == "base":
                    self._base.motion = None
                    self._base.still_for = 0.0
                elif rid in self._groups:
                    group = self._groups[rid]
                    group.motion = None
                    group.reference = [float(v) for v in self._data.qpos[group.qpos_adr]]
                    group.reference_velocity = [0.0] * len(group.reference)
                    group.reference_acceleration = [0.0] * len(group.reference)
                    group.still_for = 0.0

    def manage(self, operation: str, parameters: dict[str, Any]) -> dict[str, Any]:
        if operation == "recover":
            self.stop(parameters["resources"])
            return {}
        if operation == "world.reset":
            self._reset_world()
            return {"world_id": self._world_id()}
        raise RobotError("unsupported_operation", f"g1_mujoco has no operation {operation!r}", operation=operation)

    def _camera_optical_pose(self, cam_id: int) -> tuple[list[float], list[float]]:
        pos = [float(v) for v in self._data.cam_xpos[cam_id]]
        # MuJoCo camera frame: +X right, +Y up, -Z forward. Optical frame: +X right, +Y down, +Z forward.
        mat_mj = self._data.cam_xmat[cam_id].reshape(3, 3)
        mat_opt = mat_mj @ np.diag([1.0, -1.0, -1.0])
        return pos, _rot_to_quat_xyzw(mat_opt)

    def capture(self, sensor: str) -> list[Frame]:
        if sensor not in self._cameras:
            raise RobotError("unsupported_sensor", f"no camera named {sensor!r}")
        cinfo = self._cameras[sensor]
        width, height = int(cinfo["width"]), int(cinfo["height"])
        cam_id = int(cinfo["id"])
        with self._lock:
            key = (height, width)
            renderer = self._renderers.get(key)
            if renderer is None:
                renderer = mujoco.Renderer(self._model, height=height, width=width)
                self._renderers[key] = renderer
            renderer.disable_depth_rendering()
            renderer.update_scene(self._data, camera=cam_id)
            rgb = renderer.render()
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=88)
            rgb_bytes = buf.getvalue()

            depth_bytes: bytes | None = None
            if cinfo["depth"]:
                renderer.enable_depth_rendering()
                renderer.update_scene(self._data, camera=cam_id)
                depth = renderer.render().astype(np.float32)
                renderer.disable_depth_rendering()
                depth = np.where((depth >= 0.1) & (depth <= 10.0), depth, 0.0).astype(np.float32)
                depth_bytes = _npy_bytes(depth)

            fovy_rad = math.radians(float(self._model.cam_fovy[cam_id]))
            fy = (height / 2.0) / math.tan(fovy_rad / 2.0)
            cam_pos, cam_quat = self._camera_optical_pose(cam_id)
            sim_t = float(self._data.time)
            pose, _, _ = self._root_pose_height_tilt()
            self._telemetry.record_capture(sensor, sim_t, pose)

        image = CameraImage(
            kind="rgb",
            media_type="image/jpeg",
            width=width,
            height=height,
            clock_id="mujoco_sim",
            clock_epoch=self._world_id(),
            capture_time_ns=str(round(sim_t * 1e9)),
            calibration="sim_exact",
            focal_px=[fy, fy],
            principal_px=[width / 2.0, height / 2.0],
            camera_pose=Pose(frame_id="world", position_m=cam_pos, orientation_xyzw=cam_quat),
        )
        frames = [Frame(image=image, data=rgb_bytes)]
        if depth_bytes is not None:
            frames.append(
                Frame(
                    image=image.model_copy(update={"kind": "depth", "media_type": "application/x-npy"}),
                    data=depth_bytes,
                )
            )
        return frames

    def _base_command(self, time_s: float) -> np.ndarray:
        motion = self._base.motion
        if motion is None or not motion.active:
            return np.zeros(3, dtype=np.float64)
        judge = motion.judge
        if judge is not None and judge.duration_s is not None and time_s - judge.start >= judge.duration_s - 1e-9:
            return np.zeros(3, dtype=np.float64)
        cmd = motion.command
        return np.array([cmd.forward_m_s, cmd.left_m_s, cmd.yaw_rate_rad_s], dtype=np.float64)

    def _follow_group(self, group: _Group, time_s: float, dt: float) -> None:
        prev = group.reference_velocity
        rates = [0.0] * len(group.reference)
        motion = group.motion
        if motion is not None and motion.active:
            judge = motion.judge
            match judge:
                case JointPathJudge():
                    ref, wanted = judge.reference(time_s - motion.started)
                    for col, pos, rate in zip(motion.columns, ref, wanted, strict=True):
                        group.reference[col] = pos
                        rates[col] = rate
                case PostureJudge():
                    reach = judge.limits.max_speed_rad_s * dt
                    for col, name in enumerate(group.spec.joints):
                        gap = judge.limits.postures[judge.action.posture][name] - group.reference[col]
                        group.reference[col] += max(-reach, min(reach, gap))
                case _:
                    assert_never(judge)
        group.reference_velocity = rates
        group.reference_acceleration = [(r - p) / dt for r, p in zip(rates, prev, strict=True)]

    def _measure_step(self, dt: float) -> None:
        pose, height, tilt_rad = self._root_pose_height_tilt()
        sim_t = float(self._data.time)
        self._pose_hist.append((sim_t, pose[0], pose[1], pose[2]))
        while len(self._pose_hist) > 2 and sim_t - self._pose_hist[1][0] >= 0.80 - 1e-9:
            self._pose_hist.popleft()
        vel = self._base_velocity_heading(pose[2])
        limits = self._base.limits
        still = math.hypot(vel[0], vel[1]) <= limits.stop_speed_m_s and abs(vel[2]) <= limits.stop_yaw_rate_rad_s
        self._base.still_for = self._base.still_for + dt if still else 0.0
        bm = self._base.motion
        if bm is not None and bm.active and bm.judge is not None and sim_t > bm.judge.poses[-1][0]:
            bm.judge.update(sim_t, pose, self._base.still_for)

        for group in self._groups.values():
            positions = [float(v) for v in self._data.qpos[group.qpos_adr]]
            velocities = [float(v) for v in self._data.qvel[group.dof_adr]]
            motion = group.motion
            if motion is not None and motion.active:
                judge = motion.judge
                match judge:
                    case JointPathJudge():
                        judge.update(
                            sim_t - motion.started,
                            [positions[col] for col in motion.columns],
                            [velocities[col] for col in motion.columns],
                            dt,
                        )
                    case PostureJudge():
                        judge.update(dict(zip(group.spec.joints, positions, strict=True)), dt)
                    case _:
                        assert_never(judge)
            g_still = all(abs(v) <= group.still_speed for v in velocities)
            group.still_for = group.still_for + dt if g_still else 0.0

        fallen = height < 0.45 or tilt_rad > 1.0
        self._telemetry.record_step(
            self._model,
            self._data,
            pose=pose,
            height=height,
            tilt_deg=math.degrees(tilt_rad),
            fallen=fallen,
            robot_body_ids=self._robot_body_ids,
        )

    def _is_busy_or_settling(self) -> bool:
        if self._base.motion is not None or self._base.still_for < self._base.limits.settle_time_s:
            return True
        return any(g.motion is not None or g.still_for < g.settle_time_s for g in self._groups.values())

    def advance(self) -> Feedback:
        with self._lock:
            now = self._clock.now()
            dt = float(self._model.opt.timestep)
            if self._clock_mode == "stepped":
                # Deterministic stepped world: advance exactly one fixed 50 Hz control tick (PERIOD_S)
                # whenever an action is executing or settling (or when a test advances ManualClock),
                # and pause physics completely while idle so LLM thinking never drifts or burns CPU.
                if self._last is not None and now > self._last:
                    self._behind += now - self._last
                elif self._is_busy_or_settling():
                    self._behind += PERIOD_S
                self._last = now
                n_steps = int(self._behind / dt + 1e-9)
            else:
                if self._last is not None:
                    self._behind += max(0.0, now - self._last)
                self._last = now
                if self._behind > MAX_CATCH_UP_S:
                    self._lag += self._behind - MAX_CATCH_UP_S
                    self._behind = MAX_CATCH_UP_S
                n_steps = int(self._behind / dt)

            for _ in range(n_steps):
                t_now = float(self._data.time)
                for group in self._groups.values():
                    self._follow_group(group, t_now, dt)
                self._step_physics_once(self._base_command(t_now))
                self._measure_step(dt)
            self._behind = max(0.0, self._behind - n_steps * dt)

            sim_t = float(self._data.time)
            pose, height, tilt_rad = self._root_pose_height_tilt()
            vel = self._base_velocity_heading(pose[2])
            fallen = height < 0.45 or tilt_rad > 1.0
            feedback = Feedback(execution_time_s=sim_t, samples={}, lag_s=self._lag)

            # Live kinematic frame tree: world -> base_heading, world -> head
            transforms = [
                FrameTransform(
                    parent="world",
                    child="base_heading",
                    position_m=[pose[0], pose[1], 0.0],
                    orientation_xyzw=[0.0, 0.0, math.sin(pose[2] / 2.0), math.cos(pose[2] / 2.0)],
                    calibration="sim_exact",
                )
            ]
            for cname, cinfo in self._cameras.items():
                if cinfo["role"] == "robot":
                    cpos, cquat = self._camera_optical_pose(int(cinfo["id"]))
                    transforms.append(
                        FrameTransform(
                            parent="world",
                            child=cname,
                            position_m=cpos,
                            orientation_xyzw=cquat,
                            calibration="sim_exact",
                        )
                    )
            feedback.transforms = transforms

            feedback.samples["base"] = Sample(
                source="g1_mujoco:base",
                provenance="simulation_ground_truth",
                clock_id="mujoco_sim",
                clock_epoch=self._world_id(),
                capture_time_ns=str(round(sim_t * 1e9)),
                valid=True,
                values={
                    "positions": {"x_m": pose[0], "y_m": pose[1], "yaw_rad": pose[2]},
                    "velocities": {"forward_m_s": vel[0], "left_m_s": vel[1], "yaw_rate_rad_s": vel[2]},
                    "frame_id": "world",
                    "height_m": height,
                    "tilt_rad": tilt_rad,
                    "upright": not fallen,
                    "fallen": fallen,
                    "mode_ready": not fallen,
                    **({"ready_hint": "robot fell; run `homunculus manage world.reset`"} if fallen else {}),
                },
            )
            if self._base.motion is not None:
                status = (
                    (self._base.motion.judge.status or ActivityStatus("executing"))
                    if self._base.motion.judge is not None
                    else ActivityStatus("executing")
                )
                if status.phase == "failed" and fallen:
                    status = replace(status, detail="the robot fell over; reset the world to stand it up again")
                feedback.activities[self._base.motion.activity_id] = status
                if status.phase == "done":
                    self._base.motion = None
            feedback.stopped["base"] = (
                self._base.motion is None and self._base.still_for >= self._base.limits.settle_time_s
            )
            feedback.holding["base"] = dict(ZERO_VELOCITY)

            for gid, group in self._groups.items():
                names = group.spec.joints
                pos = [float(v) for v in self._data.qpos[group.qpos_adr]]
                vels = [float(v) for v in self._data.qvel[group.dof_adr]]
                feedback.samples[gid] = Sample(
                    source=f"g1_mujoco:{gid}",
                    provenance="simulation_ground_truth",
                    clock_id="mujoco_sim",
                    clock_epoch=self._world_id(),
                    capture_time_ns=str(round(sim_t * 1e9)),
                    valid=True,
                    values={
                        "positions": dict(zip(names, pos, strict=True)),
                        "velocities": dict(zip(names, vels, strict=True)),
                    },
                )
                if group.motion is not None:
                    status = group.motion.judge.status or ActivityStatus("executing")
                    feedback.activities[group.motion.activity_id] = status
                    if status.phase == "done":
                        group.motion = None
                        group.reference_velocity = [0.0] * len(names)
                        group.reference_acceleration = [0.0] * len(names)
                feedback.stopped[gid] = group.motion is None and group.still_for >= group.settle_time_s
                feedback.holding[gid] = dict(zip(names, group.reference, strict=True))
                feedback.references[gid] = JointReference(
                    positions=dict(zip(names, group.reference, strict=True)),
                    velocities=dict(zip(names, group.reference_velocity, strict=True)),
                    accelerations=dict(zip(names, group.reference_acceleration, strict=True)),
                )
            return feedback

    def close(self) -> None:
        with self._lock:
            self._telemetry.flush()
            for renderer in self._renderers.values():
                renderer.close()
            self._renderers.clear()
