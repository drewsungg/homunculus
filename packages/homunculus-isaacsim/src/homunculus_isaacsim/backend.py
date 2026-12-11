"""An Isaac Sim backend: arms, a parallel gripper and hands driven by joint position targets, an optional
planar base driven by velocity, and optional cameras, in an optional scene.

homunculus needs a newer Python than Isaac Sim brings, so the simulator runs in a worker process (worker.py)
under its own Python, and this backend talks to it over a local socket (protocol.py). The backend keeps what
belongs to homunculus: the clock, the references each controller follows, and the profile judges. The worker
only sets joint targets, steps physics, and reads joint state back.

Each advance() sends one batch: the reference of every joint for each physics step that is due. The worker
applies them step by step and returns the state after each, and the judges then see every step, as they do in
the MuJoCo backend. One difference follows from the batch: a judge's verdict reaches the controller at the end
of the batch, not on the step it was reached, so a failed motion's reference runs on for at most one batch.

It serves a robot config: a TOML file naming a USD asset, its articulation, and the joints to drive. `franka`,
bundled in robots/, is the Franka Emika Panda from Isaac Sim's asset library. A config may also name a `scene`
(a USD stage the robot is put in), a `[base]`, `[arms.<side>]`, `[hands.<side>]` and `[cameras.<name>]`; the
README lists the keys. Embodiment-specific configs and walking policies live outside this package (for example
in an absorbed body package or environment config).

`sim=stub` swaps Isaac Sim for a stand-in with no physics (stub.py), to run the whole path on a machine that
has no Isaac Sim. A result from it is evidence about this backend and the protocol only.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import json
import math
import os
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, assert_never

from pydantic import ValidationError

from homunculus import rigs
from homunculus.cameras import CameraRig, CameraSpec, ResolvedCamera, load_camera_rig, resolve_camera
from homunculus.kinematics import ModelKinematics
from homunculus.models import (
    BackendInfo,
    BaseVelocityLimits,
    BaseVelocityTarget,
    CameraImage,
    ClockInfo,
    GripperWidthLimits,
    HandPostureLimits,
    JointLimit,
    JointTrajectoryLimits,
    OperationSpec,
    Pose,
    ProfileBinding,
    RobotError,
    Sample,
    SensorInfo,
    ToolPoseLimits,
)
from homunculus.profiles import (
    ActivityStatus,
    JointPathJudge,
    JointReference,
    PoseJudge,
    PostureJudge,
    VelocityJudge,
    WidthJudge,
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
from homunculus.studio_host import STUDIO_CAMERA_SLOT_PREFIX, ManualClock

from . import protocol
from . import rig as rig_models

PERIOD_S = 0.01
# Physics never runs more than this far behind the host clock; beyond it, time is dropped and counted as lag.
MAX_CATCH_UP_S = 0.1
REQUEST_TIMEOUT_S = 30.0
# A picture's first request makes its renderer, and a reset reloads the scene's colliders.
SLOW_REQUEST_TIMEOUT_S = 300.0
# How long a stop may take to be measured, in wall time. A furnished scene simulates slower than real time, so
# the 0.2 s of simulated standstill that confirms a stop can take a few times that on the wall clock.
STOP_DEADLINE_WALL_S = 5.0
ZERO_VELOCITY = {"forward_m_s": 0.0, "left_m_s": 0.0, "yaw_rate_rad_s": 0.0}
# PhysX reports a held joint's velocity step by step, and it chatters (see _steady), so a rig's joint velocities
# are taken from each joint's travel over this long. A config .toml sets its own.
RIG_VELOCITY_WINDOW_S = 0.05
SNAPSHOT_MAGIC = b"HISS1\n"
PYTHON_ENV = "ISAACSIM_PYTHON"
ROBOTS = Path(__file__).parent / "robots"
WORKER = Path(__file__).parent / "worker.py"


def _parse_bool(name: str, value: bool | str) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in ("true", "1", "yes"):
        return True
    if lowered in ("false", "0", "no"):
        return False
    raise StartupError(f"backend option {name}={value!r} must be 'true' or 'false'")


def robots(
    robot: str = "franka",
    robot_id: str | None = None,
    sim: Literal["isaac", "stub"] = "isaac",
    python: str | None = None,
    gui: bool | str = False,
    smooth: bool | str | None = None,
    clock_mode: Literal["realtime", "stepped"] = "realtime",
    startup_timeout_s: float | str = 600.0,
    cameras: str | None = None,
    authoring: bool | str = False,
    scene: str | None = None,
    mount: str | None = None,
    mount_pos: str | None = None,
    mount_quat: str | None = None,
) -> dict[str, Backend]:
    """The robot `--backend isaacsim` serves.

    Options: `robot`, the name of a bundled config, the path of a config .toml, or a homunculus rig (its name
    or its folder: the rigs `--backend mujoco` serves) (default: franka); `robot_id`
    (default: the config's name); `cameras`, a portable cameras.toml or .json to add to the robot's cameras or
    replace them; `authoring` ('true' offers studio.snapshot, studio.restore, studio.set_camera,
    studio.remove_camera and studio.apply_perturbation); for a rig, as with `--backend mujoco`: `scene`, a task
    MJCF file to put around the robot, `mount`, the site in it where the robot stands (default `robot_mount`),
    and `mount_pos` / `mount_quat` to say where instead;
    `sim`, 'isaac' or 'stub'; `python`, Isaac Sim's Python, such as its python.sh
    (default: $ISAACSIM_PYTHON); `gui` ('true' opens Isaac Sim's window); `smooth` ('true' also offers
    joints.smooth/1; default: a rig's own `smooth`, else off); `clock_mode` ('realtime' or 'stepped');
    `startup_timeout_s`, how long Isaac Sim may take to start.
    """
    if clock_mode not in ("realtime", "stepped"):
        raise StartupError(f"backend option clock_mode={clock_mode!r} must be 'realtime' or 'stepped'")
    try:
        timeout = float(startup_timeout_s)
    except ValueError:
        raise StartupError(f"backend option startup_timeout_s={startup_timeout_s!r} must be a number") from None
    path = find(robot)
    clock: Clock = ManualClock() if clock_mode == "stepped" else SystemClock()
    return {
        robot_id or path.stem.lower(): IsaacSimBackend(
            clock,
            path,
            sim=sim,
            python=python,
            gui=_parse_bool("gui", gui),
            smooth=None if smooth is None else _parse_bool("smooth", smooth),
            clock_mode=clock_mode,
            startup_timeout_s=timeout,
            cameras=Path(cameras).expanduser().resolve() if cameras else None,
            authoring=_parse_bool("authoring", authoring),
            scene=Path(scene).expanduser().resolve() if scene else None,
            mount=mount,
            mount_pos=_parse_vector("mount_pos", mount_pos, 3),
            mount_quat=_parse_vector("mount_quat", mount_quat, 4),
        )
    }


def find(robot: str) -> Path:
    """What an option names: a config file (a path ending in .toml, or one bundled in robots/), or the folder
    of a homunculus rig (its name, or a path to it)."""
    if robot.endswith(".toml"):
        path = Path(robot).expanduser().resolve()
        if not path.is_file():
            raise StartupError(f"{path} is not a file")
        return path
    path = ROBOTS / f"{robot.lower()}.toml"
    if path.is_file():
        return path
    try:
        return rigs.find(robot)
    except StartupError as error:
        bundled = ", ".join(sorted(p.stem for p in ROBOTS.glob("*.toml")))
        raise StartupError(
            f"no Isaac Sim robot config named {robot!r} (bundled: {bundled}; or pass a path to a .toml), "
            f"and no rig either: {error}"
        ) from None


@dataclass(frozen=True)
class JointGroup:
    """One table of position-driven joints: an arm, a parallel gripper, or a hand."""

    id: str  # the resource and the target a goal names
    kind: Literal["arm", "gripper", "hand"]
    joints: list[str]
    home: list[float]
    max_velocity: float = 1.5
    max_acceleration: float = 6.0
    speed: float = 0.05  # a gripper's, in m/s; a hand's, in rad/s
    postures: dict[str, dict[str, float]] = field(default_factory=dict)  # a hand's, by name


@dataclass(frozen=True)
class Config:
    """A robot config file, checked. `wire` is what the worker is sent."""

    name: str
    sha256: str
    groups: list[JointGroup]
    base: dict[str, Any] | None
    cameras: dict[str, dict[str, Any]]
    # Joint velocities are taken from how far each joint moved over this long. 0: the simulator's own, per step.
    velocity_window_s: float
    wire: dict[str, Any]
    # A rig only. Its MuJoCo model's kinematics (tool pose, IK, the frames of its cameras), its tool site and the
    # joints IK moves; and the folder its model was exported to, removed when the backend closes.
    kinematics: ModelKinematics | None = None
    tool_site: str | None = None
    tool_joints: tuple[str, ...] = ()
    exported: Path | None = None
    model: Any = None
    smooth: bool = False
    slots: list[int] = field(default_factory=list)  # the model's spare cameras, for ones added while it runs


def _resolved_wire(camera: ResolvedCamera) -> dict[str, Any]:
    """A portable camera, as the worker is told it: its mount, its optical pose there, its pinhole lens."""
    lens = camera.intrinsics
    return {
        "parent": camera.parent_frame,
        "position": camera.position_m,
        "orientation_xyzw": camera.orientation_xyzw,
        "width": lens.width,
        "height": lens.height,
        "fx": lens.fx,
        "fy": lens.fy,
        "cx": lens.cx,
        "cy": lens.cy,
        "depth": camera.depth,
        "depth_range": list(camera.depth_range_m),
        "role": camera.role,
    }


def _camera_wire(path: Path, name: str, table: dict[str, Any]) -> dict[str, Any]:
    """One `[cameras.<name>]` table: a camera already in the scene (`prim`), or a portable camera spec
    (homunculus.cameras.CameraSpec: `parent_frame`, `pos_m`, an orientation, a lens)."""
    if "prim" in table:
        unknown = set(table) - {"prim", "width", "height", "role", "depth", "depth_range_m", "subframes"}
        if unknown:
            raise StartupError(f"{path}: [cameras.{name}] with `prim` does not take {sorted(unknown)}")
        return {
            "prim": str(table["prim"]),
            "width": int(table.get("width", 640)),
            "height": int(table.get("height", 480)),
            "depth": bool(table.get("depth", False)),
            "depth_range": [float(v) for v in table.get("depth_range_m", (0.1, 10.0))],
            "role": str(table.get("role", "robot")),
            **({"subframes": int(table["subframes"])} if "subframes" in table else {}),
        }
    try:
        return _resolved_wire(resolve_camera(name, CameraSpec.model_validate(table)))
    except (ValidationError, ValueError) as error:
        raise StartupError(f"{path}: [cameras.{name}] is not a camera spec: {error}") from None


def _overlay(cameras: dict[str, dict[str, Any]], overlay: CameraRig | None) -> dict[str, dict[str, Any]]:
    """The robot's cameras with a `cameras=` file laid over them: its cameras added or replaced, the ones it
    disables removed, and with `replace = true` the robot's own dropped."""
    if overlay is None:
        return cameras
    merged = {} if overlay.replace else dict(cameras)
    for name, spec in overlay.cameras.items():
        if not spec.enabled:
            merged.pop(name, None)
            continue
        try:
            merged[name] = _resolved_wire(resolve_camera(name, spec))
        except ValueError as error:
            raise StartupError(f"cameras override: {error}") from None
    return merged


def _parse_vector(name: str, value: str | None, length: int) -> list[float] | None:
    if value is None:
        return None
    try:
        parts = [float(part) for part in value.replace(",", " ").split()]
    except ValueError:
        parts = []
    if len(parts) != length:
        raise StartupError(f"backend option {name}={value!r} must be {length} numbers")
    return parts


def load_rig(
    folder: Path,
    overlay: CameraRig | None = None,
    authoring: bool = False,
    scene: Path | None = None,
    *,
    export_dir: Path | None = None,
    **mount: Any,
) -> Config:
    """A homunculus rig as a config: see rig.py. `scene` and `mount` are the MuJoCo backend's: a task MJCF
    put around the robot, and where in it the robot stands."""
    backend = rig_models.modules().backend
    rig = rigs.load(folder)
    if rig.model is None:
        raise StartupError(
            f"rig {folder} has no MuJoCo/URDF `model`; pass a USD config .toml directly for USD-only bodies"
        )
    # With authoring, the model is compiled with the spare cameras Studio's live cameras are put in.
    model, _, resolved, _ = backend.compile_rig(
        folder, rig, scene=scene, camera_overlay=overlay, authoring=authoring, **mount
    )
    created_dir = export_dir is None
    exported = Path(tempfile.mkdtemp(prefix="homunculus-isaacsim-rig-")) if created_dir else export_dir
    try:
        compiled = rig_models.export(folder, rig, exported, scene, **mount)
        groups: list[JointGroup] = []
        if rig.arm is not None:
            arm = list(rig.arm)
            groups.append(JointGroup(id="arm", kind="arm", joints=arm, home=rig_models.home(model, rig, arm)))
        for side, arm_group in rig.arms.items():
            arm_joints = list(arm_group.joints)
            groups.append(
                JointGroup(
                    id=f"{side}_arm",
                    kind="arm",
                    joints=arm_joints,
                    home=list(arm_group.home)
                    if arm_group.home is not None
                    else rig_models.home(model, rig, arm_joints),
                    max_velocity=arm_group.max_velocity,
                    max_acceleration=arm_group.max_acceleration,
                )
            )
        fingers = list(rig.gripper)
        if fingers:
            groups.append(
                JointGroup(id="gripper", kind="gripper", joints=fingers, home=rig_models.home(model, rig, fingers))
            )
        for side, hand_group in rig.hands.items():
            hand_joints = list(hand_group.joints)
            postures = {
                name: dict(zip(hand_joints, (float(a) for a in angles), strict=True))
                for name, angles in hand_group.postures.items()
            }
            groups.append(
                JointGroup(
                    id=f"{side}_hand",
                    kind="hand",
                    joints=hand_joints,
                    home=list(hand_group.home)
                    if hand_group.home is not None
                    else rig_models.home(model, rig, hand_joints),
                    speed=hand_group.max_speed_rad_s,
                    postures=postures,
                )
            )
        names = [joint for group in groups for joint in group.joints]
        stiffness, damping = rig_models.gains(model, names)
        ranges = [model.jnt_range[model.joint(name).id] for name in names]
        cameras = {name: _resolved_wire(camera) for name, camera in resolved.items()}
        robot_cameras = [name for name, camera in cameras.items() if camera["role"] == "robot"]
        kinematics = (
            ModelKinematics(
                model,
                joint_names=names,
                tool_frame=rig.tool_site,
                camera_ids={name: model.camera(name).id for name in robot_cameras},
                calibration="sim_exact",
            )
            if names
            else None
        )
        tool_joints: tuple[str, ...] = ()
        if rig.arm is not None:
            tool_joints = tuple(rig.tool_joints) if rig.tool_joints else tuple(rig.arm)
            unknown = [name for name in tool_joints if name not in rig.arm]
            if unknown:
                raise StartupError(f"rig.toml tool_joints names {unknown}, which are not in arm")
        base_cfg = rig.base.model_dump() if rig.base is not None else None
        wire: dict[str, Any] = {
            "mjcf": str(compiled),
            "prim_path": "/World/robot",
            **({"root_joint": names[0]} if names else {}),
            "physics_dt": 0.005,
            "ground": not rig_models.has_floor(model),
            "cameras": cameras,
            "wsl_distro": os.environ.get("WSL_DISTRO_NAME"),
            **({"base": base_cfg} if base_cfg is not None else {}),
            "drive": {
                "joints": names,
                "home": [value for g in groups for value in g.home],
                "max_velocity": [
                    {"arm": g.max_velocity, "hand": g.speed, "gripper": 1.0}[g.kind] for g in groups for _ in g.joints
                ],
                "lower": [float(low) for low, _ in ranges],
                "upper": [float(high) for _, high in ranges],
                "stiffness": stiffness,
                "damping": damping,
            },
        }
        return Config(
            name=folder.name,
            sha256=hashlib.sha256(compiled.read_bytes()).hexdigest(),
            groups=groups,
            base=base_cfg,
            cameras=cameras,
            velocity_window_s=RIG_VELOCITY_WINDOW_S,
            wire=wire,
            kinematics=kinematics,
            tool_site=rig.tool_site if rig.arm is not None else None,
            tool_joints=tool_joints,
            exported=exported,
            model=model,
            smooth=bool(rig.smooth),
            slots=[
                model.camera(index).id
                for index in range(model.ncam)
                if model.camera(index).name.startswith(STUDIO_CAMERA_SLOT_PREFIX)
            ],
        )
    except BaseException:
        if created_dir:
            shutil.rmtree(exported, ignore_errors=True)
        raise


def _read(path: Path, above: tuple[Path, ...]) -> tuple[bytes, dict[str, Any]]:
    """A config file's bytes and tables. A file that `extends` another (a bundled robot's name, or a .toml
    beside it) is that one with this one's keys laid over it, table by table; a key set to false takes a table
    of the other's away. So an environment's file says only what is the environment's."""
    raw = path.read_bytes()
    try:
        data = tomllib.loads(raw.decode("utf-8-sig"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise StartupError(f"{path} is not valid TOML: {error}") from None
    parent = data.pop("extends", None)
    if parent is None:
        return raw, data
    if not isinstance(parent, str) or not parent:
        raise StartupError(f"{path}: `extends` must name a bundled robot or a .toml file")
    other = (path.parent / parent).resolve() if parent.endswith(".toml") else ROBOTS / f"{parent.lower()}.toml"
    if not other.is_file():
        bundled = ", ".join(sorted(p.stem for p in ROBOTS.glob("*.toml")))
        raise StartupError(f"{path} extends {parent!r}, which is not a bundled robot ({bundled}) or a file")
    if other in (*above, path):
        raise StartupError(f"{path} extends {parent!r}, which extends it")
    under_raw, under = _read(other, (*above, path))

    def lay(under: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
        merged = dict(under)
        for key, value in over.items():
            if value is False and isinstance(under.get(key), dict):
                del merged[key]
            elif isinstance(value, dict) and isinstance(under.get(key), dict):
                merged[key] = lay(under[key], value)
            else:
                merged[key] = value
        return merged

    return under_raw + b"\n" + raw, lay(under, data)


def load_config(
    path: Path,
    overlay: CameraRig | None = None,
    authoring: bool = False,
    scene: Path | None = None,
    *,
    export_dir: Path | None = None,
    **mount: Any,
) -> Config:
    if path.is_dir():
        return load_rig(path, overlay, authoring, scene, export_dir=export_dir, **mount)
    if scene is not None or any(value is not None for value in mount.values()):
        raise StartupError(
            f"the options scene, mount, mount_pos and mount_quat are for a rig; {path.name} is a config file, "
            "which names its own `scene` and where the robot stands"
        )
    raw, data = _read(path, ())

    def group(part: str, table: dict[str, Any], rid: str, kind: Literal["arm", "gripper", "hand"]) -> JointGroup:
        joints, home = table.get("joints"), table.get("home")
        if not isinstance(joints, list) or not joints or not all(isinstance(name, str) for name in joints):
            raise StartupError(f"{path}: [{part}] needs `joints`, a list of joint names")
        if not isinstance(home, list) or len(home) != len(joints):
            raise StartupError(f"{path}: [{part}] needs `home`, one position per joint")
        for key in ("lower", "upper"):
            if key in table and len(table[key]) != len(joints):
                raise StartupError(f"{path}: [{part}] `{key}` needs one value per joint")
        postures: dict[str, dict[str, float]] = {}
        if kind == "hand":
            for name, angles in table.get("postures", {}).items():
                if not isinstance(angles, list) or len(angles) != len(joints):
                    raise StartupError(f"{path}: [{part}.postures] `{name}` needs one angle per joint")
                postures[name] = dict(zip(joints, (float(angle) for angle in angles), strict=True))
            if not postures:
                raise StartupError(f"{path}: [{part}] needs `postures`, a table of named joint angles")
        return JointGroup(
            id=rid,
            kind=kind,
            joints=list(joints),
            home=[float(value) for value in home],
            max_velocity=float(table.get("max_velocity", 1.5)),
            max_acceleration=float(table.get("max_acceleration", 6.0)),
            speed=float(table.get("speed_m_s", 0.05) if kind == "gripper" else table.get("max_speed_rad_s", 2.0)),
            postures=postures,
        )

    for key in ("usd", "prim_path"):
        if not isinstance(data.get(key), str):
            raise StartupError(f"{path} needs `{key}`")
    # Wire order: the arms, the gripper, the hands.
    tables: list[tuple[str, dict[str, Any], str, Literal["arm", "gripper", "hand"]]] = []
    if "arm" in data:
        tables.append(("arm", data["arm"], "arm", "arm"))
    tables += [(f"arms.{side}", table, f"{side}_arm", "arm") for side, table in data.get("arms", {}).items()]
    if "gripper" in data:
        tables.append(("gripper", data["gripper"], "gripper", "gripper"))
    tables += [(f"hands.{side}", table, f"{side}_hand", "hand") for side, table in data.get("hands", {}).items()]
    groups = [group(*table) for table in tables]
    base = data.get("base")
    if not groups and base is None:
        raise StartupError(f"{path} needs an [arm] table, or [arms.<side>], [hands.<side>] or [base]")
    if base is not None and not isinstance(base.get("link"), str):
        raise StartupError(f"{path}: [base] needs `link`, the robot's root link")
    pose = data.get("pose")
    if pose is not None and (not isinstance(pose, list) or len(pose) != 4):
        raise StartupError(f"{path}: `pose` is [x, y, z, yaw in degrees]")
    cameras = _overlay(
        {name: _camera_wire(path, name, table) for name, table in data.get("cameras", {}).items()}, overlay
    )

    wire = dict(data)
    wire.setdefault("physics_dt", 0.005)
    wire["cameras"] = cameras
    wire["wsl_distro"] = os.environ.get("WSL_DISTRO_NAME")
    walk = base.get("walk") if base is not None else None
    if walk is not None:
        for key in ("policy", "joints", "stance", "stiffness", "damping"):
            if key not in walk:
                raise StartupError(f"{path}: [base.walk] needs `{key}`")
        policy = str(walk["policy"])
        policy_file = (path.parent / Path(policy).expanduser()).resolve()
        if not policy_file.is_file():
            raise StartupError(f"{path}: [base.walk] policy {policy_file} is not a file")
        wire["base"] = {**base, "walk": {**walk, "policy": str(policy_file)}}
    for key in ("usd", "scene"):  # the worker's directory is not this one
        file = data.get(key)
        if isinstance(file, str) and not file.startswith("isaac:") and "://" not in file:
            wire[key] = str((path.parent / file).expanduser().resolve())
    drive: dict[str, Any] = {
        "joints": [name for g in groups for name in g.joints],
        "home": [value for g in groups for value in g.home],
        # What the stub simulator moves each joint at; Isaac Sim reads its own from the model.
        "max_velocity": [
            {"arm": g.max_velocity, "hand": g.speed, "gripper": 1.0}[g.kind] for g in groups for _ in g.joints
        ],
    }
    for key in ("lower", "upper"):
        if all(key in table for _, table, _, _ in tables):
            drive[key] = [float(value) for _, table, _, _ in tables for value in table[key]]
    wire["drive"] = drive
    return Config(
        name=path.stem,
        sha256=hashlib.sha256(raw).hexdigest(),
        groups=groups,
        base=base,
        cameras=cameras,
        velocity_window_s=float(data.get("velocity_window_s", 0.0)),
        wire=wire,
    )


def _npy(float32: bytes, height: int, width: int) -> bytes:
    """Little-endian float32 pixels, row by row, as a .npy file (format 1.0), without needing numpy here."""
    header = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({height}, {width}), }}"
    header += " " * (-(10 + len(header) + 1) % 64) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode("latin1") + float32


@dataclass
class _BaseState:
    pose: tuple[float, float, float]
    velocity: tuple[float, float, float]
    height_m: float | None = None
    tilt_rad: float | None = None
    fallen: bool | None = None


@dataclass
class _SimState:
    time_s: float
    positions: list[float]
    velocities: list[float]
    efforts: list[float]
    base: _BaseState | None = None


def _parse_state(raw: dict[str, Any]) -> _SimState:
    base_raw = raw.get("base")
    base = (
        _BaseState(
            pose=(float(base_raw["pose"][0]), float(base_raw["pose"][1]), float(base_raw["pose"][2])),
            velocity=(float(base_raw["velocity"][0]), float(base_raw["velocity"][1]), float(base_raw["velocity"][2])),
            height_m=float(base_raw["height_m"]) if "height_m" in base_raw else None,
            tilt_rad=float(base_raw["tilt_rad"]) if "tilt_rad" in base_raw else None,
            fallen=bool(base_raw["fallen"]) if "fallen" in base_raw else None,
        )
        if base_raw is not None
        else None
    )
    return _SimState(
        time_s=float(raw["time_s"]),
        positions=[float(v) for v in raw["positions"]],
        velocities=[float(v) for v in raw["velocities"]],
        efforts=[float(v) for v in raw["efforts"]],
        base=base,
    )


@dataclass
class _Motion:
    activity_id: str
    started: float
    columns: list[int]  # which of the group's joints the action commands
    judge: JointPathJudge | PoseJudge | WidthJudge | PostureJudge  # holds the goal's action and limits

    @property
    def active(self) -> bool:
        return self.judge.status is None or self.judge.status.phase in ("executing", "finishing")


@dataclass
class _Group:
    """One control group: where its joints are in the worker's joint order, and its controller's state."""

    spec: ResourceSpec
    limits: JointTrajectoryLimits | GripperWidthLimits | HandPostureLimits
    indices: list[int]
    low: list[float]
    still_speed: float
    settle_time_s: float
    reference: list[float] = field(default_factory=list)  # the position each joint is asked to hold or follow
    reference_velocity: list[float] = field(default_factory=list)
    reference_acceleration: list[float] = field(default_factory=list)
    motion: _Motion | None = None
    still_for: float = 0.0


@dataclass
class _BaseMotion:
    activity_id: str
    judge: VelocityJudge  # holds the command: a timed goal's, or a stream's newest target

    @property
    def active(self) -> bool:
        return self.judge.status is None or self.judge.status.phase in ("executing", "finishing")


@dataclass
class _Base:
    """The planar base: a resource with no joints, commanded by velocity in its own heading frame."""

    spec: ResourceSpec
    limits: BaseVelocityLimits
    motion: _BaseMotion | None = None
    still_for: float = 0.0


class IsaacSimBackend(Backend):
    reports_goal_samples = True

    def __init__(
        self,
        clock: Clock,
        config: Path,
        *,
        sim: Literal["isaac", "stub"] = "isaac",
        python: str | None = None,
        gui: bool = False,
        smooth: bool | None = None,
        clock_mode: Literal["realtime", "stepped"] = "realtime",
        startup_timeout_s: float = 600.0,
        cameras: Path | CameraRig | None = None,
        authoring: bool = False,
        scene: Path | None = None,
        mount: str | None = None,
        mount_pos: list[float] | None = None,
        mount_quat: list[float] | None = None,
    ):
        if sim not in ("isaac", "stub"):
            raise StartupError(f"backend option sim={sim!r} must be 'isaac' or 'stub'")
        self._stack = contextlib.ExitStack()
        self._clock = clock
        self._clock_mode = clock_mode
        self._sim = sim
        self._authoring = authoring
        self._process: subprocess.Popen[bytes] | None = None
        self._channel: protocol.Channel | None = None
        self._closing = False
        self._wire = threading.Lock()  # pictures are asked for from request threads, steps from the control thread
        self._base: _Base | None = None
        self._moved: deque[tuple[float, list[float]]] = deque()  # (time, joint positions) of recent states
        # A world reset under way in real time: the public Future, the worker thread's Future, and the thread itself.
        self._resetting: Future[dict[str, Any]] | None = None
        self._reset_worker: Future[dict[str, Any]] | None = None
        self._reset_thread: threading.Thread | None = None
        try:
            overlay = cameras if isinstance(cameras, CameraRig) or cameras is None else load_camera_rig(cameras)[0]
            export_dir = (
                Path(self._stack.enter_context(tempfile.TemporaryDirectory(prefix="homunculus-isaacsim-rig-")))
                if config.is_dir()
                else None
            )
            self._config = load_config(
                config,
                overlay,
                authoring,
                scene,
                export_dir=export_dir,
                mount=mount,
                mount_pos=mount_pos,
                mount_quat=mount_quat,
            )
            self._smooth = self._config.smooth if smooth is None else smooth
            self._slots: dict[str, int] = {}  # a rig's cameras added while it runs: which spare camera each has
            self._tool_limits: ToolPoseLimits | None = None
            # A world lives in the worker and names its clock's epoch, so the name must not repeat after a restart.
            self._instance = secrets.token_hex(4)
            self._world = 0
            self._last: float | None = None
            self._behind = 0.0
            self._lag = 0.0
            hello = self._start(python, gui, startup_timeout_s)
            try:
                loaded = self._request({"op": "load", "config": self._config.wire}, timeout_s=startup_timeout_s)
            except RuntimeError as error:
                raise StartupError(f"the simulator could not load {config}: {error}") from None
            self._versions = {str(key): str(value) for key, value in hello.get("versions", {}).items()}
            self._dt = float(loaded["physics_dt"])
            self._state: _SimState = self._steady(_parse_state(loaded["state"]), restart=True)
            if bool(loaded.get("base")) != (self._config.base is not None):
                raise StartupError(f"{config} has a [base], but this simulator did not make one")
            self._build(loaded["joints"])
        except BaseException:
            self.close()
            raise

    # ----------------------------------------------------------------------
    # The worker
    # ----------------------------------------------------------------------

    def _start(self, python: str | None, gui: bool, timeout_s: float) -> dict[str, Any]:
        """Start the worker, wait for it to connect, and check that it is the process this backend started."""
        if self._sim == "stub":
            executable = sys.executable
        else:
            executable = python or os.environ.get(PYTHON_ENV) or ""
            if not executable:
                raise StartupError(
                    "the isaacsim backend needs Isaac Sim's Python: pass --backend-arg python=/path/to/isaac-sim/"
                    f"python.sh, or set {PYTHON_ENV}. To try the backend with no simulator, pass sim=stub"
                )
        token = secrets.token_hex(16)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.settimeout(0.2)
            command = [
                executable,
                str(WORKER),
                "--sim",
                self._sim,
                "--connect",
                f"127.0.0.1:{listener.getsockname()[1]}",
            ]
            try:
                self._process = subprocess.Popen(
                    [*command, "--gui"] if gui else command,
                    env={**os.environ, protocol.TOKEN_ENV: token},
                    stdin=subprocess.DEVNULL,
                )
            except OSError as error:
                raise StartupError(f"cannot start {executable}: {error}") from None
            deadline = time.monotonic() + timeout_s
            while True:
                try:
                    connection, _ = listener.accept()
                    break
                except TimeoutError:
                    code = self._process.poll()
                    if code is not None:
                        raise StartupError(
                            f"the simulator worker exited with status {code} before connecting"
                        ) from None
                    if time.monotonic() > deadline:
                        raise StartupError(f"the simulator did not start within {timeout_s:g} s") from None
        connection.settimeout(REQUEST_TIMEOUT_S)
        self._channel = protocol.Channel(connection)
        try:
            hello = self._channel.receive()
        except (OSError, ValueError) as error:
            raise StartupError(f"the simulator worker said nothing usable after connecting: {error}") from None
        if not hmac.compare_digest(str(hello.get("token", "")), token):
            raise StartupError("a process other than the simulator worker connected to the backend's port")
        if hello.get("hello") != protocol.VERSION:
            raise StartupError(f"the worker speaks protocol {hello.get('hello')!r}; this backend, {protocol.VERSION}")
        return hello

    def _request(self, message: dict[str, Any], timeout_s: float = REQUEST_TIMEOUT_S) -> dict[str, Any]:
        """One request and its answer. RuntimeError: the worker refused it. ConnectionError: the worker is gone."""
        channel_used: protocol.Channel | None = None
        try:
            with self._wire:
                if self._closing or self._channel is None:
                    raise ConnectionError("the simulator worker is not running")
                channel_used = self._channel
                channel_used.settimeout(timeout_s)
                channel_used.send(message)
                answer = channel_used.receive()
        except (OSError, ValueError) as error:
            if channel_used is not None:
                # A timeout or broken read leaves the TCP stream desynchronized from the worker; drop the channel
                # so no later request can read a stale reply.
                if self._channel is channel_used:
                    self._channel = None
                channel_used.close()
            if isinstance(error, ConnectionError) and channel_used is None:
                raise
            code = self._process.poll() if self._process is not None else None
            ended = f"exited with status {code}" if code is not None else "stopped answering"
            raise ConnectionError(f"the simulator worker {ended}: {error}") from None
        if not answer.get("ok"):
            raise RuntimeError(str(answer.get("error", "the worker gave no reason")))
        return answer

    def close(self) -> None:
        self._closing = True
        reset_thread, self._reset_thread = self._reset_thread, None
        aborted = False
        if (reset_thread is None or not reset_thread.is_alive()) and self._wire.acquire(blocking=False):
            try:
                channel, self._channel = self._channel, None
                if channel is not None:
                    try:
                        channel.settimeout(2.0)
                        channel.send({"op": "close"})
                        channel.receive()
                    except OSError, ValueError:
                        pass  # already gone; the process is reaped below either way
                    channel.close()
            finally:
                self._wire.release()
        else:
            # Another thread (capture, snapshot, restore, or world.reset) currently holds self._wire.
            # Abort the socket immediately without contending on self._wire or BufferedReader so close()
            # never stalls behind a 300 s slow request.
            aborted = True
            channel, self._channel = self._channel, None
            if channel is not None:
                channel.abort()
            if reset_thread is not None and reset_thread.is_alive():
                reset_thread.join(timeout=5.0)
        process, self._process = self._process, None
        if process is not None:
            if aborted and process.poll() is None:
                with contextlib.suppress(OSError):
                    process.terminate()
            try:
                process.wait(timeout=5.0 if aborted else 20.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        self._stack.close()

    # ----------------------------------------------------------------------
    # What the robot is
    # ----------------------------------------------------------------------

    def _build(self, joints: list[dict[str, Any]]) -> None:
        config = self._config
        wanted = [name for group in config.groups for name in group.joints]
        names = [joint["name"] for joint in joints]
        if names != wanted:
            raise StartupError(f"the simulator reports joints {names}; the config asks for {wanted}")
        for joint in joints:
            if not joint["lower"] < joint["upper"]:
                raise StartupError(f"joint {joint['name']!r} has no limits; every driven joint must be limited")
        self._groups: dict[str, _Group] = {}
        first = 0
        for table in config.groups:
            indices = list(range(first, first + len(table.joints)))
            first += len(table.joints)
            mine = [joints[index] for index in indices]
            still_speed, settle_time_s = 0.05, 0.2
            limits: JointTrajectoryLimits | GripperWidthLimits | HandPostureLimits
            if table.kind == "arm":
                limits = JointTrajectoryLimits(
                    profile="joints.trajectory/1",
                    joints=[
                        JointLimit(
                            name=joint["name"],
                            unit="rad",
                            min_position=joint["lower"],
                            max_position=joint["upper"],
                            max_velocity=(
                                min(table.max_velocity, joint["max_velocity"])
                                if joint["max_velocity"] > 0
                                else table.max_velocity
                            ),
                            max_acceleration=table.max_acceleration,
                        )
                        for joint in mine
                    ],
                    max_points=64,
                    max_duration_s=30.0,
                    start_position_tolerance=0.05,
                    start_velocity_tolerance=0.1,
                    path_tolerance=0.1,
                    goal_tolerance=0.02,
                    settle_velocity=still_speed,
                    settle_time_s=settle_time_s,
                )
            elif table.kind == "gripper":
                still_speed = 0.005
                limits = GripperWidthLimits(
                    profile="gripper.width/1",
                    min_width_m=sum(joint["lower"] for joint in mine),
                    max_width_m=sum(joint["upper"] for joint in mine),
                    speed_m_s=table.speed,
                    goal_tolerance_m=0.003,
                    settle_time_s=settle_time_s,
                    # No contact or force sensing is read from the fingers, so only width completion is offered.
                    complete_on=["width_reached"],
                )
            else:
                for posture, angles in table.postures.items():
                    for joint in mine:
                        if not joint["lower"] - 1e-6 <= angles[joint["name"]] <= joint["upper"] + 1e-6:
                            raise StartupError(
                                f"posture {posture!r} of {table.id} puts {joint['name']} at {angles[joint['name']]}, "
                                f"outside its range {joint['lower']:.3f} to {joint['upper']:.3f}"
                            )
                limits = HandPostureLimits(
                    profile="hand.posture/1",
                    postures=table.postures,
                    max_speed_rad_s=table.speed,
                    goal_tolerance_rad=0.05,
                    settle_time_s=settle_time_s,
                )
            self._groups[table.id] = _Group(
                spec=ResourceSpec(
                    id=table.id,
                    role=table.id,
                    joints=list(table.joints),
                    controller=f"isaacsim_{table.kind}_position",
                ),
                limits=limits,
                indices=indices,
                low=[joint["lower"] for joint in mine],
                still_speed=still_speed,
                settle_time_s=settle_time_s,
            )
        if config.base is not None:
            base = config.base
            self._base = _Base(
                spec=ResourceSpec(id="base", role="mobile_base", joints=[], controller="isaacsim_base_velocity"),
                limits=BaseVelocityLimits(
                    profile="base.planar_velocity/1",
                    control_point=str(base["link"]),
                    frames=["base_heading"],
                    max_forward_m_s=float(base.get("max_forward_m_s", 0.5)),
                    max_left_m_s=float(base.get("max_left_m_s", 0.3)),
                    max_yaw_rate_rad_s=float(base.get("max_yaw_rate_rad_s", 0.8)),
                    max_goal_duration_s=float(base.get("max_goal_duration_s", 20.0)),
                    min_update_validity_wall_s=0.05,
                    max_update_validity_wall_s=1.0,
                    # A walking base is judged over a whole gait period and more loosely than a carriage:
                    # within a step it sways faster than it travels. A config sets these under [base].
                    transient_s=float(base.get("transient_s", 0.5)),
                    max_tracking_error_m_s=float(base.get("max_tracking_error_m_s", 0.05)),
                    max_tracking_error_rad_s=float(base.get("max_tracking_error_rad_s", 0.1)),
                    max_tracking_error_ratio=float(base.get("max_tracking_error_ratio", 0.0)),
                    max_tracking_error_duration_s=float(base.get("max_tracking_error_duration_s", 0.5)),
                    tracking_window_s=float(base.get("tracking_window_s", 0.1)),
                    stop_speed_m_s=float(base.get("stop_speed_m_s", 0.02)),
                    stop_yaw_rate_rad_s=float(base.get("stop_yaw_rate_rad_s", 0.05)),
                    settle_time_s=float(base.get("settle_time_s", 0.2)),
                    brake_lead_s=float(base.get("brake_lead_s", 0.0)),
                ),
            )
        if config.kinematics is not None and config.tool_site is not None:
            self._tool_limits = ToolPoseLimits(
                profile="tool.pose.linear/1",
                control_point=config.tool_site,
                frames=self._frames(),
                workspace_min_m=[-1.5, -1.5, -0.5],
                workspace_max_m=[1.5, 1.5, 2.0],
                min_speed_m_s=0.01,
                max_speed_m_s=0.5,
                default_speed_m_s=0.15,
                max_rotation_rate_rad_s=1.0,
                path_tolerance_m=0.08,
                position_tolerance_m=0.015,
                max_position_tolerance_m=0.05,
                orientation_tolerance_rad=0.12,
                max_orientation_tolerance_rad=0.5,
                settle_time_s=0.2,
                max_settle_wait_s=2.0,
            )
        self._hold_all()

    def _frames(self) -> list[str]:
        """The frames a pose may be given in: the world, a base's heading, and, where the robot's kinematics
        are known (a rig), each of the robot's own cameras."""
        frames = ["world", "base_heading"] if self._base is not None else ["world"]
        if self._config.kinematics is not None:
            frames += [name for name, camera in self._config.cameras.items() if camera["role"] == "robot"]
        return frames

    def _joint_positions(self, state: _SimState | None = None) -> dict[str, float]:
        """Every driven joint's position by name: as measured in `state`, or with none, each group's reference."""
        if state is None:
            return {n: q for g in self._groups.values() for n, q in zip(g.spec.joints, g.reference, strict=True)}
        return {
            name: state.positions[index]
            for group in self._groups.values()
            for name, index in zip(group.spec.joints, group.indices, strict=True)
        }

    def _hold_all(self) -> None:
        for group in self._groups.values():
            self._hold_measured(group)
        if self._base is not None:
            self._base.motion = None
            self._base.still_for = 0.0

    def _world_id(self) -> str:
        return f"isaacsim-{self._config.name}-world-{self._instance}-{self._world}"

    def describe(self) -> BackendFacts:
        stub = self._sim == "stub"
        engine = "the stub simulator, which has no physics" if stub else "Isaac Sim (PhysX)"
        drive = "joint position targets with velocity feedforward through the articulation's drives"
        bindings: list[ProfileBinding] = []
        if self._tool_limits is not None:
            bindings.append(
                ProfileBinding(
                    profile="tool.pose.linear/1",
                    target="arm",
                    role="arm",
                    resources=["arm"],
                    modes=["goal"],
                    controller="isaacsim_arm_ik",
                    assistance=(
                        "damped least-squares Jacobian IK along a straight tool segment, on the rig's MuJoCo "
                        "model, followed by PhysX position drives; no collision avoidance"
                    ),
                    stop_deadline_wall_s=STOP_DEADLINE_WALL_S,
                    limits=self._tool_limits,
                )
            )
        for table in self._config.groups:
            group = self._groups[table.id]
            limits = group.limits
            controller = group.spec.controller
            match limits:
                case JointTrajectoryLimits():
                    bindings.append(
                        ProfileBinding(
                            profile="joints.trajectory/1",
                            target=table.id,
                            role=table.id,
                            resources=[table.id],
                            modes=["goal"],
                            controller=controller,
                            assistance=f"{drive}; no collision avoidance",
                            stop_deadline_wall_s=STOP_DEADLINE_WALL_S,
                            limits=limits,
                            replaceable=True,
                        )
                    )
                    if self._smooth:
                        bindings.append(
                            ProfileBinding(
                                profile="joints.smooth/1",
                                target=table.id,
                                role=table.id,
                                resources=[table.id],
                                modes=["goal"],
                                controller=controller,
                                assistance=f"auto-timed C2 quintic path, as {drive}; no collision avoidance",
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
                case GripperWidthLimits():
                    bindings.append(
                        ProfileBinding(
                            profile="gripper.width/1",
                            target=table.id,
                            role=table.id,
                            resources=[table.id],
                            modes=["goal"],
                            controller=controller,
                            assistance="the fingers are driven together toward the requested gap at a fixed speed",
                            stop_deadline_wall_s=STOP_DEADLINE_WALL_S,
                            limits=limits,
                            replaceable=True,
                        )
                    )
                case HandPostureLimits():
                    bindings.append(
                        ProfileBinding(
                            profile="hand.posture/1",
                            target=table.id,
                            role=table.id,
                            resources=[table.id],
                            modes=["goal"],
                            controller=controller,
                            assistance=(
                                "none: each finger joint is driven to the named posture's angle at a fixed speed"
                            ),
                            stop_deadline_wall_s=STOP_DEADLINE_WALL_S,
                            limits=limits,
                            replaceable=True,
                        )
                    )
                case _:
                    assert_never(limits)
        if self._base is not None:
            bindings.append(
                ProfileBinding(
                    profile="base.planar_velocity/1",
                    target="base",
                    role="mobile_base",
                    resources=["base"],
                    modes=["goal", "stream"],
                    controller="isaacsim_base_velocity",
                    assistance=(
                        (
                            "the robot walks on its own legs under a trained policy and holds its place when "
                            "asked to stand, stepping on the spot; it sways, an obstacle stops it or trips it, and "
                            "it can fall (the base sample's `fallen`; world.reset stands it up); "
                        )
                        if self._config.base.get("walk") is not None
                        else (
                            "no gait and no balance: the root link rides a planar carriage whose velocity drives "
                            "have limited force, so the robot stays upright, its legs hang, and an obstacle stops "
                            "it; "
                        )
                    )
                    + "no collision avoidance",
                    stop_deadline_wall_s=STOP_DEADLINE_WALL_S,
                    limits=self._base.limits,
                )
            )
        provenance = "fake" if stub else "simulation_ground_truth"
        specs = [group.spec for group in self._groups.values()]
        if self._base is not None:
            specs.append(self._base.spec)
        return BackendFacts(
            info=BackendInfo(
                kind="isaacsim",
                physics="none" if stub else "simulated",
                notice=(
                    f"The robot config {self._config.name!r}, run by {engine}. "
                    + (
                        "Results are evidence about the backend and its protocol only."
                        if stub
                        else "Results are simulated physics, not a physical robot."
                    )
                ),
                versions=self._versions,
            ),
            world_id=self._world_id(),
            mode="position_control",
            clock_mode=self._clock_mode,
            clocks=[
                ClockInfo(
                    id="isaacsim_sim",
                    epoch=self._world_id(),
                    description=(
                        f"simulation time in {self._dt:g} s steps, "
                        f"advanced {'on demand' if self._clock_mode == 'stepped' else 'in real time'}; "
                        "zero at world reset"
                    ),
                )
            ],
            frames=self._frames(),
            sensors=[
                *(
                    SensorInfo(
                        id=rid,
                        kind="joint_state",
                        provenance=provenance,
                        description=(
                            f"joint positions, velocities, and measured efforts of {rid}, read from the simulator"
                        ),
                    )
                    for rid in self._groups
                ),
                *(
                    [
                        SensorInfo(
                            id="base",
                            kind="base_state",
                            provenance=provenance,
                            description="the base's pose in the world and its velocity, read from the simulator",
                        )
                    ]
                    if self._base is not None
                    else []
                ),
                *(
                    SensorInfo(
                        id=name,
                        kind="camera" if camera["role"] == "robot" else "spectator_camera",
                        provenance=provenance,
                        description=(
                            f"{camera['width']}x{camera['height']} "
                            f"{'RGB as JPEG and aligned metric depth' if camera['depth'] else 'RGB as JPEG'}, drawn by "
                            f"{'the stub: plain grey' if stub else 'the RTX renderer'}; "
                            + (
                                f"the scene's camera {camera['prim']}"
                                if "prim" in camera
                                else f"mounted on {camera['parent']}"
                            )
                        ),
                    )
                    for name, camera in self._config.cameras.items()
                ),
            ],
            revisions={
                "robot_description": self._config.name,
                "config_sha256": self._config.sha256,
                "calibration": "none",
            },
            resources=specs,
            bindings=bindings,
            concurrent=[[spec.id for spec in specs]] if len(specs) > 1 else [],
            management=[
                OperationSpec(name="recover", scope="live"),
                OperationSpec(name="world.reset", scope="context_reset"),
                *(
                    [
                        OperationSpec(name="studio.snapshot", scope="live"),
                        OperationSpec(name="studio.restore", scope="live"),
                        OperationSpec(name="studio.set_camera", scope="live"),
                        OperationSpec(name="studio.remove_camera", scope="live"),
                        OperationSpec(name="studio.apply_perturbation", scope="live"),
                    ]
                    if self._authoring
                    else []
                ),
            ],
            period_s=PERIOD_S,
        )

    # ----------------------------------------------------------------------
    # Commands
    # ----------------------------------------------------------------------

    def apply(self, activity_id: str, contract: GoalCommand) -> None:
        if isinstance(contract.judge, VelocityJudge):
            if self._base is None:
                raise RobotError("unsupported_operation", "backend has no base")
            self._base.motion = _BaseMotion(activity_id, contract.judge)
            return
        group = self._groups[contract.resources[0]]
        if isinstance(contract.judge, JointPathJudge):
            columns = [group.spec.joints.index(name) for name in contract.judge.joints]
        elif isinstance(contract.judge, PoseJudge):
            columns = [group.spec.joints.index(name) for name in self._config.tool_joints]
        else:
            columns = list(range(len(group.spec.joints)))
        group.motion = _Motion(activity_id, self._state.time_s, columns, contract.judge)

    def track(self, activity_id: str, target: str, setpoint: BaseVelocityTarget, limits: BaseVelocityLimits) -> None:
        base = self._base
        if base is None or self._state.base is None:
            raise RobotError("unsupported_operation", "backend has no base")
        if base.motion is not None and base.motion.activity_id == activity_id:
            base.motion.judge.command = setpoint  # replaced in place: no stop between updates
        else:
            judge = VelocityJudge(setpoint, limits, self._state.time_s, self._state.base.pose)
            base.motion = _BaseMotion(activity_id, judge)

    def stop(self, resources: Sequence[str]) -> None:
        for rid in resources:
            if rid == "base" and self._base is not None:
                self._base.motion = None  # with no motion the commanded velocity is zero
                self._base.still_for = 0.0
            else:
                self._hold_measured(self._groups[rid])

    def _hold_measured(self, group: _Group) -> None:
        """The fallback: drop the motion and hold where the joints are measured to be."""
        group.motion = None
        group.reference = [self._state.positions[index] for index in group.indices]
        group.reference_velocity = [0.0] * len(group.indices)
        group.reference_acceleration = [0.0] * len(group.indices)
        group.still_for = 0.0  # standstill has to be measured again after the command

    def manage(self, operation: str, parameters: dict[str, Any]) -> dict[str, Any] | Future[dict[str, Any]]:
        if operation == "recover":
            self.stop(parameters["resources"])
            return {}
        if operation == "world.reset":
            if self._resetting is not None:
                raise RobotError("resource_busy", "a world reset is already in progress")
            if self._clock_mode == "stepped":
                self._restart(self._request({"op": "reset"}, timeout_s=SLOW_REQUEST_TIMEOUT_S)["state"])
                return {"world_id": self._world_id()}
            # In real time the reset is left running: a furnished scene takes a minute or more to restart, and
            # the control thread must go on answering. advance() steps nothing until the answer is in.
            result: Future[dict[str, Any]] = Future()
            result.set_running_or_notify_cancel()  # under way, so the runtime waits for it and does not cancel it
            worker_future: Future[dict[str, Any]] = Future()
            self._resetting = result
            self._reset_worker = worker_future

            def reset() -> None:
                try:
                    worker_future.set_result(self._request({"op": "reset"}, timeout_s=SLOW_REQUEST_TIMEOUT_S))
                except Exception as error:
                    worker_future.set_exception(error)

            thread = threading.Thread(target=reset, name="isaacsim-world-reset")
            self._reset_thread = thread
            thread.start()
            return result
        if self._authoring and operation == "studio.snapshot":
            return self._snapshot_world()
        if self._authoring and operation == "studio.restore":
            raw = parameters.get("snapshot_b64")
            if not isinstance(raw, str) or not raw:
                raise RobotError("invalid_request", "studio.restore requires a non-empty snapshot_b64 string")
            return self._restore_world(raw)
        if self._authoring and operation == "studio.set_camera":
            return self._set_camera(parameters)
        if self._authoring and operation == "studio.remove_camera":
            return self._remove_camera(parameters)
        if self._authoring and operation == "studio.apply_perturbation":
            kind, params = parameters.get("kind"), parameters.get("params") or {}
            if not isinstance(kind, str) or not kind:
                raise RobotError("invalid_request", "studio.apply_perturbation requires a non-empty kind string")
            if not isinstance(params, dict):
                raise RobotError("invalid_request", "studio.apply_perturbation params must be an object")
            try:
                answer = self._request({"op": "perturb", "kind": kind, "params": params})
            except RuntimeError as error:
                raise RobotError("invalid_request", str(error)) from None
            self._state = self._steady(_parse_state(answer["state"]), restart=True)
            self._hold_all()
            return {"sim_time_s": self._state.time_s}
        raise RobotError("unsupported_operation", f"the Isaac Sim backend has no {operation}", operation=operation)

    def _set_camera(self, parameters: dict[str, Any]) -> dict[str, Any]:
        """Add a camera while the robot runs, or change one: the same spec a config or an overlay gives."""
        name, raw = parameters.get("name"), parameters.get("spec")
        if not isinstance(name, str) or not name or any(ch.isspace() for ch in name):
            raise RobotError("invalid_request", "studio.set_camera requires a valid camera name without whitespace")
        if name.startswith(STUDIO_CAMERA_SLOT_PREFIX):
            raise RobotError("invalid_request", f"camera name {name!r} uses a reserved prefix")
        if not isinstance(raw, dict):
            raise RobotError("invalid_request", "studio.set_camera requires a spec object")
        if "prim" in self._config.cameras.get(name, {}):
            raise RobotError("invalid_request", f"camera {name!r} is part of the scene and cannot be changed")
        try:
            resolved = resolve_camera(name, CameraSpec.model_validate(raw))
        except (ValidationError, ValueError) as error:
            raise RobotError("invalid_request", f"invalid camera spec for {name!r}: {error}") from None
        wire = _resolved_wire(resolved)
        config = self._config
        slot = None
        if config.model is not None:
            # A rig's camera is also put in its MuJoCo model, so its frame is in the transforms and a tool pose
            # can be given in it. The model has that many spare cameras and no more.
            import mujoco

            from homunculus.cameras import update_live_camera

            slot = self._slots.get(name)
            if slot is None and name in config.cameras:
                slot = config.model.camera(name).id
            if slot is None:
                used = set(self._slots.values())
                slot = next((candidate for candidate in config.slots if candidate not in used), None)
                if slot is None:
                    raise RobotError("limit_exceeded", "every spare camera is in use; remove one, or use cameras=")
            update_live_camera(config.model, mujoco.MjData(config.model), name, resolved, cam_id=slot)
        try:
            self._request({"op": "camera", "name": name, "camera": wire}, timeout_s=SLOW_REQUEST_TIMEOUT_S)
        except RuntimeError as error:
            raise RobotError("invalid_request", f"camera {name!r} could not be made: {error}") from None
        if slot is not None and name not in config.cameras:
            self._slots[name] = slot
        config.cameras[name] = wire
        self._sync_cameras()
        return {"name": name, **wire}

    def _remove_camera(self, parameters: dict[str, Any]) -> dict[str, Any]:
        name = parameters.get("name")
        if not isinstance(name, str) or name not in self._config.cameras:
            raise RobotError("unsupported_sensor", f"no camera named {name!r}")
        try:
            self._request({"op": "camera", "name": name, "camera": None}, timeout_s=SLOW_REQUEST_TIMEOUT_S)
        except RuntimeError as error:
            raise RobotError("backend_error", f"camera {name!r} could not be removed: {error}") from None
        del self._config.cameras[name]
        self._slots.pop(name, None)
        self._sync_cameras()
        return {"removed": name}

    def _sync_cameras(self) -> None:
        """After the cameras changed: the frames the kinematics give and a tool pose may be given in."""
        config = self._config
        if config.kinematics is None:
            return
        ids = {n: self._slots.get(n, -1) for n, camera in config.cameras.items() if camera["role"] == "robot"}
        config.kinematics.set_cameras({n: i if i >= 0 else config.model.camera(n).id for n, i in ids.items()})
        if self._tool_limits is not None:
            self._tool_limits = self._tool_limits.model_copy(update={"frames": self._frames()})

    def _snapshot_world(self) -> dict[str, Any]:
        """The world as it stands, in one string: the simulator's state and each controller's reference."""
        try:
            answer = self._request({"op": "snapshot"}, timeout_s=SLOW_REQUEST_TIMEOUT_S)
        except RuntimeError as error:
            raise RobotError("backend_error", f"the simulator could not take a snapshot: {error}") from None
        blob = {
            "config_sha256": self._config.sha256,
            "behind": self._behind,
            "lag": self._lag,
            "groups": {
                rid: {
                    "reference": list(group.reference),
                    "reference_velocity": list(group.reference_velocity),
                    "reference_acceleration": list(group.reference_acceleration),
                    "still_for": group.still_for,
                }
                for rid, group in self._groups.items()
            },
            "sim": answer["snapshot"],
        }
        return {
            "snapshot_b64": base64.b64encode(
                SNAPSHOT_MAGIC + json.dumps(blob, separators=(",", ":")).encode()
            ).decode(),
            "sim_time_s": answer["state"]["time_s"],
            "model_sha256": self._config.sha256,
        }

    def _restore_world(self, snapshot_b64: str) -> dict[str, Any]:
        try:
            raw = base64.b64decode(snapshot_b64, validate=True)
            if not raw.startswith(SNAPSHOT_MAGIC):
                raise ValueError("not an Isaac Sim snapshot")
            blob = json.loads(raw[len(SNAPSHOT_MAGIC) :])
        except ValueError as error:
            raise RobotError("invalid_request", f"studio.restore snapshot cannot be read: {error}") from None
        if blob.get("config_sha256") != self._config.sha256:
            raise RobotError("stale_context", "the snapshot was taken of another robot or scene than the one loaded")
        if set(blob.get("groups", {})) != set(self._groups):
            raise RobotError("invalid_request", "studio.restore snapshot control groups do not match backend")
        try:
            answer = self._request({"op": "restore", "snapshot": blob["sim"]}, timeout_s=SLOW_REQUEST_TIMEOUT_S)
        except RuntimeError as error:
            raise RobotError("invalid_request", f"the simulator could not restore the snapshot: {error}") from None
        self._state = self._steady(_parse_state(answer["state"]), restart=True)
        for rid, group in self._groups.items():
            kept = blob["groups"][rid]
            group.reference = list(kept["reference"])
            group.reference_velocity = list(kept["reference_velocity"])
            group.reference_acceleration = list(kept["reference_acceleration"])
            group.still_for = float(kept["still_for"])
            group.motion = None
        if self._base is not None:
            self._base.motion = None
            self._base.still_for = 0.0
        self._behind, self._lag, self._last = float(blob.get("behind", 0.0)), float(blob.get("lag", 0.0)), None
        return {"sim_time_s": self._state.time_s, "world_id": self._world_id()}

    def _restart(self, state: dict[str, Any]) -> None:
        """Take up the world the worker has just reset."""
        self._state = self._steady(_parse_state(state), restart=True)
        self._world += 1
        self._behind = 0.0
        self._lag = 0.0
        self._hold_all()

    def _resume(self) -> bool:
        """Whether a world reset is still under way. Once the worker has answered, the new world is taken up
        and the pending result is settled, here on the control thread."""
        result, worker = self._resetting, self._reset_worker
        if result is None or worker is None:
            return False
        if not worker.done():
            return True
        self._resetting = None
        self._reset_worker = None
        thread, self._reset_thread = self._reset_thread, None
        if thread is not None:
            thread.join(timeout=1.0)
        try:
            answer = worker.result()
        except Exception as error:
            result.set_exception(RobotError("backend_error", f"the simulator could not reset the world: {error}"))
        else:
            self._restart(answer["state"])
            result.set_result({"world_id": self._world_id()})
        return False

    def capture(self, sensor: str) -> list[Frame]:
        """One picture: colour, and for a camera with `depth` the metric depth that goes with it. The simulator
        draws it between physics steps, so the world stands still for it; in real time that wait is counted as
        lag."""
        if sensor not in self._config.cameras:
            raise RobotError("unsupported_sensor", f"no camera named {sensor!r}")
        try:
            shot = self._request({"op": "capture", "camera": sensor}, timeout_s=SLOW_REQUEST_TIMEOUT_S)
        except (RuntimeError, ConnectionError) as error:
            raise RobotError("backend_error", f"camera {sensor!r} could not be read: {error}") from None
        image = CameraImage(
            kind="rgb",
            media_type=shot["media_type"],
            width=shot["width"],
            height=shot["height"],
            clock_id="isaacsim_sim",
            clock_epoch=self._world_id(),
            capture_time_ns=str(round(shot["time_s"] * 1e9)),
            focal_px=shot["focal_px"],
            principal_px=shot["principal_px"],
            camera_pose=Pose(
                frame_id="world", position_m=shot["position_m"], orientation_xyzw=shot["orientation_xyzw"]
            ),
        )
        frames = [Frame(image=image, data=base64.b64decode(shot["image"]))]
        if shot.get("depth") is not None:
            frames.append(
                Frame(
                    image=image.model_copy(update={"kind": "depth", "media_type": "application/x-npy"}),
                    data=_npy(base64.b64decode(shot["depth"]), shot["height"], shot["width"]),
                )
            )
        return frames

    # ----------------------------------------------------------------------
    # Stepping
    # ----------------------------------------------------------------------

    def advance(self) -> Feedback:
        """Step physics up to the host clock: send every due step's references, then judge every step's state."""
        now = self._clock.now()
        resetting = self._resume()
        if resetting:
            self._last = now  # the old world stands as it was; time spent resetting is not owed to the new one
        if self._last is not None:
            self._behind += max(0.0, now - self._last)
        self._last = now
        if self._clock_mode == "realtime" and self._behind > MAX_CATCH_UP_S:
            self._lag += self._behind - MAX_CATCH_UP_S
            self._behind = MAX_CATCH_UP_S
        dt = self._dt
        n_steps = (
            0
            if resetting
            else (int(self._behind / dt + 1e-9) if self._clock_mode == "stepped" else int(self._behind / dt))
        )
        if n_steps:
            start = self._state.time_s
            steps = []
            for k in range(n_steps):
                positions: list[float] = []
                velocities: list[float] = []
                for group in self._groups.values():  # in the worker's joint order: the arm, then the gripper
                    self._follow(group, start + k * dt, dt)
                    positions += group.reference
                    velocities += group.reference_velocity
                step: dict[str, Any] = {"positions": positions, "velocities": velocities}
                if self._base is not None:
                    step["base"] = self._base_command(self._base, start + k * dt)
                steps.append(step)
            # Each step's judges see the state the step started from, at the time its reference was taken for.
            before = self._state
            for raw_after in self._request({"op": "step", "steps": steps})["states"]:
                after = self._steady(_parse_state(raw_after))
                for group in self._groups.values():
                    self._measure(group, before, dt)
                if self._base is not None:
                    self._measure_base(self._base, before, dt)
                before = after
            self._state = before
            self._behind = max(0.0, self._behind - n_steps * dt)

        state = self._state
        provenance = "fake" if self._sim == "stub" else "simulation_ground_truth"
        feedback = Feedback(execution_time_s=state.time_s, samples={}, lag_s=self._lag)
        tool = None
        if self._config.kinematics is not None:
            kin = self._config.kinematics.snapshot(self._joint_positions(state))
            feedback.transforms = kin.transforms
            tool = kin.tool_pose if self._tool_limits is not None else None
        for rid, group in self._groups.items():
            names = group.spec.joints
            positions = [state.positions[index] for index in group.indices]
            values: dict[str, Any] = {
                "positions": dict(zip(names, positions, strict=True)),
                "velocities": dict(zip(names, (state.velocities[i] for i in group.indices), strict=True)),
                "actuator_forces": dict(zip(names, (state.efforts[i] for i in group.indices), strict=True)),
            }
            if rid == "arm" and tool is not None:
                values["tool"] = {"frame_id": "world", "position_m": tool[0], "orientation_xyzw": tool[1]}
            if isinstance(group.limits, GripperWidthLimits):
                values["width_m"] = sum(positions)
            feedback.samples[rid] = Sample(
                source=f"isaacsim:{rid}",
                provenance=provenance,
                clock_id="isaacsim_sim",
                clock_epoch=self._world_id(),
                capture_time_ns=str(round(state.time_s * 1e9)),
                valid=True,
                values=values,
            )
            if group.motion is not None:
                status = group.motion.judge.status or ActivityStatus("executing")
                feedback.activities[group.motion.activity_id] = status
                if status.phase == "done":
                    group.motion = None  # the reference it reached stays in place as the hold
                    group.reference_velocity = [0.0] * len(names)
                    group.reference_acceleration = [0.0] * len(names)
            feedback.stopped[rid] = group.motion is None and group.still_for >= group.settle_time_s
            feedback.holding[rid] = dict(zip(names, group.reference, strict=True))
            feedback.references[rid] = JointReference(
                positions=dict(zip(names, group.reference, strict=True)),
                velocities=dict(zip(names, group.reference_velocity, strict=True)),
                accelerations=dict(zip(names, group.reference_acceleration, strict=True)),
            )
        base = self._base
        if base is not None and state.base is not None:
            base_state = state.base
            base_values: dict[str, Any] = {
                "positions": dict(zip(("x_m", "y_m", "yaw_rad"), base_state.pose, strict=True)),
                "velocities": dict(zip(ZERO_VELOCITY, base_state.velocity, strict=True)),
                "frame_id": "world",  # the frame of the base pose
            }
            # A walking base only: how high its root link is, how far from upright, and whether it is down.
            if base_state.height_m is not None:
                base_values["height_m"] = base_state.height_m
            if base_state.tilt_rad is not None:
                base_values["tilt_rad"] = base_state.tilt_rad
            if base_state.fallen is not None:
                base_values["fallen"] = base_state.fallen
            feedback.samples["base"] = Sample(
                source="isaacsim:base",
                provenance=provenance,
                clock_id="isaacsim_sim",
                clock_epoch=self._world_id(),
                capture_time_ns=str(round(state.time_s * 1e9)),
                valid=True,
                values=base_values,
            )
            if base.motion is not None:
                status = base.motion.judge.status or ActivityStatus("executing")
                if status.phase == "failed" and base_state.fallen:
                    status = replace(status, detail="the robot fell over; reset the world to stand it up again")
                feedback.activities[base.motion.activity_id] = status
                if status.phase == "done":
                    base.motion = None
            feedback.stopped["base"] = base.motion is None and base.still_for >= base.limits.settle_time_s
            feedback.holding["base"] = dict(ZERO_VELOCITY)
        if resetting:
            # No step is taken while the world resets, so nothing moves, and no standstill can be measured
            # either. Left unconfirmed, the stop that precedes a reset would time out and fault every resource.
            feedback.stopped = dict.fromkeys(feedback.stopped, True)
        return feedback

    def _base_command(self, base: _Base, time_s: float) -> list[float]:
        """The velocity the base is asked for at one physics step: its motion's command while that travels."""
        motion = base.motion
        if motion is None or not motion.active:
            return [0.0, 0.0, 0.0]
        judge = motion.judge
        if judge.duration_s is not None and time_s - judge.start >= judge.duration_s - 1e-9:
            return [0.0, 0.0, 0.0]  # a timed goal has travelled; what is left of it is stopping
        return [judge.command.forward_m_s, judge.command.left_m_s, judge.command.yaw_rate_rad_s]

    def _measure_base(self, base: _Base, state: _SimState, dt: float) -> None:
        if state.base is None:
            return
        forward, left, yaw_rate = state.base.velocity
        limits = base.limits
        still = math.hypot(forward, left) <= limits.stop_speed_m_s and abs(yaw_rate) <= limits.stop_yaw_rate_rad_s
        base.still_for = base.still_for + dt if still else 0.0
        motion = base.motion
        # The judge already holds the pose it was made with; it is given only what was measured after that.
        if motion is not None and motion.active and state.time_s > motion.judge.poses[-1][0]:
            motion.judge.update(state.time_s, state.base.pose, base.still_for)

    def _steady(self, state: _SimState, restart: bool = False) -> _SimState:
        """Replace a state's joint velocities with each joint's travel over the last velocity_window_s.

        PhysX reports a held joint's velocity step by step, and for a light, stiffly driven link (a G1's wrist
        or finger) that number chatters by 0.1 to 0.4 rad/s while the joint's position holds to a tenth of a
        milliradian. Standstill and settling are judged on velocity, so on the raw number such a joint never
        comes to rest: goals run to their deadline and stops go unconfirmed.
        """
        window = self._config.velocity_window_s
        if window <= 0:
            return state
        if restart:
            self._moved.clear()
        now = state.time_s
        self._moved.append((now, list(state.positions)))
        while len(self._moved) > 2 and now - self._moved[1][0] >= window - 1e-9:
            self._moved.popleft()
        then, positions = self._moved[0]
        if now > then:
            state.velocities = [(new - old) / (now - then) for new, old in zip(state.positions, positions, strict=True)]
        return state

    def _follow(self, group: _Group, time_s: float, dt: float) -> None:
        """One physics step of one group's controller: move its reference to where its motion wants it."""
        previous = group.reference_velocity
        rates = [0.0] * len(group.reference)
        motion = group.motion
        if motion is not None and motion.active:
            judge = motion.judge
            match judge:
                case JointPathJudge():
                    reference, wanted = judge.reference(time_s - motion.started)
                    for column, position, rate in zip(motion.columns, reference, wanted, strict=True):
                        group.reference[column] = position
                        rates[column] = rate
                case PoseJudge():
                    # tool.pose.linear/1: the joint angles that put the tool on the judge's straight segment, by a
                    # few IK iterations from the references as they stand.
                    kinematics = self._config.kinematics
                    if kinematics is None:
                        raise RuntimeError("tool pose requires rig kinematics")
                    where, facing = judge.reference(time_s - motion.started)
                    solved = kinematics.ik_step(
                        self._joint_positions(),
                        where,
                        facing,
                        joint_names=self._config.tool_joints,
                        damping=0.03,
                        max_iters=3,
                        rot_weight=0.35,
                        step_limit=0.04,
                    )
                    for column, name in zip(motion.columns, self._config.tool_joints, strict=True):
                        rates[column] = (solved[name] - group.reference[column]) / dt
                        group.reference[column] = solved[name]
                case PostureJudge():
                    # hand.posture/1: walk every joint's reference toward the posture's angle.
                    reach = judge.limits.max_speed_rad_s * dt
                    for column, name in enumerate(group.spec.joints):
                        gap = judge.limits.postures[judge.action.posture][name] - group.reference[column]
                        group.reference[column] += max(-reach, min(reach, gap))
                case WidthJudge():
                    # gripper.width/1: walk every finger's reference toward an equal share of the gap.
                    fingers = len(group.reference)
                    spare = (judge.action.width_m - sum(group.low)) / fingers
                    reach = judge.limits.speed_m_s / fingers * dt
                    for column, low in enumerate(group.low):
                        gap = low + spare - group.reference[column]
                        group.reference[column] += max(-reach, min(reach, gap))
                case _:
                    assert_never(judge)
        group.reference_velocity = rates
        group.reference_acceleration = [(rate - was) / dt for rate, was in zip(rates, previous, strict=True)]

    def _measure(self, group: _Group, state: _SimState, dt: float) -> None:
        """Hand a group's judge what one state measures, and count how long the group has been still."""
        positions = [state.positions[index] for index in group.indices]
        velocities = [state.velocities[index] for index in group.indices]
        motion = group.motion
        if motion is not None and motion.active:
            judge = motion.judge
            match judge:
                case JointPathJudge():
                    judge.update(
                        state.time_s - motion.started,
                        [positions[column] for column in motion.columns],
                        [velocities[column] for column in motion.columns],
                        dt,
                    )
                case PoseJudge():
                    kinematics = self._config.kinematics
                    if kinematics is None:
                        raise RuntimeError("tool pose requires rig kinematics")
                    where, facing = kinematics.tool_pose(self._joint_positions(state))
                    judge.update(state.time_s - motion.started, where, facing, dt)
                case PostureJudge():
                    judge.update(dict(zip(group.spec.joints, positions, strict=True)), dt)
                case WidthJudge():
                    judge.update(sum(positions), dt)
                case _:
                    assert_never(judge)
        still = all(abs(speed) <= group.still_speed for speed in velocities)
        group.still_for = group.still_for + dt if still else 0.0
