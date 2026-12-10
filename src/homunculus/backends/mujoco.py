"""A MuJoCo backend: an arm and an optional parallel gripper, driven through their actuators.

Physics runs in real time on the runtime's clock. On each physics step every
control group's controller writes position references to its actuators, and the
profile's judge (profiles.py) decides success from the measured joint state, so
a result here is evidence about simulated physics. It is not evidence about any
physical robot.

It serves a rig (rigs/__init__.py): a folder whose rig.toml names an MJCF model,
the joints to drive, and the robot's cameras. By default that is `panda`, the
Franka Emika Panda from MuJoCo Menagerie at a table with a scanned mug and bowl.
A rig's model works when:

- each arm joint is a limited hinge or slide joint, and each gripper joint a
  limited slide joint;
- each of those joints is moved by exactly one position actuator: fixed gain
  and affine bias, as `<position>` builds and Menagerie's `<general>` actuators
  are, acting on the joint or on a fixed tendon over the joints (the Panda's two
  fingers share one actuator on a tendon this way);
- the model has a keyframe named `home`, where the world starts and restarts.

The gripper's width is the sum of its finger joints' positions.

The robot's cameras are the model cameras that the rig's `cameras` names;
observations record them. Every other named camera is a spectator camera, for
people watching its live video. The Panda rig's own cameras are `wrist`, on the
hand, and `workspace`, across the table; its spectator camera is `overview`.
Cameras are set by their vertical field of view. Frames are rendered by MuJoCo's
OpenGL renderer and sent as JPEG, with the lens and the camera's pose at capture.

check() is how a rig is accepted: it drives one through the runtime, as a client
would, and reports what was measured.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import itertools
import json
import math
import secrets
import struct
import tempfile
import threading
import xml.etree.ElementTree as ET
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import mujoco
import mujoco_menagerie
import numpy as np
from PIL import Image

from .. import rigs
from ..cameras import (
    LENS_PRESETS,
    CameraRig,
    CameraSpec,
    ResolvedCamera,
    apply_cameras_to_spec,
    camera_resolution_for_model,
    check_point_visibility,
    extract_cameras_from_model,
    load_camera_rig,
    mujoco_camera_world_optical_pose,
    read_mujoco_intrinsics,
    resolve_camera,
    update_live_camera,
)
from ..journal import Journal
from ..kinematics import ModelKinematics, compose_tf, quat_inv, quat_mul
from ..models import (
    TERMINAL_GOAL_STATES,
    BackendInfo,
    CameraImage,
    ClockInfo,
    Goal,
    GoalSubmit,
    GripperWidthGoal,
    GripperWidthLimits,
    JointLimit,
    JointTrajectoryGoal,
    JointTrajectoryLimits,
    OperationSpec,
    Pose,
    ProfileBinding,
    RobotError,
    Sample,
    SensorInfo,
    SessionOpen,
    ToolPoseLimits,
    TrajectoryPoint,
)
from ..profiles import ActivityStatus, JointPathJudge, JointReference, PoseJudge, WidthJudge
from ..runtime import (
    Backend,
    BackendFacts,
    Clock,
    Feedback,
    Frame,
    GoalCommand,
    Principal,
    ResourceSpec,
    Runtime,
    StartupError,
    SystemClock,
)
from ..smooth import JointSmoothLimits
from ..studio_host import STUDIO_CAMERA_SLOT_PREFIX, ManualClock, PreviewResult, SceneBody, TaskHooks

PERIOD_S = 0.01
# Physics never runs more than this far behind the host clock; beyond it, time is dropped and counted as lag.
MAX_CATCH_UP_S = 0.1
VIDEO_FPS = 20.0
JPEG_QUALITY = 90
SNAPSHOT_MAGIC = b"HST1"
SNAPSHOT_STATE_SPEC = int(mujoco.mjtState.mjSTATE_INTEGRATION)
STUDIO_CAMERA_SLOTS = 8
# The files of a Menagerie robot that are about it, not part of its model. They stay out of the folder a rig is
# compiled in, so a rig may have a README and a LICENSE of its own.
MENAGERIE_DOCUMENTS = ("README.md", "LICENSE", "CHANGELOG.md")


def _parse_bool_option(name: str, value: bool | str | None) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    cleaned = value.strip().lower()
    if cleaned in ("true", "1", "yes"):
        return True
    if cleaned in ("false", "0", "no"):
        return False
    raise StartupError(f"backend option {name}={value!r} must be 'true' or 'false'")


def _parse_float_vector(name: str, value: Sequence[float] | str | None, length: int) -> list[float] | None:
    if value is None:
        return None
    if isinstance(value, str):
        parts = [p for p in value.replace(",", " ").split() if p]
        try:
            floats = [float(p) for p in parts]
        except ValueError:
            raise StartupError(f"backend option {name}={value!r} must contain {length} numbers") from None
    else:
        floats = [float(v) for v in value]
    if len(floats) != length or not all(math.isfinite(v) for v in floats):
        raise StartupError(f"backend option {name} requires exactly {length} finite numbers")
    return floats


def robots(
    rig: str = "panda",
    robot_id: str | None = None,
    smooth: bool | str | None = None,
    scene: str | None = None,
    mount: str | None = None,
    mount_pos: str | None = None,
    mount_quat: str | None = None,
    cameras: str | None = None,
    clock_mode: Literal["realtime", "stepped"] = "realtime",
    authoring: bool | str = False,
) -> dict[str, Backend]:
    """The robot `--backend mujoco` serves.

    Options: `rig`, the name of a demo or absorbed rig or the path of a rig folder (default: the Panda
    at a table); `robot_id` (default: the rig folder's name); `smooth` ('true'/'false' to override rig.toml);
    `scene`, an optional task MJCF file to compose around the embodiment rig; `mount`, optional site name in
    `scene` (default: `robot_mount` if present, else world origin); `mount_pos` / `mount_quat`, explicit base
    pose overrides; `cameras`, optional path to a portable `cameras.toml` / `.json` camera rig override;
    `clock_mode` ('realtime' or 'stepped'); `authoring` ('true'/'false' for Studio capabilities).
    """
    enable_smooth = _parse_bool_option("smooth", smooth)
    enable_authoring = bool(_parse_bool_option("authoring", authoring))
    if clock_mode not in ("realtime", "stepped"):
        raise StartupError(f"backend option clock_mode={clock_mode!r} must be 'realtime' or 'stepped'")
    scene_path = Path(scene).expanduser().resolve() if scene else None
    cameras_path = Path(cameras).expanduser().resolve() if cameras else None
    pos = _parse_float_vector("mount_pos", mount_pos, 3)
    quat = _parse_float_vector("mount_quat", mount_quat, 4)
    folder = rigs.find(rig)
    default_id = folder.name if ("/" in rig or rig.startswith(".")) else rig.lower()
    rid = robot_id or default_id
    clock: Clock = ManualClock() if clock_mode == "stepped" else SystemClock()
    return {
        rid: MujocoBackend(
            clock,
            folder,
            robot_id=rid,
            smooth=enable_smooth,
            scene=scene_path,
            mount=mount,
            mount_pos=pos,
            mount_quat=quat,
            cameras=cameras_path,
            clock_mode=clock_mode,
            authoring=enable_authoring,
        )
    }


def configure_rig(spec: mujoco.MjSpec, folder: Path, rig: rigs.Rig) -> dict[str, ResolvedCamera]:
    """Apply body calibration, URDF servo/home synthesis, contact hulls, and manifest `[cameras.*]` before compile."""
    if rig.model is None:
        raise StartupError(f"rig {folder} has no MuJoCo/URDF `model` to compile")
    arm_joints = list(rig.arm) if rig.arm is not None else [j for group in rig.arms.values() for j in group.joints]
    controlled_joints = [
        *arm_joints,
        *rig.gripper,
        *(j for group in rig.hands.values() for j in group.joints),
    ]
    is_urdf = rig.model.lower().endswith(".urdf")
    for transform in rig.body_transform:
        body = spec.body(transform.body)
        if body is None or body.name == "world":
            raise StartupError(f"no movable or mounted body named {transform.body!r} to calibrate in {rig.model}")
        body.pos = transform.pos
        body.quat = transform.quat

    if is_urdf:
        # Raw URDFs ship without MuJoCo actuators or lighting; synthesize position servos so they drive immediately.
        existing_targets = {act.target for act in spec.actuators}
        for jname in controlled_joints:
            jnt = spec.joint(jname)
            if jnt is None:
                raise StartupError(f"the MuJoCo model has no joint named {jname!r}")
            if jname not in existing_targets:
                act = spec.add_actuator(
                    name=f"act_{jname}",
                    target=jname,
                    trntype=mujoco.mjtTrn.mjTRN_JOINT,
                    gaintype=mujoco.mjtGain.mjGAIN_FIXED,
                    biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                    gainprm=[100.0, *([0.0] * 9)],
                    biasprm=[0.0, -100.0, -10.0, *([0.0] * 7)],
                )
                if jnt.limited:
                    act.ctrllimited = True
                    act.ctrlrange = list(jnt.range)
        if not list(spec.lights):
            spec.worldbody.add_light(pos=[0.0, 0.0, 2.5], dir=[0.0, 0.0, -1.0])

    if rig.arm_gravity_feedforward:
        arm_bodies = {spec.joint(name).parent.name for name in arm_joints}
        for body in spec.bodies:
            if body.name != "world" and (body.name in arm_bodies or body.parent.gravcomp):
                body.gravcomp = 1.0
        for actuator in spec.actuators:
            if actuator.target in arm_joints:
                joint = spec.joint(actuator.target)
                joint.actgravcomp = True
                joint.actfrcrange = actuator.forcerange
    for geom_name, filename in rig.collision_hulls.items():
        geom = spec.geom(geom_name)
        if geom is None or geom.type != mujoco.mjtGeom.mjGEOM_MESH or geom.group != 3 or geom.mass != 0:
            raise StartupError(f"collision_hulls requires an existing massless collision mesh geom: {geom_name!r}")
        path = folder / filename
        try:
            hulls = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(hulls, list) or not hulls:
                raise ValueError("expected a non-empty list of hulls")
            for i, points in enumerate(hulls):
                vertices = np.asarray(points, dtype=float)
                if vertices.ndim != 2 or vertices.shape[1] != 3 or not 4 <= len(vertices) <= 64:
                    raise ValueError(f"hull {i} needs 4 to 64 XYZ vertices")
                if not np.isfinite(vertices).all():
                    raise ValueError(f"hull {i} has non-finite coordinates")
                name = f"{geom_name}_{i}"
                spec.add_mesh(name=name, uservert=vertices.ravel())
                geom.parent.add_geom(
                    default=geom.classname, name=name, meshname=name, type=geom.type, pos=geom.pos, quat=geom.quat,
                )
        except (OSError, TypeError, ValueError) as error:
            raise StartupError(f"cannot read collision hulls in {path}: {error}") from error
        spec.delete(geom)

    home_positions: dict[str, float] = {}
    for group in (*rig.arms.values(), *rig.hands.values()):
        if group.home is not None:
            home_positions.update(zip(group.joints, group.home, strict=True))
    home_positions.update(rig.home)

    if spec.key("home") is None and (is_urdf or home_positions):
        tmp_model = spec.compile()
        qpos = np.zeros(tmp_model.nq, dtype=float)
        ctrl = np.zeros(tmp_model.nu, dtype=float)
        for jname in controlled_joints:
            jid = tmp_model.joint(jname).id
            qadr = int(tmp_model.jnt_qposadr[jid])
            lo, hi = float(tmp_model.jnt_range[jid, 0]), float(tmp_model.jnt_range[jid, 1])
            default_q = float(np.clip(0.0, lo, hi)) if tmp_model.jnt_limited[jid] else 0.0
            q_val = float(home_positions[jname]) if jname in home_positions else default_q
            qpos[qadr] = q_val
            for a in range(tmp_model.nu):
                is_joint_act = tmp_model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
                if is_joint_act and int(tmp_model.actuator_trnid[a, 0]) == jid:
                    ctrl[a] = q_val
        spec.add_key(name="home", qpos=qpos.tolist(), ctrl=ctrl.tolist())

    if rig.cameras:
        return apply_cameras_to_spec(spec, rig.camera_rig(), base_robot_cameras=rig.robot_camera_names())
    return {}


def _hash_directory(digest: Any, root: Path, prefix: str = "") -> None:
    for directory, subdirectories, names in root.walk(follow_symlinks=True):
        subdirectories[:] = sorted(name for name in subdirectories if not name.startswith("."))
        for name in sorted(name for name in names if not name.startswith(".")):
            content = (directory / name).read_bytes()
            beside = prefix + (directory / name).relative_to(root).as_posix()
            digest.update(f"{beside}\0{len(content)}\0".encode() + content)


def _robot_root_bodies(spec: mujoco.MjSpec, rig: rigs.Rig) -> set[str]:
    """Top-level worldbody children belonging to the embodiment (excluding demo props like tables or mugs)."""
    roots: set[str] = set()

    def add_root(body: Any) -> None:
        cur = body
        while cur is not None and cur.parent is not None and cur.parent.name != "world":
            cur = cur.parent
        if cur is not None and cur.name != "world":
            roots.add(cur.name)

    for jname in (
        *(rig.arm or ()),
        *(j for group in rig.arms.values() for j in group.joints),
        *rig.gripper,
        *(j for group in rig.hands.values() for j in group.joints),
    ):
        joint = spec.joint(jname)
        if joint is not None:
            add_root(joint.parent)
    for site_name in (
        *(s for s in (rig.tool_site,) if s is not None),
        *(g.tool_site for g in rig.arms.values() if g.tool_site is not None),
    ):
        site = spec.site(site_name)
        if site is not None:
            add_root(site.parent)
        else:
            add_root(spec.body(site_name))
    if rig.base is not None:
        add_root(spec.body(rig.base.link))
    for cname, cspec in rig.cameras.items():
        if cspec.parent_frame != "world":
            add_root(spec.body(cspec.parent_frame))
        cam = spec.camera(cname)
        if cam is not None and cam.parent is not None and cam.parent.name != "world":
            add_root(cam.parent)
    return roots


def _compose_scene(
    robot_spec: mujoco.MjSpec,
    rig: rigs.Rig,
    scene: Path,
    *,
    mount: str | None = None,
    mount_pos: Sequence[float] | None = None,
    mount_quat: Sequence[float] | None = None,
) -> None:
    """Strip demo props from `robot_spec`, position the embodiment, and attach `scene` into it."""
    if not scene.is_file():
        raise StartupError(f"scene file not found: {scene}")
    try:
        env_spec = mujoco.MjSpec.from_file(str(scene))
    except ValueError as error:
        raise StartupError(f"cannot load scene {scene}: {error}") from None

    roots = _robot_root_bodies(robot_spec, rig)
    for body in list(robot_spec.worldbody.bodies):
        if body.name not in roots:
            robot_spec.delete(body)
    for geom in list(robot_spec.worldbody.geoms):
        robot_spec.delete(geom)
    for light in list(robot_spec.worldbody.lights):
        robot_spec.delete(light)
    for cam in list(robot_spec.worldbody.cameras):
        robot_spec.delete(cam)

    base_pos: list[float] | None = None
    base_quat: list[float] | None = None
    site_name = mount or "robot_mount"
    site = env_spec.site(site_name)
    if site is None:
        if mount is not None:
            raise StartupError(f"scene {scene} has no mount site named {mount!r}")
    else:
        base_pos = [float(v) for v in site.pos]
        base_quat = [float(v) for v in site.quat]

    if mount_pos is not None:
        base_pos = [float(v) for v in mount_pos]
    if mount_quat is not None:
        base_quat = [float(v) for v in mount_quat]

    if base_pos is not None or base_quat is not None:
        m_pos = base_pos or [0.0, 0.0, 0.0]
        m_wxyz = base_quat or [1.0, 0.0, 0.0, 0.0]
        m_xyzw = [m_wxyz[1], m_wxyz[2], m_wxyz[3], m_wxyz[0]]
        for rname in roots:
            rb = robot_spec.body(rname)
            r_xyzw = [float(rb.quat[1]), float(rb.quat[2]), float(rb.quat[3]), float(rb.quat[0])]
            new_pos, new_xyzw = compose_tf(m_pos, m_xyzw, [float(v) for v in rb.pos], r_xyzw)
            rb.pos = new_pos
            rb.quat = [new_xyzw[3], new_xyzw[0], new_xyzw[1], new_xyzw[2]]

    robot_spec.attach(env_spec, prefix="env_", frame=robot_spec.worldbody.add_frame())


@dataclass(frozen=True)
class _Arrangeable:
    """An object Studio may move: its compiled body, the `<body>` tag that places it, and its pose as loaded."""

    bid: int
    file: Path
    xml_name: str
    free: bool
    geom_ids: list[int]
    loaded_pos: np.ndarray
    loaded_quat: np.ndarray


def _arrangeable_bodies(
    model: mujoco.MjModel, folder: Path, rig_model: str, scene: Path | None, robot_roots: set[int]
) -> dict[str, _Arrangeable]:
    """Find the top-level world bodies outside the robot, each with the MJCF file and `<body name>` placing it.

    Only bodies written directly under `<worldbody>` count, so their `pos`/`quat` attributes are world poses and
    Studio can write an arranged pose straight back.
    """
    main, prefix = (scene, "env_") if scene is not None else (folder / rig_model, "")
    files = [main]
    found: dict[str, _Arrangeable] = {}
    seen: set[Path] = set()
    while files:
        path = files.pop()
        if path in seen:
            continue
        seen.add(path)
        try:
            root = ET.parse(path).getroot()
        except FileNotFoundError:
            continue  # an include served from Menagerie's cache, which Studio never edits
        except ET.ParseError as error:
            raise StartupError(f"cannot read {path} to find the objects Studio can arrange: {error}") from None
        files.extend(main.parent / file for inc in root.iter("include") if (file := inc.get("file")))
        for worldbody in root.iter("worldbody"):
            for body in worldbody.findall("body"):
                xml_name = body.get("name")
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + xml_name) if xml_name else -1
                if bid <= 0 or int(model.body_parentid[bid]) != 0 or bid in robot_roots:
                    continue
                jnt = int(model.body_jntadr[bid])
                found[prefix + xml_name] = _Arrangeable(
                    bid=bid,
                    file=path,
                    xml_name=xml_name,
                    free=jnt >= 0 and int(model.jnt_type[jnt]) == mujoco.mjtJoint.mjJNT_FREE,
                    geom_ids=[g for g in range(model.ngeom) if int(model.body_rootid[model.geom_bodyid[g]]) == bid],
                    loaded_pos=model.body_pos[bid].copy(),
                    loaded_quat=model.body_quat[bid].copy(),
                )
    return found


@dataclass(frozen=True)
class RigSpec:
    """Staged MuJoCo `MjSpec` for a rig inside a context-managed staging directory."""

    spec: mujoco.MjSpec
    staging_dir: Path
    revisions: dict[str, str]
    resolved_cameras: dict[str, ResolvedCamera]
    replaced_cameras: bool


@contextlib.contextmanager
def build_rig_spec(
    folder: Path,
    rig: rigs.Rig,
    *,
    scene: Path | None = None,
    mount: str | None = None,
    mount_pos: Sequence[float] | None = None,
    mount_quat: Sequence[float] | None = None,
    camera_overlay: CameraRig | None = None,
    authoring: bool = False,
) -> Iterator[RigSpec]:
    """Stage a body folder (MJCF or URDF, Menagerie files, optional `scene` and `camera_overlay`) into `MjSpec`.

    `RigSpec.staging_dir` stays alive for the `with` block so callers can compile (`spec.compile()`) or export
    meshes and textures from one staged tree without duplicating Menagerie setup or calling private helpers.
    """
    if rig.model is None:
        raise StartupError(f"rig {folder} has no MuJoCo/URDF `model` to compile")
    with tempfile.TemporaryDirectory(prefix="homunculus-rig-") as temporary:
        side_by_side = Path(temporary)
        for entry in folder.iterdir():
            if not entry.name.startswith("."):
                (side_by_side / entry.name).symlink_to(entry)
        source = {}
        if rig.menagerie is not None:
            try:
                robot = mujoco_menagerie.get(rig.menagerie)
                files = robot.path()  # downloaded and checked on first use, then read from Menagerie's cache
            except mujoco_menagerie.MenagerieError as error:
                raise StartupError(
                    f"cannot get the robot {rig.menagerie!r} from MuJoCo Menagerie: {error}\n"
                    "`homunculus install` downloads a rig's robot while this machine is online"
                ) from None
            source = {"menagerie": f"{robot.name}@{robot.oid[:12]}"}
            for entry in files.iterdir():
                if entry.name in MENAGERIE_DOCUMENTS or entry.name.startswith("."):
                    continue
                if (side_by_side / entry.name).exists():
                    raise StartupError(
                        f"{entry.name} is in the rig folder {folder} and in Menagerie's {rig.menagerie}, "
                        "which load side by side; rename the rig's"
                    )
                (side_by_side / entry.name).symlink_to(entry)
        digest = hashlib.sha256()
        _hash_directory(digest, side_by_side)
        if scene is not None:
            if not scene.is_file():
                raise StartupError(f"scene file not found: {scene}")
            _hash_directory(digest, scene.parent, prefix="scene/")
            digest.update(
                json.dumps(
                    {
                        "scene": scene.name,
                        "mount": mount,
                        "mount_pos": list(mount_pos) if mount_pos else None,
                        "mount_quat": list(mount_quat) if mount_quat else None,
                    },
                    sort_keys=True,
                ).encode()
            )
            source["scene"] = scene.name
        if camera_overlay is not None:
            raw_layer = camera_overlay.model_dump_json().encode("utf-8")
            digest.update(raw_layer)
            source["cameras_sha256"] = hashlib.sha256(raw_layer).hexdigest()[:12]
        revisions = {"model_sha256": digest.hexdigest()[:12], **source}
        try:
            spec = mujoco.MjSpec.from_file(str(side_by_side / rig.model))
            resolved_cameras = configure_rig(spec, folder, rig)
            if scene is not None:
                _compose_scene(spec, rig, scene, mount=mount, mount_pos=mount_pos, mount_quat=mount_quat)
                # Drop demo world cameras that _compose_scene removed.
                resolved_cameras = {k: v for k, v in resolved_cameras.items() if spec.camera(k) is not None}
            replaced_any = False
            if camera_overlay is not None:
                if camera_overlay.replace:
                    resolved_cameras.clear()
                    replaced_any = True
                for cname, cspec in camera_overlay.cameras.items():
                    if not cspec.enabled:
                        resolved_cameras.pop(cname, None)
                resolved_cameras.update(
                    apply_cameras_to_spec(spec, camera_overlay, base_robot_cameras=rig.robot_camera_names())
                )
            if authoring:
                for slot_idx in range(STUDIO_CAMERA_SLOTS):
                    spec.worldbody.add_camera(
                        name=f"{STUDIO_CAMERA_SLOT_PREFIX}{slot_idx}",
                        pos=[0.8, -0.8, 0.8],
                        quat=[1.0, 0.0, 0.0, 0.0],
                        fovy=58.0,
                    )
        except ValueError as error:
            raise StartupError(f"cannot load the model {rig.model} of the rig {folder}: {error}") from None
        yield RigSpec(
            spec=spec,
            staging_dir=side_by_side,
            revisions=revisions,
            resolved_cameras=resolved_cameras,
            replaced_cameras=replaced_any,
        )


def compile_rig(
    folder: Path,
    rig: rigs.Rig,
    *,
    scene: Path | None = None,
    mount: str | None = None,
    mount_pos: Sequence[float] | None = None,
    mount_quat: Sequence[float] | None = None,
    camera_overlay: CameraRig | None = None,
    authoring: bool = False,
) -> tuple[mujoco.MjModel, dict[str, str], dict[str, ResolvedCamera], bool]:
    """Compile a body folder (MJCF or URDF, optional task `scene`, optional `camera_overlay`) into `MjModel`."""
    with build_rig_spec(
        folder,
        rig,
        scene=scene,
        mount=mount,
        mount_pos=mount_pos,
        mount_quat=mount_quat,
        camera_overlay=camera_overlay,
        authoring=authoring,
    ) as built:
        try:
            model = built.spec.compile()
        except ValueError as error:
            raise StartupError(f"cannot load the model {rig.model} of the rig {folder}: {error}") from None
        return model, built.revisions, built.resolved_cameras, built.replaced_cameras


@dataclass
class _SimCamera:
    """Single source of truth for one active camera in `MujocoBackend`."""

    cam_id: int
    kind: Literal["camera", "spectator_camera"]
    spec: ResolvedCamera


@dataclass
class _Motion:
    activity_id: str
    started: float
    columns: list[int]  # which of the group's joints the action commands
    judge: JointPathJudge | WidthJudge | PoseJudge  # holds the goal's action and limits


@dataclass
class _Group:
    """One control group: where its joints live in the model, and its controller's state."""

    spec: ResourceSpec
    qpos: np.ndarray  # indices into data.qpos
    dof: np.ndarray  # indices into data.qvel
    actuators: np.ndarray  # indices into data.ctrl
    moves: np.ndarray  # moves[a, j]: how far actuator a's length changes per unit of joint j
    gain: np.ndarray  # each actuator's gain on ctrl
    bias: np.ndarray  # each actuator's force at zero ctrl: bias0 + bias1*length + bias2*velocity
    low: np.ndarray  # lower joint limits
    still_speed: float
    settle_time_s: float
    reference: np.ndarray  # the position each joint is asked to hold or follow
    reference_velocity: np.ndarray  # velocity feedforward of the reference
    reference_acceleration: np.ndarray  # finite-difference acceleration of the reference
    motion: _Motion | None = None
    still_for: float = 0.0


class MujocoBackend(Backend):
    reports_goal_samples = True

    def __init__(
        self,
        clock: Clock,
        folder: Path,
        *,
        robot_id: str | None = None,
        smooth: bool | None = None,
        scene: Path | None = None,
        mount: str | None = None,
        mount_pos: Sequence[float] | None = None,
        mount_quat: Sequence[float] | None = None,
        cameras: str | Path | CameraRig | None = None,
        clock_mode: Literal["realtime", "stepped"] = "realtime",
        authoring: bool = False,
        hooks: TaskHooks | None = None,
    ):
        """`folder` is a body/rig folder (`body.toml` or `rig.toml` + MJCF/URDF)."""
        rig = rigs.load(folder)
        self._smooth = rig.smooth if smooth is None else smooth
        self._clock_mode: Literal["realtime", "stepped"] = clock_mode
        self._authoring = authoring
        self._hooks = hooks
        if rig.model is None or not rig.arm:
            raise StartupError(f"rig {folder} requires `model` and `arm` for the MuJoCo backend")
        arm, gripper = rig.arm, rig.gripper
        rig_robot_cameras = rig.robot_camera_names()

        camera_overlay: CameraRig | None = None
        if isinstance(cameras, CameraRig):
            camera_overlay = cameras
        elif cameras is not None:
            camera_overlay, _ = load_camera_rig(Path(cameras))

        self._model, revisions, resolved_cameras, replaced_any = compile_rig(
            folder,
            rig,
            scene=scene,
            mount=mount,
            mount_pos=mount_pos,
            mount_quat=mount_quat,
            camera_overlay=camera_overlay,
            authoring=authoring,
        )
        name = self._model.names.split(b"\0", 1)[0].decode()  # <mujoco model="...">
        self._revisions = {"robot_description": name, **revisions}
        self._scene_sha256 = revisions["model_sha256"]
        self._notice = (
            f"MuJoCo simulation of the model {name!r}, from the rig {folder.name!r}. "
            "Results are simulated physics, not a physical robot."
        )
        self._data = mujoco.MjData(self._model)
        self._clock = clock
        self._last: float | None = None  # host time of the previous advance; the world starts at the first
        self._behind = 0.0  # host time not yet simulated
        self._lag = 0.0  # host time this world never simulated, in total
        # A world lives in this process and names its clock's epoch, so the name must not repeat after a restart.
        self._instance = secrets.token_hex(4)
        self._world = 0
        try:
            self._home = self._model.key("home").id
        except KeyError:
            raise StartupError("the MuJoCo model needs a keyframe named 'home' to start and reset from") from None

        model = self._model
        all_named = [model.camera(i).name for i in range(model.ncam) if model.camera(i).name]
        self._free_studio_slots: list[int] = [
            model.camera(cname).id for cname in all_named if cname.startswith(STUDIO_CAMERA_SLOT_PREFIX)
        ]
        self._slot_cids: set[int] = set(self._free_studio_slots)
        named = [cname for cname in all_named if not cname.startswith(STUDIO_CAMERA_SLOT_PREFIX)]

        robot_set = set(rig_robot_cameras)
        overlay_items = camera_overlay.cameras.items() if camera_overlay else ()
        overlay_roles = {cname: cspec.role for cname, cspec in overlay_items if cspec.enabled}
        kinds: dict[str, Literal["camera", "spectator_camera"]] = {}
        for cname in named:
            if cname in overlay_roles:
                kinds[cname] = "camera" if overlay_roles[cname] == "robot" else "spectator_camera"
            elif cname in resolved_cameras:
                kinds[cname] = "camera" if resolved_cameras[cname].role == "robot" else "spectator_camera"
            elif replaced_any:
                kinds[cname] = "spectator_camera"
            elif scene is None:
                kinds[cname] = "camera" if cname in robot_set else "spectator_camera"
            elif cname in robot_set or (
                cname.startswith("env_") and "overview" not in cname.lower() and "spectator" not in cname.lower()
            ):
                kinds[cname] = "camera"
            else:
                kinds[cname] = "spectator_camera"

        extracted_rig = extract_cameras_from_model(
            model,
            robot_cameras=[cname for cname, kind in kinds.items() if kind == "camera"],
            resolved_meta=resolved_cameras,
        )
        self._cameras: dict[str, _SimCamera] = {}
        for cname in named:
            spec = resolved_cameras.get(cname) or resolve_camera(cname, extracted_rig.cameras[cname])
            self._cameras[cname] = _SimCamera(cam_id=model.camera(cname).id, kind=kinds[cname], spec=spec)

        # Captures render on one thread of their own. The renderer's OpenGL context stays locked to the thread
        # that first used it: used, or even freed, from another thread, it waits for that one forever.
        self._render_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mujoco-camera")
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}  # keyed by (height, width), on render thread
        self._shown = mujoco.MjData(model)  # the copy of the world a capture renders (owned by render thread)
        self._vis_data = mujoco.MjData(model)  # scratch copy for visibility raycasts (owned under self._stepping)
        # Held by the control thread while it changes the world, and by a capture while it copies the world.
        self._stepping = threading.Lock()

        hinge, slide = mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE
        arm_joints = [self._joint(name, (hinge, slide)) for name in arm]
        self._arm_limits = JointTrajectoryLimits(
            profile="joints.trajectory/1",
            joints=[
                JointLimit(
                    name=name,
                    unit="rad" if model.jnt_type[jid] == hinge else "m",
                    min_position=float(model.jnt_range[jid, 0]),
                    max_position=float(model.jnt_range[jid, 1]),
                    max_velocity=1.5,
                    max_acceleration=6.0,
                )
                for name, jid in zip(arm, arm_joints, strict=True)
            ],
            max_points=64,
            max_duration_s=30.0,
            start_position_tolerance=0.05,
            start_velocity_tolerance=0.1,
            path_tolerance=0.1,
            goal_tolerance=0.02,
            settle_velocity=0.05,
            settle_time_s=0.2,
        )
        self._groups = {
            "arm": self._group("arm", arm_joints, self._arm_limits.settle_velocity, self._arm_limits.settle_time_s)
        }
        self._gripper_limits: GripperWidthLimits | None = None
        if gripper:
            fingers = [self._joint(name, (slide,)) for name in gripper]
            ranges = model.jnt_range[fingers]
            self._gripper_limits = GripperWidthLimits(
                profile="gripper.width/1",
                min_width_m=float(ranges[:, 0].sum()),
                max_width_m=float(ranges[:, 1].sum()),
                speed_m_s=0.05,
                goal_tolerance_m=0.003,
                settle_time_s=0.2,
                # No contact or force sensing is read from the fingers, so only width completion is offered.
                complete_on=["width_reached"],
            )
            self._groups["gripper"] = self._group("gripper", fingers, 0.005, self._gripper_limits.settle_time_s)
        self._tool_joints = list(rig.tool_joints) if rig.tool_joints else list(arm)
        unknown_tool = [name for name in self._tool_joints if name not in arm]
        if unknown_tool:
            raise StartupError(f"rig.toml tool_joints names {unknown_tool}, which are not in arm")
        all_joints = [*arm, *gripper]
        self._kinematics = ModelKinematics(
            self._model,
            joint_names=all_joints,
            tool_frame=rig.tool_site,
            camera_ids={name: cam.cam_id for name, cam in self._cameras.items() if cam.kind == "camera"},
            calibration="sim_exact",
        )
        self._tool_limits: ToolPoseLimits | None = None
        if rig.tool_site is not None:
            self._tool_limits = ToolPoseLimits(
                profile="tool.pose.linear/1",
                control_point=rig.tool_site,
                frames=self._active_frames(),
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
        robot_roots = {int(model.body_rootid[model.jnt_bodyid[model.joint(name).id]]) for name in all_joints}
        self._arrangeable = _arrangeable_bodies(model, folder, rig.model, scene, robot_roots) if authoring else {}
        self._arranged: set[str] = set()
        self._reset()

    def _active_frames(self) -> list[str]:
        return ["world", *(name for name, cam in self._cameras.items() if cam.kind == "camera")]

    def _sync_camera_kinematics(self) -> None:
        self._kinematics.set_cameras(
            {name: cam.cam_id for name, cam in self._cameras.items() if cam.kind == "camera"}
        )
        if self._tool_limits is not None:
            self._tool_limits = self._tool_limits.model_copy(update={"frames": self._active_frames()})

    def _joint(self, name: str, kinds: Sequence[mujoco.mjtJoint]) -> int:
        """A joint this backend may drive: of an allowed kind, and limited."""
        model = self._model
        try:
            jid = model.joint(name).id
        except KeyError:
            raise StartupError(f"the MuJoCo model has no joint named {name!r}") from None
        if mujoco.mjtJoint(int(model.jnt_type[jid])) not in kinds or not model.jnt_limited[jid]:
            allowed = " or ".join(kind.name.removeprefix("mjJNT_").lower() for kind in kinds)
            raise StartupError(f"joint {name!r} must be a {allowed} joint with a range")
        return jid

    def _group(self, rid: str, joints: list[int], still_speed: float, settle_time_s: float) -> _Group:
        """A control group of joints, and the position actuators that move them."""
        model = self._model
        moves = np.zeros((model.nu, len(joints)))
        for a in range(model.nu):
            kind, target, gear = model.actuator_trntype[a], model.actuator_trnid[a, 0], model.actuator_gear[a, 0]
            if kind == mujoco.mjtTrn.mjTRN_JOINT:
                wraps = [(target, 1.0)]
            elif kind == mujoco.mjtTrn.mjTRN_TENDON:  # a fixed tendon's length is a weighted sum of its joints
                first = model.tendon_adr[target]
                wraps = [
                    (model.wrap_objid[w], model.wrap_prm[w])
                    for w in range(first, first + model.tendon_num[target])
                    if model.wrap_type[w] == mujoco.mjtWrap.mjWRAP_JOINT
                ]
            else:
                continue
            for jid, coefficient in wraps:
                if jid in joints:
                    moves[a, joints.index(jid)] = gear * coefficient
        for column, jid in enumerate(joints):
            movers = np.flatnonzero(moves[:, column])
            if len(movers) != 1 or not _is_position_servo(model, movers[0]):
                raise StartupError(
                    f"joint {model.joint(jid).name!r} must be moved by exactly one position actuator, "
                    "on the joint or on a fixed tendon"
                )
        actuators = np.flatnonzero(moves.any(axis=1))
        return _Group(
            spec=ResourceSpec(
                id=rid, role=rid, joints=[model.joint(j).name for j in joints], controller=f"mujoco_{rid}_position"
            ),
            qpos=model.jnt_qposadr[joints].copy(),
            dof=model.jnt_dofadr[joints].copy(),
            actuators=actuators,
            moves=moves[actuators],
            gain=model.actuator_gainprm[actuators, 0].copy(),
            bias=model.actuator_biasprm[actuators, :3].copy(),
            low=model.jnt_range[joints, 0].copy(),
            still_speed=still_speed,
            settle_time_s=settle_time_s,
            reference=np.zeros(len(joints)),
            reference_velocity=np.zeros(len(joints)),
            reference_acceleration=np.zeros(len(joints)),
        )

    def _reset(self) -> None:
        for item in self._arrangeable.values():  # fixed objects move in the model, which the keyframe leaves alone
            self._model.body_pos[item.bid] = item.loaded_pos
            self._model.body_quat[item.bid] = item.loaded_quat
        self._arranged.clear()
        mujoco.mj_resetDataKeyframe(self._model, self._data, self._home)
        mujoco.mj_forward(self._model, self._data)
        for group in self._groups.values():
            group.reference = self._data.qpos[group.qpos].copy()
            group.reference_velocity.fill(0.0)
            group.reference_acceleration.fill(0.0)
            group.motion, group.still_for = None, 0.0
        self._behind = self._lag = 0.0

    def _world_id(self) -> str:
        return f"mujoco-world-{self._instance}-{self._world}"

    def describe(self) -> BackendFacts:
        bindings = [
            ProfileBinding(
                profile="joints.trajectory/1",
                target="arm",
                role="arm",
                resources=["arm"],
                modes=["goal"],
                controller="mujoco_arm_position",
                assistance=(
                    "joint position control with velocity feedforward through force-limited actuators; "
                    "no gravity compensation, no collision avoidance"
                ),
                stop_deadline_wall_s=1.0,
                limits=self._arm_limits,
                replaceable=True,
            )
        ]
        if self._smooth:
            bindings.append(
                ProfileBinding(
                    profile="joints.smooth/1",
                    target="arm",
                    role="arm",
                    resources=["arm"],
                    modes=["goal"],
                    controller="mujoco_arm_position",
                    assistance=(
                        "auto-timed C2 quintic joint position control with velocity feedforward through force-limited "
                        "actuators; no gravity compensation, no collision avoidance"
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
                    ),
                    replaceable=True,
                )
            )
        if self._tool_limits is not None:
            bindings.append(
                ProfileBinding(
                    profile="tool.pose.linear/1",
                    target="arm",
                    role="arm",
                    resources=["arm"],
                    modes=["goal"],
                    controller="mujoco_arm_ik",
                    assistance=(
                        "damped least-squares Jacobian IK along a straight tool segment through force-limited "
                        "actuators; no collision avoidance"
                    ),
                    stop_deadline_wall_s=1.0,
                    limits=self._tool_limits,
                )
            )
        if self._gripper_limits is not None:
            bindings.append(
                ProfileBinding(
                    profile="gripper.width/1",
                    target="gripper",
                    role="gripper",
                    resources=["gripper"],
                    modes=["goal"],
                    controller="mujoco_gripper_position",
                    assistance="the fingers are driven together toward the requested gap at a fixed speed",
                    stop_deadline_wall_s=1.0,
                    limits=self._gripper_limits,
                    replaceable=True,
                )
            )
        return BackendFacts(
            info=BackendInfo(
                kind="mujoco",
                physics="simulated",
                notice=self._notice,
                versions={"mujoco": mujoco.__version__},
            ),
            world_id=self._world_id(),
            mode="position_control",
            clock_mode=self._clock_mode,
            clocks=[
                ClockInfo(
                    id="mujoco_sim",
                    epoch=self._world_id(),
                    description=(
                        f"simulation time in {self._model.opt.timestep:g} s steps, "
                        f"advanced {'on demand' if self._clock_mode == 'stepped' else 'in real time'}; "
                        "zero at world reset"
                    ),
                )
            ],
            frames=self._active_frames(),
            sensors=[
                *(
                    SensorInfo(
                        id=rid,
                        kind="joint_state",
                        provenance="simulation_ground_truth",
                        description=(
                            f"joint positions, velocities, and the force or torque the actuators apply at each "
                            f"joint of {rid}, read from the simulator"
                        ),
                    )
                    for rid in self._groups
                ),
                *(self._camera_sensor_info(name, cam) for name, cam in self._cameras.items()),
            ],
            revisions=self._revisions,
            resources=[group.spec for group in self._groups.values()],
            bindings=bindings,
            concurrent=[list(self._groups)] if len(self._groups) > 1 else [],
            management=[
                OperationSpec(name="recover", scope="live"),
                OperationSpec(name="world.reset", scope="context_reset"),
                *(
                    [
                        OperationSpec(name="studio.snapshot", scope="live"),
                        OperationSpec(name="studio.restore", scope="live"),
                        OperationSpec(name="studio.set_camera", scope="live"),
                        OperationSpec(name="studio.remove_camera", scope="live"),
                    ]
                    if self._authoring
                    else []
                ),
                *(
                    [OperationSpec(name="studio.apply_perturbation", scope="live")]
                    if self._authoring and self._hooks is not None and self._hooks.has_perturbations
                    else []
                ),
            ],
            period_s=PERIOD_S,
        )

    def apply(self, activity_id: str, contract: GoalCommand) -> None:
        group = self._groups[contract.resources[0]]
        if isinstance(contract.judge, JointPathJudge):
            columns = [group.spec.joints.index(name) for name in contract.judge.joints]
        elif isinstance(contract.judge, PoseJudge):
            columns = [group.spec.joints.index(name) for name in self._tool_joints]
        else:
            columns = list(range(len(group.spec.joints)))
        group.motion = _Motion(activity_id, self._data.time, columns, contract.judge)

    def stop(self, resources: Sequence[str]) -> None:
        for rid in resources:
            self._hold_measured(self._groups[rid])

    def _hold_measured(self, group: _Group) -> None:
        """The fallback: drop the motion and hold where the joints are measured to be."""
        group.motion = None
        group.reference = self._data.qpos[group.qpos].copy()
        group.reference_velocity.fill(0.0)
        group.reference_acceleration.fill(0.0)
        group.still_for = 0.0  # standstill has to be measured again after the command

    def manage(self, operation: str, parameters: dict[str, Any]) -> dict[str, Any]:
        if operation == "recover":
            for rid in parameters["resources"]:
                self._hold_measured(self._groups[rid])
            return {}
        if operation == "world.reset":
            with self._stepping:  # a capture shows the old world or the new one, each under its own world ID
                self._world += 1
                self._reset()
            return {"world_id": self._world_id()}
        if self._authoring and operation == "studio.snapshot":
            return self._snapshot_world()
        if self._authoring and operation == "studio.restore":
            raw = parameters.get("snapshot_b64")
            if not isinstance(raw, str) or not raw:
                raise RobotError("invalid_request", "studio.restore requires a non-empty snapshot_b64 string")
            return self._restore_world(raw)
        if self._authoring and operation == "studio.set_camera":
            return self._set_studio_camera(parameters)
        if self._authoring and operation == "studio.remove_camera":
            return self._remove_studio_camera(parameters)
        if (
            self._authoring
            and operation == "studio.apply_perturbation"
            and self._hooks is not None
            and self._hooks.has_perturbations
        ):
            kind = parameters.get("kind")
            if not isinstance(kind, str) or not kind:
                raise RobotError("invalid_request", "studio.apply_perturbation requires a non-empty kind string")
            params = parameters.get("params") or {}
            if not isinstance(params, dict):
                raise RobotError("invalid_request", "studio.apply_perturbation params must be an object")
            with self._stepping:
                try:
                    self._hooks.apply_perturbation(kind, params, self._model, self._data)
                except ValueError as error:
                    raise RobotError("invalid_request", str(error)) from None
                mujoco.mj_forward(self._model, self._data)
                for group in self._groups.values():
                    self._hold_measured(group)
            return {"sim_time_s": float(self._data.time)}
        raise RobotError("unsupported_operation", f"the MuJoCo backend has no {operation}", operation=operation)

    def _snapshot_world(self) -> dict[str, Any]:
        with self._stepping:
            mujoco.mj_forward(self._model, self._data)
            state_len = mujoco.mj_stateSize(self._model, SNAPSHOT_STATE_SPEC)
            mj_state = np.empty(state_len, dtype=np.float64)
            mujoco.mj_getState(self._model, self._data, mj_state, SNAPSHOT_STATE_SPEC)
            header = {
                "model_sha256": self._scene_sha256,
                "behind": float(self._behind),
                "lag": float(self._lag),
                "groups": {
                    rid: {
                        "reference": group.reference.tolist(),
                        "reference_velocity": group.reference_velocity.tolist(),
                        "reference_acceleration": group.reference_acceleration.tolist(),
                        "still_for": float(group.still_for),
                    }
                    for rid, group in self._groups.items()
                },
                "hooks": self._hooks.snapshot_extra() if self._hooks is not None else {},
            }
            sim_time = float(self._data.time)
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        blob = SNAPSHOT_MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + mj_state.tobytes()
        return {
            "snapshot_b64": base64.b64encode(blob).decode("ascii"),
            "sim_time_s": sim_time,
            "model_sha256": self._scene_sha256,
        }

    def _restore_world(self, snapshot_b64: str) -> dict[str, Any]:
        try:
            blob = base64.b64decode(snapshot_b64, validate=True)
        except ValueError:
            raise RobotError("invalid_request", "studio.restore snapshot_b64 is not valid base64") from None
        if len(blob) < 8 or blob[:4] != SNAPSHOT_MAGIC:
            raise RobotError("invalid_request", "studio.restore snapshot has unrecognized header")
        (header_len,) = struct.unpack_from("<I", blob, 4)
        payload_offset = 8 + header_len
        if payload_offset > len(blob):
            raise RobotError("invalid_request", "studio.restore snapshot header is truncated")
        try:
            header = json.loads(blob[8:payload_offset].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise RobotError("invalid_request", "studio.restore snapshot header is not valid JSON") from None
        if header.get("model_sha256") != self._scene_sha256:
            raise RobotError(
                "stale_context",
                f"snapshot model_sha256 {header.get('model_sha256')!r} does not match "
                f"loaded scene {self._scene_sha256!r}",
            )
        state_len = mujoco.mj_stateSize(self._model, SNAPSHOT_STATE_SPEC)
        raw_state = blob[payload_offset:]
        if len(raw_state) != state_len * 8:
            raise RobotError("invalid_request", "studio.restore snapshot physics state size does not match model")
        mj_state = np.frombuffer(raw_state, dtype=np.float64)
        groups_meta = header.get("groups", {})
        if set(groups_meta) != set(self._groups):
            raise RobotError("invalid_request", "studio.restore snapshot control groups do not match backend")
        with self._stepping:
            mujoco.mj_setState(self._model, self._data, mj_state, SNAPSHOT_STATE_SPEC)
            mujoco.mj_forward(self._model, self._data)
            for rid, group in self._groups.items():
                gm = groups_meta[rid]
                group.reference = np.asarray(gm["reference"], dtype=float)
                group.reference_velocity = np.asarray(gm["reference_velocity"], dtype=float)
                group.reference_acceleration = np.asarray(gm["reference_acceleration"], dtype=float)
                group.still_for = float(gm["still_for"])
                group.motion = None
            self._behind = float(header.get("behind", 0.0))
            self._lag = float(header.get("lag", 0.0))
            self._last = None
            if self._hooks is not None:
                self._hooks.restore_extra(header.get("hooks") or {})
            sim_time = float(self._data.time)
        return {"sim_time_s": sim_time, "world_id": self._world_id()}

    # -- StudioHost protocol (authoring-only) ------------------------------

    @property
    def clock(self) -> Clock:
        return self._clock

    def studio_model(self) -> mujoco.MjModel:
        return self._model

    def studio_scene_sha256(self) -> str:
        return self._scene_sha256

    def studio_scene_bodies(self) -> list[SceneBody]:
        with self._stepping:
            poses = {
                name: (self._data.xpos[item.bid].tolist(), self._data.xquat[item.bid].tolist())
                for name, item in self._arrangeable.items()
            }
            moved = set(self._arranged)
        return [
            SceneBody(
                body=name,
                xml_name=item.xml_name,
                file=item.file,
                free=item.free,
                moved=name in moved,
                geom_ids=item.geom_ids,
                position_m=poses[name][0],
                orientation_xyzw=[*poses[name][1][1:], poses[name][1][0]],
            )
            for name, item in self._arrangeable.items()
        ]

    def studio_set_body_pose(self, body: str, position_m: Sequence[float], orientation_xyzw: Sequence[float]) -> None:
        item = self._arrangeable.get(body)
        if item is None:
            raise RobotError("invalid_request", f"{body!r} is not an object Studio can arrange")
        x, y, z, w = orientation_xyzw
        wxyz = np.array([w, x, y, z], dtype=float)
        norm = float(np.linalg.norm(wxyz))
        if norm < 1e-9:
            raise RobotError("invalid_request", "orientation_xyzw must not be zero")
        wxyz /= norm
        model, data = self._model, self._data
        with self._stepping:
            if item.free:
                jnt = int(model.body_jntadr[item.bid])
                adr, dof = int(model.jnt_qposadr[jnt]), int(model.jnt_dofadr[jnt])
                data.qpos[adr : adr + 3] = position_m
                data.qpos[adr + 3 : adr + 7] = wxyz
                data.qvel[dof : dof + 6] = 0.0
            else:
                model.body_pos[item.bid] = position_m
                model.body_quat[item.bid] = wxyz
            mujoco.mj_forward(model, data)
            self._arranged.add(body)

    def studio_copy_frame(self, dst: mujoco.MjData) -> None:
        with self._stepping:
            mujoco.mj_copyData(dst, self._model, self._data)

    def studio_preview(
        self,
        dst: mujoco.MjData,
        *,
        target: str | None = None,
        position_m: Sequence[float] | None = None,
        orientation_xyzw: Sequence[float] | None = None,
        joint_positions: Mapping[str, float] | None = None,
    ) -> PreviewResult:
        if not self._authoring:
            raise RobotError("unsupported_operation", "kinematic preview requires authoring=True")
        self.studio_copy_frame(dst)
        cur_q = {
            name: float(dst.qpos[adr])
            for group in self._groups.values()
            for name, adr in zip(group.spec.joints, group.qpos, strict=True)
        }
        pos_err: float | None = None
        ori_err: float | None = None
        reachable = True
        detail: str | None = None
        if joint_positions:
            for group in self._groups.values():
                for name, adr in zip(group.spec.joints, group.qpos, strict=True):
                    if name in joint_positions:
                        jid = self._model.joint(name).id
                        lo, hi = float(self._model.jnt_range[jid, 0]), float(self._model.jnt_range[jid, 1])
                        val = float(np.clip(joint_positions[name], lo, hi))
                        dst.qpos[adr] = val
                        cur_q[name] = val
        elif position_m is not None:
            if self._tool_limits is None:
                raise RobotError("unsupported_profile", "this rig has no tool_site for Cartesian IK preview")
            solved = self._kinematics.ik_step(
                cur_q,
                position_m,
                orientation_xyzw,
                joint_names=self._tool_joints,
                damping=0.025,
                max_iters=25,
                rot_weight=0.4 if orientation_xyzw is not None else 0.0,
            )
            arm_group = self._groups["arm"]
            for name, adr in zip(arm_group.spec.joints, arm_group.qpos, strict=True):
                if name in solved:
                    dst.qpos[adr] = solved[name]
                    cur_q[name] = solved[name]
            actual_pos, actual_quat = self._kinematics.tool_pose(cur_q)
            pos_err = float(np.linalg.norm(np.asarray(position_m, dtype=float) - np.asarray(actual_pos)))
            if orientation_xyzw is not None:
                q_rel = quat_mul(orientation_xyzw, quat_inv(actual_quat))
                ori_err = 2.0 * math.acos(min(1.0, abs(float(q_rel[3]))))
            reachable = pos_err <= 0.015 and (ori_err is None or ori_err <= 0.15)
            if not reachable:
                detail = f"IK residual {pos_err * 1000:.1f} mm"
        mujoco.mj_kinematics(self._model, dst)
        mujoco.mj_comPos(self._model, dst)
        mujoco.mj_camlight(self._model, dst)
        tool_poses: dict[str, Pose] = {}
        if self._tool_limits is not None:
            t_pos, t_quat = self._kinematics.tool_pose(cur_q)
            tool_poses["arm"] = Pose(frame_id="world", position_m=t_pos, orientation_xyzw=t_quat)
        return PreviewResult(
            reachable=reachable,
            position_error_m=round(pos_err, 5) if pos_err is not None else None,
            orientation_error_rad=round(ori_err, 5) if ori_err is not None else None,
            tool_poses=tool_poses,
            joint_positions={k: round(v, 5) for k, v in cur_q.items()},
            detail=detail,
        )

    def _camera_sensor_info(self, name: str, cam: _SimCamera) -> SensorInfo:
        w, h = camera_resolution_for_model(self._model, cam.cam_id)
        fmt = "RGB as JPEG and aligned metric depth" if cam.spec.depth else "RGB as JPEG"
        return SensorInfo(
            id=name,
            kind=cam.kind,
            provenance="simulation_ground_truth",
            description=f"{w}x{h} {fmt}, rendered from camera {name!r}",
            video_fps=VIDEO_FPS,
        )

    def _set_studio_camera(self, parameters: dict[str, Any]) -> dict[str, Any]:
        name = parameters.get("name")
        spec_raw = parameters.get("spec")
        if not isinstance(name, str) or not name or any(ch.isspace() for ch in name):
            raise RobotError("invalid_request", "studio.set_camera requires a valid camera name without whitespace")
        if name.startswith(STUDIO_CAMERA_SLOT_PREFIX):
            raise RobotError("invalid_request", f"camera name {name!r} uses a reserved prefix")
        if not isinstance(spec_raw, dict):
            raise RobotError("invalid_request", "studio.set_camera requires a spec object")
        try:
            spec = CameraSpec.model_validate(spec_raw)
            resolved = resolve_camera(name, spec)
        except Exception as error:
            raise RobotError("invalid_request", f"invalid camera spec for {name!r}: {error}") from None

        with self._stepping:
            existing = self._cameras.get(name)
            if existing is not None:
                cid = existing.cam_id
            else:
                if not self._free_studio_slots:
                    raise RobotError(
                        "limit_exceeded",
                        f"all {STUDIO_CAMERA_SLOTS} dynamic Studio camera slots are in use; "
                        "remove a camera or pass them via --cameras cameras.toml",
                    )
                cid = self._free_studio_slots.pop(0)
            try:
                update_live_camera(self._model, self._data, name, resolved, cam_id=cid)
            except Exception:
                if existing is None and cid in self._slot_cids:
                    self._free_studio_slots.insert(0, cid)
                raise
            kind: Literal["camera", "spectator_camera"] = "camera" if resolved.role == "robot" else "spectator_camera"
            self._cameras[name] = _SimCamera(cam_id=cid, kind=kind, spec=resolved)
            self._sync_camera_kinematics()
            return self._serialize_studio_camera(name, self._data)

    def _remove_studio_camera(self, parameters: dict[str, Any]) -> dict[str, Any]:
        name = parameters.get("name")
        if not isinstance(name, str) or name not in self._cameras:
            raise RobotError("unsupported_sensor", f"no camera named {name!r}")
        with self._stepping:
            cam = self._cameras.pop(name)
            if cam.cam_id in self._slot_cids:
                self._free_studio_slots.append(cam.cam_id)
                self._free_studio_slots.sort()
            self._sync_camera_kinematics()
        return {"removed": name}

    def _serialize_studio_camera(self, name: str, data: mujoco.MjData) -> dict[str, Any]:
        cam = self._cameras[name]
        spec = cam.spec
        w_pos, w_xyzw = mujoco_camera_world_optical_pose(data, cam.cam_id)
        intr = spec.intrinsics
        return {
            "name": name,
            "cam_id": cam.cam_id,
            "role": spec.role,
            "parent_frame": spec.parent_frame,
            "position_m": [round(v, 6) for v in spec.position_m],
            "orientation_xyzw": [round(v, 6) for v in spec.orientation_xyzw],
            "world_position_m": [round(v, 6) for v in w_pos],
            "world_orientation_xyzw": [round(v, 6) for v in w_xyzw],
            "look_at_m": [round(v, 6) for v in spec.look_at_m] if spec.look_at_m is not None else None,
            "roll_deg": round(spec.roll_deg, 3),
            "resolution": [intr.width, intr.height],
            "focal_px": [round(intr.fx, 3), round(intr.fy, 3)],
            "principal_px": [round(intr.cx, 3), round(intr.cy, 3)],
            "fovx_deg": round(intr.fovx_deg, 2),
            "fovy_deg": round(intr.fovy_deg, 2),
            "fovd_deg": round(intr.fovd_deg, 2),
            "preset": spec.preset,
            "depth": spec.depth,
            "depth_range_m": [round(spec.depth_range_m[0], 4), round(spec.depth_range_m[1], 4)],
            "calibration": spec.calibration,
            "spec": spec.to_camera_spec().model_dump(exclude_none=True),
        }

    def studio_cameras(self, preview_data: mujoco.MjData | None = None) -> dict[str, Any]:
        """Return live active cameras (pose, intrinsics, world optical pose), parent bodies, and presets."""
        with self._stepping:
            src = preview_data if preview_data is not None else self._data
            mujoco.mj_camlight(self._model, src)
            cams = [self._serialize_studio_camera(name, src) for name in self._cameras]
        bodies = ["world"]
        for bid in range(1, self._model.nbody):
            bname = self._model.body(bid).name
            if bname:
                bodies.append(bname)
        presets = [
            {
                "name": p.name,
                "description": p.description,
                "native_resolution": [p.native_width, p.native_height],
                "native_fovx_deg": p.native_fovx_deg,
                "native_fovy_deg": p.native_fovy_deg,
                "default_depth": p.default_depth,
                "depth_range_m": list(p.depth_range_m),
            }
            for p in LENS_PRESETS.values()
        ]
        return {
            "cameras": cams,
            "parent_frames": bodies,
            "presets": presets,
            "free_slots": len(self._free_studio_slots),
        }

    def studio_camera_rig(self, *, replace: bool = False) -> CameraRig:
        """Build a portable `CameraRig` representing every currently active camera."""
        return CameraRig(
            version=1,
            replace=replace,
            cameras={name: cam.spec.to_camera_spec() for name, cam in self._cameras.items()},
        )

    def studio_check_visibility(
        self,
        point_world_m: Sequence[float],
        *,
        preview_data: mujoco.MjData | None = None,
    ) -> list[dict[str, Any]]:
        """Check visibility, FOV margin, depth range, and raycast occlusion of `point_world_m` from every camera."""
        geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        with self._stepping:
            if preview_data is not None:
                mujoco.mj_copyData(self._vis_data, self._model, preview_data)
            else:
                mujoco.mj_copyData(self._vis_data, self._model, self._data)
            mujoco.mj_camlight(self._model, self._vis_data)
            model, data = self._model, self._vis_data

            def raycast(origin: Sequence[float], unit_dir: Sequence[float]) -> tuple[float, str | None]:
                geomid = np.array([-1], dtype=np.int32)
                dist = float(
                    mujoco.mj_ray(
                        model,
                        data,
                        np.asarray(origin, dtype=np.float64),
                        np.asarray(unit_dir, dtype=np.float64),
                        geomgroup,
                        1,
                        -1,
                        geomid,
                    )
                )
                hit_name = None
                if dist >= 0.0 and int(geomid[0]) >= 0:
                    gid = int(geomid[0])
                    hit_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
                    if not hit_name:
                        bid = int(model.geom_bodyid[gid])
                        hit_name = model.body(bid).name or f"geom_{gid}"
                return dist, hit_name

            reports: list[dict[str, Any]] = []
            for cname, cam in self._cameras.items():
                cid = cam.cam_id
                w, h = camera_resolution_for_model(model, cid)
                focal_px, principal_px = read_mujoco_intrinsics(model, cid, w, h)
                cam_pos, cam_xyzw = mujoco_camera_world_optical_pose(data, cid)
                cam_img = CameraImage(
                    kind="rgb",
                    media_type="image/jpeg",
                    width=w,
                    height=h,
                    clock_id="mujoco_sim",
                    clock_epoch=self._world_id(),
                    capture_time_ns=str(round(data.time * 1e9)),
                    calibration="sim_exact",
                    focal_px=focal_px,
                    principal_px=principal_px,
                    camera_pose=Pose(frame_id="world", position_m=cam_pos, orientation_xyzw=cam_xyzw),
                )
                rep = check_point_visibility(
                    point_world_m,
                    cname,
                    cam_img,
                    depth_range_m=cam.spec.depth_range_m,
                    raycast_fn=raycast,
                )
                entry = rep.to_dict()
                entry["role"] = "robot" if cam.kind == "camera" else "spectator"
                reports.append(entry)
            return reports

    def render_at_joints(self, sensor: str, joint_positions: Mapping[str, float]) -> list[Frame]:
        """Pose named joints kinematically and render `sensor` (for sim-over-real visual alignment checks)."""
        with self._stepping:
            for jname, qval in joint_positions.items():
                jid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                if jid >= 0:
                    self._data.qpos[int(self._model.jnt_qposadr[jid])] = float(qval)
            mujoco.mj_forward(self._model, self._data)
        return self.capture(sensor)

    def capture(self, sensor: str) -> list[Frame]:
        return self._render_thread.submit(self._render, sensor).result()

    def _get_renderer(self, width: int, height: int, camera: str) -> mujoco.Renderer:
        key = (height, width)
        renderer = self._renderers.get(key)
        if renderer is not None:
            return renderer
        model = self._model
        if width > int(model.vis.global_.offwidth):
            model.vis.global_.offwidth = width
        if height > int(model.vis.global_.offheight):
            model.vis.global_.offheight = height
        try:
            renderer = mujoco.Renderer(model, height=height, width=width)
        except Exception as error:  # no OpenGL context could be made in this process
            raise RobotError(
                "backend_error",
                f"MuJoCo cannot render camera {camera!r} here: {error} (the MUJOCO_GL environment variable "
                "chooses its OpenGL, such as egl on a machine without a display)",
            ) from None
        self._renderers[key] = renderer
        return renderer

    def _render(self, camera: str) -> list[Frame]:
        """On the render thread: render RGB (and optional metric depth) for `camera`."""
        model = self._model
        with self._stepping:
            cam = self._cameras.get(camera)
            if cam is None:
                raise RobotError("unsupported_sensor", f"no camera named {camera!r}")
            cid = cam.cam_id
            cam_spec = cam.spec
            width, height = camera_resolution_for_model(model, cid)
            mujoco.mj_copyData(self._shown, model, self._data)
            mujoco.mj_camlight(model, self._shown)
            focal_px, principal_px = read_mujoco_intrinsics(model, cid, width, height)
            cam_pos, cam_xyzw = mujoco_camera_world_optical_pose(self._shown, cid)
            world = self._world_id()
            want_depth = bool(cam_spec.depth)
            depth_range = cam_spec.depth_range_m
            cal_status = "calibrated" if cam_spec.calibration == "calibrated" else "sim_exact"

        renderer = self._get_renderer(width, height, camera)
        shown = self._shown
        renderer.update_scene(shown, camera=cid)
        pixels = renderer.render()
        encoded = BytesIO()
        Image.fromarray(pixels).save(encoded, format="JPEG", quality=JPEG_QUALITY)
        image = CameraImage(
            kind="rgb",
            media_type="image/jpeg",
            width=width,
            height=height,
            clock_id="mujoco_sim",
            clock_epoch=world,
            capture_time_ns=str(round(shown.time * 1e9)),
            calibration=cal_status,
            focal_px=focal_px,
            principal_px=principal_px,
            camera_pose=Pose(
                frame_id="world",
                position_m=cam_pos,
                orientation_xyzw=cam_xyzw,
            ),
        )
        frames = [Frame(image=image, data=encoded.getvalue())]
        if want_depth:
            renderer.enable_depth_rendering()
            try:
                renderer.update_scene(shown, camera=cid)
                depth_raw = np.asarray(renderer.render(), dtype=np.float32)
            finally:
                renderer.disable_depth_rendering()
            min_d, max_d = depth_range
            depth_clean = np.where(
                np.isfinite(depth_raw) & (depth_raw >= min_d) & (depth_raw <= max_d),
                depth_raw,
                0.0,
            ).astype(np.float32)
            depth_buf = BytesIO()
            np.save(depth_buf, depth_clean, allow_pickle=False)
            frames.append(
                Frame(
                    image=image.model_copy(update={"kind": "depth", "media_type": "application/x-npy"}),
                    data=depth_buf.getvalue(),
                )
            )
        return frames

    def close(self) -> None:
        def free() -> None:
            for renderer in self._renderers.values():
                renderer.close()
            self._renderers.clear()

        # Freed on the render thread, after the captures already asked for: from any other thread (the garbage
        # collector's at exit, for one) the renderer would wait forever for its OpenGL context.
        self._render_thread.submit(free)
        self._render_thread.shutdown()

    def advance(self) -> Feedback:
        """Step physics up to the host clock, running every group's controller on each step."""
        model, data = self._model, self._data
        now = self._clock.now()
        if self._last is not None:
            self._behind += max(0.0, now - self._last)
        self._last = now
        if self._clock_mode == "realtime" and self._behind > MAX_CATCH_UP_S:
            self._lag += self._behind - MAX_CATCH_UP_S
            self._behind = MAX_CATCH_UP_S
        step = model.opt.timestep
        n_steps = int(self._behind / step + 1e-9) if self._clock_mode == "stepped" else int(self._behind / step)
        with self._stepping:  # a capture copies the world between steps, never halfway through one
            for _ in range(n_steps):
                for group in self._groups.values():
                    self._control(group, step)
                mujoco.mj_step(model, data)
                if self._hooks is not None:
                    self._hooks.on_step(model, data)
                self._behind = max(0.0, self._behind - step)

        all_qpos = {
            name: q
            for group in self._groups.values()
            for name, q in zip(group.spec.joints, data.qpos[group.qpos].tolist(), strict=True)
        }
        kin = self._kinematics.snapshot(all_qpos)
        tool_snapshot = kin.tool_pose if self._tool_limits is not None else None

        feedback = Feedback(execution_time_s=data.time, samples={}, transforms=kin.transforms, lag_s=self._lag)
        for rid, group in self._groups.items():
            names = group.spec.joints
            positions, velocities = data.qpos[group.qpos], data.qvel[group.dof]
            values: dict[str, Any] = {
                "positions": dict(zip(names, positions.tolist(), strict=True)),
                "velocities": dict(zip(names, velocities.tolist(), strict=True)),
                "actuator_forces": dict(zip(names, data.qfrc_actuator[group.dof].tolist(), strict=True)),
            }
            if rid == "arm" and tool_snapshot is not None:
                values["tool"] = {
                    "frame_id": "world",
                    "position_m": tool_snapshot[0],
                    "orientation_xyzw": tool_snapshot[1],
                }
            if rid == "gripper":
                values["width_m"] = float(positions.sum())
            feedback.samples[rid] = Sample(
                source=f"mujoco:{rid}",
                provenance="simulation_ground_truth",
                clock_id="mujoco_sim",
                clock_epoch=self._world_id(),
                capture_time_ns=str(round(data.time * 1e9)),
                valid=True,
                values=values,
            )
            if group.motion is not None:
                status = group.motion.judge.status or ActivityStatus("executing")
                feedback.activities[group.motion.activity_id] = status
                if status.phase == "done":
                    group.motion = None  # the reference it reached stays in place as the hold
                    group.reference_velocity.fill(0.0)
                    group.reference_acceleration.fill(0.0)
            feedback.stopped[rid] = group.motion is None and group.still_for >= group.settle_time_s
            feedback.holding[rid] = dict(zip(names, group.reference.tolist(), strict=True))
            feedback.references[rid] = JointReference(
                positions=dict(zip(names, group.reference.tolist(), strict=True)),
                velocities=dict(zip(names, group.reference_velocity.tolist(), strict=True)),
                accelerations=dict(zip(names, group.reference_acceleration.tolist(), strict=True)),
            )
        return feedback

    def _control(self, group: _Group, step: float) -> None:
        """One physics step of one group: update the reference, command the actuators, judge the motion."""
        data = self._data
        positions, velocities = data.qpos[group.qpos], data.qvel[group.dof]
        previous_velocity = group.reference_velocity.copy()
        rates = np.zeros(len(group.reference))
        motion = group.motion
        status = motion.judge.status if motion is not None else None
        if motion is not None and (status is None or status.phase in ("executing", "finishing")):
            judge = motion.judge
            if isinstance(judge, JointPathJudge):
                # joints.trajectory/1, joints.smooth/1, or any registered JointPathJudge: follow its reference.
                elapsed = data.time - motion.started
                reference, wanted = judge.reference(elapsed)
                columns = motion.columns
                group.reference[columns] = reference
                status = judge.update(elapsed, positions[columns].tolist(), velocities[columns].tolist(), step)
                if status.phase != "failed":
                    rates[columns] = wanted
            elif isinstance(judge, PoseJudge):
                elapsed = data.time - motion.started
                ref_pos, ref_quat = judge.reference(elapsed)
                seed = {
                    name: q
                    for g in self._groups.values()
                    for name, q in zip(g.spec.joints, g.reference.tolist(), strict=True)
                }
                solved = self._kinematics.ik_step(
                    seed,
                    ref_pos,
                    ref_quat,
                    joint_names=self._tool_joints,
                    damping=0.03,
                    max_iters=3,
                    rot_weight=0.35,
                    step_limit=0.04,
                )
                prev_ref = group.reference[motion.columns].copy()
                next_ref = np.array([solved[name] for name in self._tool_joints], dtype=float)
                group.reference[motion.columns] = next_ref
                cur_q = {
                    name: q
                    for g in self._groups.values()
                    for name, q in zip(g.spec.joints, data.qpos[g.qpos].tolist(), strict=True)
                }
                cur_pos, cur_quat = self._kinematics.tool_pose(cur_q)
                status = judge.update(elapsed, cur_pos, cur_quat, step)
                if status.phase != "failed" and step > 0:
                    rates[motion.columns] = (next_ref - prev_ref) / step
            else:
                # gripper.width/1: walk every finger's reference toward an equal share of the gap.
                fingers = len(group.reference)
                share = group.low + (judge.action.width_m - group.low.sum()) / fingers
                reach = judge.limits.speed_m_s / fingers * step
                group.reference += np.clip(share - group.reference, -reach, reach)
                judge.update(float(positions.sum()), step)
        group.reference_velocity = rates
        group.reference_acceleration = (rates - previous_velocity) / step if step > 0 else np.zeros_like(rates)
        # Each actuator's force is gain*ctrl + bias0 + bias1*length + bias2*velocity. This ctrl turns it into a
        # spring and damper on the error from the reference length and velocity, so the damping acts on the
        # velocity error instead of on the motion itself.
        lengths, speeds = group.moves @ group.reference, group.moves @ rates
        bias0, bias1, bias2 = group.bias.T
        data.ctrl[group.actuators] = -(bias0 + bias1 * lengths + bias2 * speeds) / group.gain
        still = bool(np.all(np.abs(velocities) <= group.still_speed))
        group.still_for = group.still_for + step if still else 0.0


def _is_position_servo(model: mujoco.MjModel, actuator: int) -> bool:
    """gain*ctrl + bias0 + bias1*length + bias2*velocity, pulling back toward a length that ctrl sets: what
    `<position>` builds. The controller relies on that form."""
    return bool(
        model.actuator_gaintype[actuator] == mujoco.mjtGain.mjGAIN_FIXED
        and model.actuator_biastype[actuator] == mujoco.mjtBias.mjBIAS_AFFINE
        and model.actuator_gainprm[actuator, 0] > 0
        and model.actuator_biasprm[actuator, 1] < 0
    )


# --------------------------------------------------------------------------
# Checking a rig
# --------------------------------------------------------------------------

HOLD_S = 2.0  # how long the start pose must hold
MOVE_S = 1.5  # how long each checking move takes
MOVE = 0.15  # how far each checking move goes, in the joint's unit: at most a fifth of the joint's range
GOAL_WAIT_S = 90.0  # longer than any goal's own deadline


@dataclass(frozen=True)
class Step:
    """One thing check() tried, and what was measured."""

    name: str
    passed: bool
    detail: str


def check(folder: Path, images: Path) -> list[Step]:
    """Drive a rig as a client would, through the runtime and its judges, and say what was measured.

    A rig that cannot be loaded raises StartupError, as it does when a service starts it. One that loads is
    asked to hold its start pose, to move each arm joint to a goal and back, to close and open its gripper, and
    to take a picture with each of its cameras, saved into `images`.

    Passing shows that the rig is wired correctly: its joints, actuators, start pose, and cameras are what
    rig.toml says. It does not show that the arm is strong enough for a task: an SO-101 with one actuator at a
    hundredth of its stiffness still passes. It does not show that a camera is aimed well either: a camera
    inside a mesh still renders a picture. Look at the pictures.
    """
    clock = ManualClock()
    steps: list[Step] = []
    with (
        MujocoBackend(clock, folder) as backend,
        tempfile.TemporaryDirectory(prefix="homunculus-check-") as temporary,
        Journal(Path(temporary) / "journal.sqlite", "boot-check") as journal,
    ):
        runtime = Runtime(folder.name, backend, journal, boot_id="boot-check", clock=clock)
        client = Principal("check")
        context = runtime.describe().context_id
        limits = {binding.profile: binding.limits for binding in runtime.describe().profiles}
        arm = limits["joints.trajectory/1"]
        requests = itertools.count()

        def run(seconds: float) -> None:
            for _ in range(round(seconds / PERIOD_S)):
                clock.t += PERIOD_S
                runtime.tick()
                journal.flush()

        def positions() -> dict[str, float]:
            return runtime.observe().samples["arm"].values["positions"]

        def finish(action: JointTrajectoryGoal | GripperWidthGoal) -> Goal:
            """Submit a goal and run until it ends by its own rules: success, a tolerance, or its deadline."""
            request = GoalSubmit(
                request_id=f"check-{next(requests)}", session_id=session, context_id=context, action=action
            )
            goal_id = runtime.submit_goal(client, request).goal_id
            waited = 0.0
            while runtime.goal(goal_id).state not in TERMINAL_GOAL_STATES and waited < GOAL_WAIT_S:
                run(0.25)
                waited += 0.25
            run(0.25)  # the resources settle before the next goal asks for them
            return runtime.goal(goal_id)

        def move(joint: str, position: float) -> Goal:
            point = TrajectoryPoint(time_s=MOVE_S, positions=[position], velocities=[0.0])
            return finish(
                JointTrajectoryGoal(profile="joints.trajectory/1", target="arm", joints=[joint], points=[point])
            )

        def outcome(goal: Goal) -> str:
            return goal.state if goal.result is None else f"{goal.state} ({goal.result.reason})"

        units = {limit.name: limit.unit for limit in arm.joints}
        home = positions()
        run(HOLD_S)
        held = positions()
        worst = max(home, key=lambda joint: abs(held[joint] - home[joint]))
        drift = abs(held[worst] - home[worst])
        steps.append(
            Step(
                "holds its start pose",
                drift <= arm.goal_tolerance,
                f"{worst} moved {drift:.4f} {units[worst]} in {HOLD_S:g} s; {arm.goal_tolerance:g} is allowed",
            )
        )
        if not steps[-1].passed:
            return steps  # nothing after this would start from where it says it starts

        session = runtime.open_session(
            client, SessionOpen(request_id=f"check-{next(requests)}", context_id=context)
        ).session_id
        failed = []
        for limit in arm.joints:
            start = positions()[limit.name]
            step = min(MOVE, 0.2 * (limit.max_position - limit.min_position))
            toward_middle = 1 if start < (limit.min_position + limit.max_position) / 2 else -1
            out = move(limit.name, start + toward_middle * step)
            back = move(limit.name, home[limit.name])
            if out.state != "succeeded" or back.state != "succeeded":
                failed.append(f"{limit.name}: out {outcome(out)}, back {outcome(back)}")
        steps.append(
            Step(
                "each arm joint reaches a goal and returns",
                not failed,
                "; ".join(failed) or f"{len(arm.joints)} joints, each moved up to {MOVE:g} rad or m and back",
            )
        )

        if "gripper.width/1" in limits:
            gripper = limits["gripper.width/1"]
            widths = [(gripper.min_width_m + gripper.max_width_m) / 2, gripper.max_width_m]
            goals = [
                finish(GripperWidthGoal(profile="gripper.width/1", target="gripper", width_m=width)) for width in widths
            ]
            steps.append(
                Step(
                    "the gripper closes halfway and opens",
                    all(goal.state == "succeeded" for goal in goals),
                    ", ".join(f"{width:.3f} m {outcome(goal)}" for width, goal in zip(widths, goals, strict=True)),
                )
            )

        for sensor in runtime.describe().sensors:
            if sensor.kind != "camera":
                continue
            try:
                image = runtime.observe([sensor.id]).images[0]
            except RobotError as error:
                steps.append(Step(f"camera {sensor.id} takes a picture", False, error.message))
                continue
            images.mkdir(parents=True, exist_ok=True)
            path = images / f"{folder.name}-{sensor.id}.jpg"
            path.write_bytes(runtime.image(image.handle)[1])
            steps.append(
                Step(f"camera {sensor.id} takes a picture", True, f"{image.width}x{image.height}, saved as {path}")
            )
        return steps
