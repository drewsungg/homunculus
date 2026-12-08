"""Concrete MuJoCo kinematics (FK, damped-LS IK), pure-Python frame-tree math, pinhole projection, and calibration."""

from __future__ import annotations

import hashlib
import math
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .client import default_home
from .models import (
    CalibrationStatus,
    CameraCalibration,
    CameraImage,
    FrameTransform,
    Pose,
    RobotCalibration,
    RobotError,
)
from .runtime import StartupError

_CAL_RANK: dict[CalibrationStatus, int] = {
    "sim_exact": 0,
    "calibrated": 1,
    "nominal": 2,
    "uncalibrated": 3,
}
_RANK_CAL: dict[int, CalibrationStatus] = {rank: name for name, rank in _CAL_RANK.items()}


# --------------------------------------------------------------------------
# Pure-Python rigid-body & pinhole geometry (no MuJoCo dependency)
# --------------------------------------------------------------------------


def _normalize_quat(xyzw: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in xyzw))
    if norm <= 1e-12:
        raise ValueError("quaternion must have non-zero norm")
    return [v / norm for v in xyzw]


def quat_to_mat(xyzw: Sequence[float]) -> list[list[float]]:
    """3x3 rotation matrix (parent from child) for a unit xyzw quaternion."""
    x, y, z, w = _normalize_quat(xyzw)
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]


def mat3_to_xyzw(m: Sequence[Sequence[float]]) -> list[float]:
    """Convert a 3x3 proper rotation matrix into a unit [x, y, z, w] quaternion."""
    m00, m01, m02 = float(m[0][0]), float(m[0][1]), float(m[0][2])
    m10, m11, m12 = float(m[1][0]), float(m[1][1]), float(m[1][2])
    m20, m21, m22 = float(m[2][0]), float(m[2][1]), float(m[2][2])
    trace = m00 + m11 + m22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w, x, y, z = (m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w, x, y, z = (m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w, x, y, z = (m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s
    return _normalize_quat((x, y, z, w))


def quat_mul(a: Sequence[float], b: Sequence[float]) -> list[float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return _normalize_quat(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def quat_inv(xyzw: Sequence[float]) -> list[float]:
    x, y, z, w = _normalize_quat(xyzw)
    return [-x, -y, -z, w]


def rotate_vec(xyzw: Sequence[float], vec: Sequence[float]) -> list[float]:
    rot = quat_to_mat(xyzw)
    return [sum(rot[row][col] * vec[col] for col in range(3)) for row in range(3)]


def compose_tf(
    a_pos: Sequence[float],
    a_xyzw: Sequence[float],
    b_pos: Sequence[float],
    b_xyzw: Sequence[float],
) -> tuple[list[float], list[float]]:
    """Compose transform A (frame0 -> frame1) with B (frame1 -> frame2)."""
    rotated = rotate_vec(a_xyzw, b_pos)
    return [a + r for a, r in zip(a_pos, rotated, strict=True)], quat_mul(a_xyzw, b_xyzw)


def invert_tf(pos: Sequence[float], xyzw: Sequence[float]) -> tuple[list[float], list[float]]:
    q_inv = quat_inv(xyzw)
    rotated = rotate_vec(q_inv, pos)
    return [-v for v in rotated], q_inv


@dataclass(frozen=True)
class _Edge:
    target: str
    position_m: list[float]
    orientation_xyzw: list[float]
    calibration: CalibrationStatus


@dataclass(frozen=True)
class _Frontier:
    node: str
    position_m: list[float]
    orientation_xyzw: list[float]
    worst_rank: int


def resolve_transform(
    transforms: Sequence[FrameTransform],
    frame_id: str,
    in_frame: str = "world",
) -> tuple[Pose, CalibrationStatus]:
    """Resolve `frame_id` expressed in `in_frame` by walking the directed transform tree."""
    edges: dict[str, list[_Edge]] = {}
    for tf in transforms:
        edges.setdefault(tf.parent, []).append(
            _Edge(tf.child, list(tf.position_m), list(tf.orientation_xyzw), tf.calibration)
        )
        inv_pos, inv_q = invert_tf(tf.position_m, tf.orientation_xyzw)
        edges.setdefault(tf.child, []).append(_Edge(tf.parent, inv_pos, inv_q, tf.calibration))

    known = set(edges) | {"world"}
    if frame_id == in_frame:
        if frame_id not in known:
            raise RobotError(
                "unsupported_parameter",
                f"unknown frame {frame_id!r}; known frames: {', '.join(sorted(known))}",
                parameter="frame_id",
                supported=sorted(known),
            )
        return (
            Pose(frame_id=in_frame, position_m=[0.0, 0.0, 0.0], orientation_xyzw=[0.0, 0.0, 0.0, 1.0]),
            "sim_exact",
        )

    if in_frame not in edges or frame_id not in edges:
        raise RobotError(
            "unsupported_parameter",
            f"cannot resolve frame {frame_id!r} in {in_frame!r}; known frames: {', '.join(sorted(edges)) or 'none'}",
            parameter="frame_id",
            supported=sorted(edges),
        )

    queue: deque[_Frontier] = deque([_Frontier(in_frame, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], 0)])
    visited = {in_frame}
    while queue:
        cur = queue.popleft()
        for edge in edges.get(cur.node, ()):
            if edge.target in visited:
                continue
            n_pos, n_q = compose_tf(cur.position_m, cur.orientation_xyzw, edge.position_m, edge.orientation_xyzw)
            n_rank = max(cur.worst_rank, _CAL_RANK[edge.calibration])
            if edge.target == frame_id:
                return Pose(frame_id=in_frame, position_m=n_pos, orientation_xyzw=n_q), _RANK_CAL[n_rank]
            visited.add(edge.target)
            queue.append(_Frontier(edge.target, n_pos, n_q, n_rank))

    raise RobotError(
        "unsupported_parameter",
        f"frame {frame_id!r} is not connected to {in_frame!r} in the live transform tree",
        parameter="frame_id",
        supported=sorted(edges),
    )


def _require_calibrated(image: CameraImage) -> tuple[list[float], list[float], Pose]:
    if (
        image.calibration == "uncalibrated"
        or image.focal_px is None
        or image.principal_px is None
        or image.camera_pose is None
    ):
        raise RobotError(
            "uncalibrated_sensor",
            "camera is uncalibrated (no measured intrinsics or pose); calibrate it before projecting or unprojecting",
        )
    return image.focal_px, image.principal_px, image.camera_pose


def project(
    point_m: Sequence[float],
    image: CameraImage,
    *,
    transforms: Sequence[FrameTransform] = (),
    frame_id: str = "world",
) -> tuple[float, float, float]:
    """Project a 3D point into pixel (u, v) and optical depth_m; refuses uncalibrated cameras."""
    focal, principal, cam_pose = _require_calibrated(image)
    pt = list(point_m)
    if frame_id != cam_pose.frame_id:
        tf, cal = resolve_transform(transforms, frame_id, cam_pose.frame_id)
        if cal == "uncalibrated":
            raise RobotError(
                "uncalibrated_sensor", f"transform from {frame_id!r} to {cam_pose.frame_id!r} is uncalibrated"
            )
        pt, _ = compose_tf(tf.position_m, tf.orientation_xyzw, pt, [0.0, 0.0, 0.0, 1.0])

    rot = quat_to_mat(cam_pose.orientation_xyzw)
    offset = [p - c for p, c in zip(pt, cam_pose.position_m, strict=True)]
    seen = [sum(rot[row][axis] * offset[row] for row in range(3)) for axis in range(3)]
    if seen[2] <= 1e-9:
        raise RobotError("invalid_request", f"point lies behind the camera optical plane (depth={seen[2]:.4f} m)")
    u = focal[0] * seen[0] / seen[2] + principal[0]
    v = focal[1] * seen[1] / seen[2] + principal[1]
    return u, v, seen[2]


def camera_ray(
    pixel_uv: Sequence[float],
    image: CameraImage,
    *,
    transforms: Sequence[FrameTransform] = (),
    out_frame: str | None = None,
) -> tuple[list[float], list[float]]:
    """Return `(origin_m, ray_dir)` in `out_frame` (default: camera pose frame) for pixel `(u, v)`."""
    focal, principal, cam_pose = _require_calibrated(image)
    u, v = float(pixel_uv[0]), float(pixel_uv[1])
    ray_cam = [(u - principal[0]) / focal[0], (v - principal[1]) / focal[1], 1.0]
    target_frame = out_frame or cam_pose.frame_id
    origin, cam_q = list(cam_pose.position_m), list(cam_pose.orientation_xyzw)
    if target_frame != cam_pose.frame_id:
        tf, cal = resolve_transform(transforms, cam_pose.frame_id, target_frame)
        if cal == "uncalibrated":
            raise RobotError(
                "uncalibrated_sensor", f"transform from {cam_pose.frame_id!r} to {target_frame!r} is uncalibrated"
            )
        origin, cam_q = compose_tf(tf.position_m, tf.orientation_xyzw, origin, cam_q)
    return origin, rotate_vec(cam_q, ray_cam)


def unproject(
    pixel_uv: Sequence[float],
    image: CameraImage,
    *,
    depth_m: float | None = None,
    plane_z: float | None = None,
    transforms: Sequence[FrameTransform] = (),
    out_frame: str | None = None,
) -> list[float]:
    """Unproject pixel (u, v) to 3D using either optical depth_m or horizontal plane z=plane_z."""
    if depth_m is not None and plane_z is not None:
        raise RobotError("invalid_request", "give exactly one of depth_m or plane_z")
    if depth_m is not None:
        if depth_m <= 0:
            raise RobotError("invalid_request", f"depth_m must be positive, got {depth_m:g}")
        origin, ray_out = camera_ray(pixel_uv, image, transforms=transforms, out_frame=out_frame)
        return [o + depth_m * d for o, d in zip(origin, ray_out, strict=True)]
    if plane_z is not None:
        origin, ray_out = camera_ray(pixel_uv, image, transforms=transforms, out_frame=out_frame)
        if abs(ray_out[2]) < 1e-9:
            raise RobotError("invalid_request", "camera ray is parallel to the horizontal plane")
        scale = (plane_z - origin[2]) / ray_out[2]
        if scale <= 0:
            raise RobotError("invalid_request", f"ray does not intersect plane z={plane_z:g} in front of the camera")
        return [o + scale * d for o, d in zip(origin, ray_out, strict=True)]
    raise RobotError("invalid_request", "give exactly one of depth_m or plane_z")


# --------------------------------------------------------------------------
# Boundary-validated per-robot disk calibration
# --------------------------------------------------------------------------


def load_calibration(robot_id: str, path: Path | None = None) -> tuple[RobotCalibration | None, str | None]:
    """Read and validate a RobotCalibration JSON file once at backend startup."""
    explicit = path is not None
    target = path if path is not None else default_home() / "calibration" / f"{robot_id}.json"
    try:
        raw = target.read_bytes()
    except FileNotFoundError:
        if explicit:
            raise StartupError(f"calibration file not found: {target}") from None
        return None, None
    except OSError as error:
        raise StartupError(f"cannot read calibration file {target}: {error.strerror}") from None
    try:
        calibration = RobotCalibration.model_validate_json(raw)
    except ValidationError as error:
        first = error.errors()[0]
        field = ".".join(str(part) for part in first["loc"]) or "document"
        raise StartupError(f"invalid calibration file {target} ({field}: {first['msg']})") from None
    return calibration, hashlib.sha256(raw).hexdigest()[:12]


# --------------------------------------------------------------------------
# Concrete ModelKinematics(mj_model)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _ModelTarget:
    is_site: bool
    id: int


@dataclass(frozen=True)
class _CameraMount:
    name: str
    camera_id: int
    parent_body_id: int


@dataclass(frozen=True)
class KinematicsSnapshot:
    transforms: list[FrameTransform]
    tool_pose: tuple[list[float], list[float]] | None = None


class ModelKinematics:
    """Thread-safe forward kinematics, live frame-tree emission, and damped least-squares Jacobian IK."""

    def __init__(
        self,
        mj_model: Any,
        *,
        joint_names: Sequence[str],
        tool_frame: str | None = None,
        camera_names: Sequence[str] = (),
        camera_ids: Mapping[str, int] | None = None,
        calibration: CalibrationStatus = "sim_exact",
        camera_overrides: Mapping[str, CameraCalibration] | None = None,
    ) -> None:
        import mujoco
        import numpy as np

        self._lock = threading.Lock()
        self._optical = np.diag([1.0, -1.0, -1.0])
        self._model = mj_model
        self._data = mujoco.MjData(mj_model)
        self._calibration: CalibrationStatus = calibration
        self._camera_overrides = dict(camera_overrides or {})
        self.joint_names = tuple(joint_names)
        self._joint_ids = {name: mj_model.joint(name).id for name in self.joint_names}
        self._qpos_adr = {name: int(mj_model.jnt_qposadr[jid]) for name, jid in self._joint_ids.items()}
        self._dof_adr = {name: int(mj_model.jnt_dofadr[jid]) for name, jid in self._joint_ids.items()}
        self._limits = {
            name: (float(mj_model.jnt_range[jid, 0]), float(mj_model.jnt_range[jid, 1]))
            for name, jid in self._joint_ids.items()
        }

        self.tool_frame = tool_frame
        self._tool: _ModelTarget | None = None
        if tool_frame is not None:
            try:
                self._tool = self._lookup_target(tool_frame)
            except ValueError as error:
                raise StartupError(str(error)) from None

        self._base_body_ids: set[int] = set()
        for jid in self._joint_ids.values():
            self._base_body_ids.add(int(mj_model.jnt_bodyid[jid]))
        if self._tool is not None:
            self._base_body_ids.add(
                int(mj_model.site_bodyid[self._tool.id]) if self._tool.is_site else self._tool.id
            )
        for ov in self._camera_overrides.values():
            bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, ov.parent_frame)
            if bid >= 0:
                self._base_body_ids.add(int(bid))

        resolved_ids: dict[str, int] = {}
        if camera_ids is not None:
            resolved_ids = {name: int(cid) for name, cid in camera_ids.items() if int(cid) >= 0}
        else:
            for cname in camera_names:
                cid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, cname)
                if cid >= 0:
                    resolved_ids[cname] = int(cid)
        self._cameras: list[_CameraMount] = []
        self._body_chain: list[int] = []
        self.set_cameras(resolved_ids)

    def set_cameras(self, camera_ids: Mapping[str, int]) -> None:
        """Update tracked `(camera_name -> cam_id)` mounts and recompute the published parent body chain."""
        with self._lock:
            mj_model = self._model
            body_ids = set(self._base_body_ids)
            mounts: list[_CameraMount] = []
            for cname, cid in camera_ids.items():
                if 0 <= int(cid) < mj_model.ncam:
                    parent_bid = int(mj_model.cam_bodyid[int(cid)])
                    mounts.append(_CameraMount(cname, int(cid), parent_bid))
                    body_ids.add(parent_bid)
            chain: set[int] = set()
            for bid in body_ids:
                cur = bid
                while cur > 0:
                    chain.add(cur)
                    cur = int(mj_model.body_parentid[cur])
            self._cameras = mounts
            self._body_chain = sorted(chain)

    def _lookup_target(self, frame: str) -> _ModelTarget:
        import mujoco

        sid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, frame)
        if sid >= 0:
            return _ModelTarget(is_site=True, id=int(sid))
        bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, frame)
        if bid >= 0:
            return _ModelTarget(is_site=False, id=int(bid))
        raise ValueError(f"model has no site or body named {frame!r}")

    def _resolve_target(self, frame: str | None) -> _ModelTarget:
        if frame is None or frame == self.tool_frame:
            if self._tool is None:
                raise ValueError("ModelKinematics has no tool_frame configured")
            return self._tool
        return self._lookup_target(frame)

    def _set_qpos_locked(self, qpos_by_name: Mapping[str, float], *, update_cameras: bool = False) -> None:
        import mujoco

        self._data.qpos[:] = 0.0
        for name, value in qpos_by_name.items():
            adr = self._qpos_adr.get(name)
            if adr is not None:
                self._data.qpos[adr] = float(value)
        mujoco.mj_kinematics(self._model, self._data)
        mujoco.mj_comPos(self._model, self._data)
        if update_cameras:
            mujoco.mj_camlight(self._model, self._data)

    def _mat_to_xyzw(self, mat3x3: Any) -> list[float]:
        import mujoco
        import numpy as np

        wxyz = np.zeros(4)
        mujoco.mju_mat2Quat(wxyz, np.asarray(mat3x3, dtype=float).reshape(9))
        return [float(wxyz[1]), float(wxyz[2]), float(wxyz[3]), float(wxyz[0])]

    def _body_world_pose_locked(self, bid: int) -> tuple[list[float], list[float]]:
        if bid == 0:
            return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]
        pos = self._data.xpos[bid].tolist()
        xyzw = self._mat_to_xyzw(self._data.xmat[bid].reshape(3, 3))
        return pos, xyzw

    def _target_world_pose_locked(self, target: _ModelTarget) -> tuple[list[float], list[float]]:
        if target.is_site:
            return (
                self._data.site_xpos[target.id].tolist(),
                self._mat_to_xyzw(self._data.site_xmat[target.id].reshape(3, 3)),
            )
        return self._body_world_pose_locked(target.id)

    def snapshot(self, qpos_by_name: Mapping[str, float]) -> KinematicsSnapshot:
        """Compute live FrameTransforms and (when configured) world tool pose in one FK pass."""
        with self._lock:
            need_cams = self._calibration == "sim_exact" and bool(self._cameras)
            self._set_qpos_locked(qpos_by_name, update_cameras=need_cams)
            model, data = self._model, self._data
            transforms: list[FrameTransform] = []

            for bid in self._body_chain:
                child_name = model.body(bid).name
                if not child_name:
                    continue
                parent_bid = int(model.body_parentid[bid])
                parent_name = "world" if parent_bid == 0 else model.body(parent_bid).name
                p_pos, p_q = self._body_world_pose_locked(parent_bid)
                c_pos, c_q = self._body_world_pose_locked(bid)
                rel_pos, rel_q = compose_tf(*invert_tf(p_pos, p_q), c_pos, c_q)
                transforms.append(
                    FrameTransform(
                        parent=parent_name,
                        child=child_name,
                        position_m=rel_pos,
                        orientation_xyzw=rel_q,
                        calibration=self._calibration,
                    )
                )

            if self._tool is not None and self._tool.is_site and self.tool_frame is not None:
                parent_bid = int(model.site_bodyid[self._tool.id])
                parent_name = "world" if parent_bid == 0 else model.body(parent_bid).name
                p_pos, p_q = self._body_world_pose_locked(parent_bid)
                s_pos = data.site_xpos[self._tool.id].tolist()
                s_q = self._mat_to_xyzw(data.site_xmat[self._tool.id].reshape(3, 3))
                rel_pos, rel_q = compose_tf(*invert_tf(p_pos, p_q), s_pos, s_q)
                transforms.append(
                    FrameTransform(
                        parent=parent_name,
                        child=self.tool_frame,
                        position_m=rel_pos,
                        orientation_xyzw=rel_q,
                        calibration=self._calibration,
                    )
                )

            emitted_cams: set[str] = set()
            for cname, ov in self._camera_overrides.items():
                emitted_cams.add(cname)
                transforms.append(
                    FrameTransform(
                        parent=ov.parent_frame,
                        child=cname,
                        position_m=list(ov.position_m),
                        orientation_xyzw=_normalize_quat(ov.orientation_xyzw),
                        calibration="calibrated",
                    )
                )

            if need_cams:
                for mount in self._cameras:
                    if mount.name in emitted_cams:
                        continue
                    parent_name = "world" if mount.parent_body_id == 0 else model.body(mount.parent_body_id).name
                    p_pos, p_q = self._body_world_pose_locked(mount.parent_body_id)
                    c_pos = data.cam_xpos[mount.camera_id].tolist()
                    c_q = self._mat_to_xyzw(data.cam_xmat[mount.camera_id].reshape(3, 3) @ self._optical)
                    rel_pos, rel_q = compose_tf(*invert_tf(p_pos, p_q), c_pos, c_q)
                    transforms.append(
                        FrameTransform(
                            parent=parent_name,
                            child=mount.name,
                            position_m=rel_pos,
                            orientation_xyzw=rel_q,
                            calibration="sim_exact",
                        )
                    )

            tool_pose = self._target_world_pose_locked(self._tool) if self._tool is not None else None
            return KinematicsSnapshot(transforms=transforms, tool_pose=tool_pose)

    def forward(self, qpos_by_name: Mapping[str, float]) -> list[FrameTransform]:
        """Compute directed parent -> child FrameTransforms from joint angles without stepping physics."""
        return self.snapshot(qpos_by_name).transforms

    def tool_pose(self, qpos_by_name: Mapping[str, float], frame: str | None = None) -> tuple[list[float], list[float]]:
        """World-frame (position_m, orientation_xyzw) of the tool site/body."""
        with self._lock:
            self._set_qpos_locked(qpos_by_name, update_cameras=False)
            return self._target_world_pose_locked(self._resolve_target(frame))

    def ik_step(
        self,
        qpos_by_name: Mapping[str, float],
        target_pos: Sequence[float],
        target_quat_xyzw: Sequence[float] | None = None,
        *,
        frame: str | None = None,
        joint_names: Sequence[str] | None = None,
        joint_limits: Mapping[str, tuple[float, float]] | None = None,
        damping: float = 0.02,
        max_iters: int = 25,
        pos_weight: float = 1.0,
        rot_weight: float = 0.4,
        step_limit: float = 0.25,
    ) -> dict[str, float]:
        """Damped least-squares Jacobian IK respecting joint limits."""
        import mujoco
        import numpy as np

        with self._lock:
            model, data = self._model, self._data
            target = self._resolve_target(frame)
            is_site, obj_id = target.is_site, target.id

            solve_joints = tuple(joint_names) if joint_names is not None else self.joint_names
            q_adrs = [self._qpos_adr[name] for name in solve_joints]
            d_adrs = [self._dof_adr[name] for name in solve_joints]
            limits = [
                joint_limits[name] if joint_limits and name in joint_limits else self._limits[name]
                for name in solve_joints
            ]

            self._set_qpos_locked(qpos_by_name, update_cameras=False)
            t_pos = np.asarray(target_pos, dtype=float)
            t_rot = np.asarray(quat_to_mat(target_quat_xyzw), dtype=float) if target_quat_xyzw is not None else None
            jacp = np.zeros((3, model.nv))
            jacr = np.zeros((3, model.nv))
            q_err_wxyz = np.zeros(4)
            rot_err = np.zeros(3)

            for _ in range(max_iters):
                if is_site:
                    cur_pos = data.site_xpos[obj_id]
                    cur_rot = data.site_xmat[obj_id].reshape(3, 3)
                    mujoco.mj_jacSite(model, data, jacp, jacr, obj_id)
                else:
                    cur_pos = data.xpos[obj_id]
                    cur_rot = data.xmat[obj_id].reshape(3, 3)
                    mujoco.mj_jacBody(model, data, jacp, jacr, obj_id)

                e_pos = t_pos - cur_pos
                if t_rot is not None:
                    mujoco.mju_mat2Quat(q_err_wxyz, (t_rot @ cur_rot.T).reshape(9))
                    mujoco.mju_quat2Vel(rot_err, q_err_wxyz, 1.0)
                    if float(np.linalg.norm(e_pos)) < 1e-4 and float(np.linalg.norm(rot_err)) < 1e-3:
                        break
                    err = np.concatenate([pos_weight * e_pos, rot_weight * rot_err])
                    jac = np.vstack([pos_weight * jacp[:, d_adrs], rot_weight * jacr[:, d_adrs]])
                else:
                    if float(np.linalg.norm(e_pos)) < 1e-4:
                        break
                    err = pos_weight * e_pos
                    jac = pos_weight * jacp[:, d_adrs]

                lhs = jac @ jac.T + (damping * damping) * np.eye(len(err))
                dq = jac.T @ np.linalg.solve(lhs, err)
                max_step = float(np.max(np.abs(dq))) if len(dq) else 0.0
                if max_step > step_limit:
                    dq *= step_limit / max_step

                for idx, (q_adr, (low, high)) in enumerate(zip(q_adrs, limits, strict=True)):
                    data.qpos[q_adr] = float(np.clip(data.qpos[q_adr] + dq[idx], low, high))
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)

            return {name: float(data.qpos[adr]) for name, adr in zip(solve_joints, q_adrs, strict=True)}
