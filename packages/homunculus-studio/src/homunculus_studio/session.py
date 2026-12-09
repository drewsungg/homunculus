"""Studio session orchestration, local/remote `homunculus` drivers, and atomic checkpoint DAG.

Invariants owned here:
  - Every committed movement executes through the real `homunculus` `Runtime` (local hosted
    backend/rig/movement file) or `RobotClient` (remote attached service). Studio never emulates
    controllers or guesses CLI syntax.
  - All resources (Journal, Backend, Service, RobotClient, sessions) have scoped lifetimes
    managed by `ExitStack` via `with StudioSession(...)`.
  - Every checkpoint node and snapshot blob is written atomically (`tmp` -> `replace`).
"""

from __future__ import annotations

import base64
import datetime
import importlib
import importlib.util
import io
import itertools
import json
import secrets
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, Self

import numpy as np
from PIL import Image

from homunculus import rigs
from homunculus.cameras import dumps_camera_rig_toml, save_camera_rig
from homunculus.client import RobotClient, Target, TargetStore, default_home
from homunculus.journal import Journal
from homunculus.kinematics import camera_ray, unproject
from homunculus.models import (
    TERMINAL_GOAL_STATES,
    Action,
    Authority,
    CameraImage,
    Goal,
    GoalSubmit,
    ManagementRequest,
    Observation,
    Operation,
    RobotDescription,
    RobotError,
    ServiceLimits,
    SessionOpen,
)
from homunculus.runtime import Backend, Principal, Runtime, StartupError, SystemClock
from homunculus.server import Service, load_backends, open_attached_cameras
from homunculus.studio_host import (
    ManualClock,
    PreviewResult,
    SceneArranger,
    StudioCapabilities,
    StudioHost,
    TaskHooks,
)

from .arrange import set_body_poses
from .cli_export import (
    action_to_cli,
    export_dataset,
    export_oracle_cli,
    management_to_cli,
    observe_to_cli,
    write_atomic_text,
)
from .scene_pack import ScenePack, build_scene_pack

FRAME_STREAM_PERIOD_S = 0.04  # 25 Hz browser pose stream
STEPPED_PERIOD_S = 0.01  # 100 Hz control tick cadence matching MujocoBackend.PERIOD_S


@dataclass(frozen=True)
class LocalLaunch:
    """Configuration for hosting a `homunculus` backend directly inside Studio."""

    rig: str | None = None
    scene: Path | None = None
    cameras: Path | None = None
    mount: str | None = None
    mount_pos: list[float] | None = None
    mount_quat: list[float] | None = None
    backend: str | None = None
    backend_args: dict[str, str] = field(default_factory=dict)
    robot_id: str | None = None
    smooth: bool | None = None
    clock_mode: Literal["stepped", "realtime"] = "stepped"
    hooks_spec: str | None = None


@dataclass(frozen=True)
class RemoteAttach:
    """Configuration for attaching Studio to an already-running `homunculus` service."""

    target: str | None = None
    url: str | None = None
    robot_id: str | None = None
    token: str | None = None
    operator_token: str | None = None


@dataclass(frozen=True)
class CachedCapture:
    camera: str
    observation: Observation
    rgb_image: CameraImage
    rgb_bytes: bytes
    depth_bytes: bytes | None = None


@dataclass(frozen=True)
class UnprojectOutcome:
    is_valid: bool
    world_xyz: list[float] | None = None
    depth_m: float | None = None
    hit_geom: str | None = None
    method: Literal["depth", "raycast", "plane_z", "none"] = "none"


def _load_symbol(spec: str) -> Any:
    """Load `module.path:Attr` or `/path/to/file.py:Attr`."""
    left, sep, attr = spec.partition(":")
    if not sep or not left or not attr:
        raise StartupError(f"expected MODULE:ATTR or PATH.py:ATTR, got {spec!r}")
    candidate = Path(left).expanduser()
    if left.endswith(".py") or candidate.is_file():
        resolved = candidate.resolve()
        if not resolved.is_file():
            raise StartupError(f"file not found: {resolved}")
        mod_name = f"_homunculus_studio_user_{secrets.token_hex(4)}"
        file_spec = importlib.util.spec_from_file_location(mod_name, resolved)
        if file_spec is None or file_spec.loader is None:
            raise StartupError(f"cannot import Python module from {resolved}")
        module = importlib.util.module_from_spec(file_spec)
        parent_str = str(resolved.parent)
        if parent_str not in sys.path:
            sys.path.insert(0, parent_str)
        file_spec.loader.exec_module(module)
    else:
        try:
            module = importlib.import_module(left)
        except ImportError as error:
            raise StartupError(f"cannot import {left!r}: {error}") from None
    symbol = getattr(module, attr, None)
    if symbol is None:
        raise StartupError(f"{left!r} has no attribute {attr!r}")
    return symbol


def _load_hooks(spec: str | None) -> TaskHooks | None:
    if spec is None:
        return None
    obj = _load_symbol(spec)
    hooks = obj() if isinstance(obj, type) else obj
    if not isinstance(hooks, TaskHooks):
        raise StartupError(f"hooks {spec!r} must be a TaskHooks subclass or instance")
    return hooks


def _fallback_cameras_state(desc: RobotDescription) -> dict[str, Any]:
    return {
        "cameras": [
            {"name": s.id, "role": "robot" if s.kind == "camera" else "spectator"}
            for s in desc.sensors
            if s.kind in ("camera", "spectator_camera")
        ],
        "parent_frames": list(desc.frames),
        "presets": [],
        "free_slots": 0,
    }


class _Driver(Protocol):
    """Narrow runtime seam: local hosted `Runtime` vs. remote `RobotClient`."""

    @property
    def robot_id(self) -> str: ...

    @property
    def capabilities(self) -> StudioCapabilities: ...

    @property
    def scene_pack(self) -> ScenePack | None: ...

    @property
    def hooks(self) -> TaskHooks | None: ...

    def describe(self) -> RobotDescription: ...

    def observe(self, cameras: Sequence[str] = ()) -> tuple[Observation, dict[str, bytes]]: ...

    def execute_goal(
        self,
        action: Action,
        *,
        on_frame: Callable[[float, bytes | None, Observation | None], None],
        cancel_event: threading.Event,
        max_wall_s: float = 120.0,
    ) -> Goal: ...

    def execute_manage(
        self,
        operation: str,
        parameters: dict[str, Any] | None = None,
    ) -> Operation: ...

    def pack_live_frame(self) -> bytes | None: ...

    def preview(
        self,
        *,
        target: str | None = None,
        position_m: Sequence[float] | None = None,
        orientation_xyzw: Sequence[float] | None = None,
        joint_positions: Mapping[str, float] | None = None,
    ) -> tuple[PreviewResult, bytes | None]: ...

    def unproject_pixel(
        self,
        capture: CachedCapture,
        u: float,
        v: float,
        *,
        plane_z: float | None = None,
    ) -> UnprojectOutcome: ...

    def task_snapshots(self) -> tuple[dict[str, Any], dict[str, Any]]: ...

    def cameras_state(self) -> dict[str, Any]: ...

    def check_visibility(
        self, point_world_m: Sequence[float], *, use_preview: bool = False
    ) -> list[dict[str, Any]]: ...

    def export_cameras(self, *, replace: bool = False, out_path: Path) -> dict[str, Any]: ...

    def capture_preview_frame(self, camera: str) -> tuple[CameraImage, bytes] | None: ...

    @property
    def arranger(self) -> SceneArranger | None: ...


def _observation_time_s(obs: Observation) -> float:
    for sample in obs.samples.values():
        return round(int(sample.capture_time_ns) / 1e9, 4)
    return 0.0


def _depth_npy_to_png_b64(depth_bytes: bytes) -> str | None:
    """Render metric float32 `.npy` depth into a compact false-color PNG preview for Studio PiP."""
    try:
        arr = np.load(io.BytesIO(depth_bytes), allow_pickle=False)
    except Exception:
        return None
    if arr.ndim != 2 or arr.size == 0:
        return None
    valid = np.isfinite(arr) & (arr > 0.0)
    rgb = np.zeros((*arr.shape, 3), dtype=np.uint8)
    if np.any(valid):
        lo = float(np.percentile(arr[valid], 2))
        hi = float(np.percentile(arr[valid], 98))
        span = max(hi - lo, 1e-3)
        # Near = warm cyan/yellow, Far = deep blue; invalid/blind-zone = dark charcoal.
        t = np.clip((arr - lo) / span, 0.0, 1.0)
        r = np.where(valid, (1.0 - t) * 235.0 + 15.0, 18.0)
        g = np.where(valid, np.sin(t * np.pi) * 210.0 + (1.0 - t) * 45.0, 22.0)
        b = np.where(valid, t * 220.0 + 35.0, 32.0)
        rgb[:, :, 0] = np.clip(r, 0, 255).astype(np.uint8)
        rgb[:, :, 1] = np.clip(g, 0, 255).astype(np.uint8)
        rgb[:, :, 2] = np.clip(b, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _unproject_from_depth_or_plane(
    capture: CachedCapture,
    u: float,
    v: float,
    *,
    plane_z: float | None,
) -> UnprojectOutcome:
    if capture.depth_bytes is not None:
        depth = np.load(io.BytesIO(capture.depth_bytes), allow_pickle=False)
        h, w = depth.shape[:2]
        ui = int(np.clip(round(u), 0, w - 1))
        vi = int(np.clip(round(v), 0, h - 1))
        patch = depth[max(0, vi - 2) : min(h, vi + 3), max(0, ui - 2) : min(w, ui + 3)]
        valid = patch[np.isfinite(patch) & (patch > 0.02) & (patch < 20.0)]
        if valid.size == 0:
            return UnprojectOutcome(is_valid=False, method="depth")
        z = float(np.median(valid))
        pt = unproject(
            (u, v),
            capture.rgb_image,
            depth_m=z,
            transforms=capture.observation.transforms,
            out_frame="world",
        )
        return UnprojectOutcome(
            is_valid=True,
            world_xyz=[round(float(c), 4) for c in pt],
            depth_m=round(z, 4),
            method="depth",
        )
    if plane_z is not None:
        try:
            pt = unproject(
                (u, v),
                capture.rgb_image,
                plane_z=plane_z,
                transforms=capture.observation.transforms,
                out_frame="world",
            )
        except RobotError:
            return UnprojectOutcome(is_valid=False, method="plane_z")
        return UnprojectOutcome(
            is_valid=True,
            world_xyz=[round(float(c), 4) for c in pt],
            method="plane_z",
        )
    return UnprojectOutcome(is_valid=False, method="none")


class _LocalDriver:
    """Fully initialized local `homunculus` `Runtime` driver (lifetime owned by `_open_local_driver`)."""

    def __init__(
        self,
        *,
        robot_id: str,
        backend: Backend,
        runtime: Runtime,
        client: Principal,
        operator: Principal,
        session_id: str,
        session_context_id: str,
        manual_clock: ManualClock | None,
        scene_pack: ScenePack | None,
        scratch_data: Any,
        hooks: TaskHooks | None,
        capabilities: StudioCapabilities,
        req_ids: itertools.count[int],
    ) -> None:
        self._robot_id = robot_id
        self._backend = backend
        self._runtime = runtime
        self._client = client
        self._operator = operator
        self._session_id = session_id
        self._session_context_id = session_context_id
        self._manual_clock = manual_clock
        self._scene_pack = scene_pack
        self._scratch_data = scratch_data
        self._scratch_lock = threading.Lock()
        self._hooks = hooks
        self._capabilities = capabilities
        self._req_ids = req_ids

    @property
    def robot_id(self) -> str:
        return self._robot_id

    @property
    def capabilities(self) -> StudioCapabilities:
        return self._capabilities

    @property
    def scene_pack(self) -> ScenePack | None:
        return self._scene_pack

    @property
    def hooks(self) -> TaskHooks | None:
        return self._hooks

    def _next_req(self, prefix: str) -> str:
        return f"studio-{prefix}-{next(self._req_ids)}"

    def _ensure_session(self) -> tuple[Runtime, str, str]:
        rt = self._runtime
        desc = rt.describe()
        if not desc.session.held or not self._session_id or desc.context_id != self._session_context_id:
            session = rt.open_session(
                self._client,
                SessionOpen(request_id=self._next_req("sess"), context_id=desc.context_id, lifetime_wall_s=3600.0),
            )
            self._session_id = session.session_id
            self._session_context_id = desc.context_id
        return rt, self._session_id, desc.context_id

    def describe(self) -> RobotDescription:
        return self._runtime.describe()

    def observe(self, cameras: Sequence[str] = ()) -> tuple[Observation, dict[str, bytes]]:
        obs = self._runtime.observe(list(cameras))
        images = {img.handle: self._runtime.image(img.handle)[1] for img in obs.images}
        return obs, images

    def pack_live_frame(self) -> bytes | None:
        if self._scene_pack is None or not isinstance(self._backend, StudioHost):
            return None
        with self._scratch_lock:
            self._backend.studio_copy_frame(self._scratch_data)
            return self._scene_pack.pack_frame_bytes(self._scratch_data)

    def preview(
        self,
        *,
        target: str | None = None,
        position_m: Sequence[float] | None = None,
        orientation_xyzw: Sequence[float] | None = None,
        joint_positions: Mapping[str, float] | None = None,
    ) -> tuple[PreviewResult, bytes | None]:
        if self._scene_pack is None or not isinstance(self._backend, StudioHost):
            raise RobotError("unsupported_operation", "this backend does not provide kinematic preview")
        with self._scratch_lock:
            result = self._backend.studio_preview(
                self._scratch_data,
                target=target,
                position_m=position_m,
                orientation_xyzw=orientation_xyzw,
                joint_positions=joint_positions,
            )
            return result, self._scene_pack.pack_frame_bytes(self._scratch_data)

    def execute_goal(
        self,
        action: Action,
        *,
        on_frame: Callable[[float, bytes | None, Observation | None], None],
        cancel_event: threading.Event,
        max_wall_s: float = 120.0,
    ) -> Goal:
        rt, session_id, context_id = self._ensure_session()
        submitted = rt.submit_goal(
            self._client,
            GoalSubmit(
                request_id=self._next_req("goal"),
                session_id=session_id,
                context_id=context_id,
                action=action,
                max_wall_s=max_wall_s,
            ),
        )
        goal_id = submitted.goal_id
        cancelled = False
        last_push = 0.0
        deadline = time.monotonic() + max_wall_s

        if self._manual_clock is not None:
            dt = rt.period_s or STEPPED_PERIOD_S
            while True:
                if cancel_event.is_set() and not cancelled:
                    cancelled = True
                    rt.cancel_goal(
                        self._client,
                        goal_id,
                        Authority(session_id=session_id, context_id=context_id),
                    )
                self._manual_clock.advance(dt)
                rt.tick()
                goal = rt.goal(goal_id)
                now = time.monotonic()
                if now - last_push >= FRAME_STREAM_PERIOD_S:
                    last_push = now
                    obs = rt.observe()
                    on_frame(_observation_time_s(obs), self.pack_live_frame(), obs)
                if goal.state in TERMINAL_GOAL_STATES:
                    # Run brief settle ticks so resources confirm standstill before snapshot.
                    for _ in range(3):
                        self._manual_clock.advance(dt)
                        rt.tick()
                    obs = rt.observe()
                    on_frame(_observation_time_s(obs), self.pack_live_frame(), obs)
                    return goal
                if now >= deadline:
                    rt.cancel_goal(
                        self._client,
                        goal_id,
                        Authority(session_id=session_id, context_id=context_id),
                    )
                    for _ in range(20):
                        self._manual_clock.advance(dt)
                        rt.tick()
                        if rt.goal(goal_id).state in TERMINAL_GOAL_STATES:
                            break
                    return rt.goal(goal_id)

        # Realtime backend: wait on bounded steps without spin-looping.
        while True:
            if cancel_event.is_set() and not cancelled:
                cancelled = True
                rt.cancel_goal(
                    self._client,
                    goal_id,
                    Authority(session_id=session_id, context_id=context_id),
                )
            goal = rt.goal(goal_id)
            obs = rt.observe()
            on_frame(_observation_time_s(obs), self.pack_live_frame(), obs)
            if goal.state in TERMINAL_GOAL_STATES:
                return goal
            if time.monotonic() >= deadline:
                return goal
            cancel_event.wait(FRAME_STREAM_PERIOD_S)

    def execute_manage(
        self,
        operation: str,
        parameters: dict[str, Any] | None = None,
    ) -> Operation:
        rt = self._runtime
        desc = rt.describe()
        op = rt.manage(
            self._operator,
            ManagementRequest(
                request_id=self._next_req("mgmt"),
                context_id=desc.context_id,
                operation=operation,
                parameters=parameters or {},
            ),
        )
        if self._manual_clock is not None:
            dt = rt.period_s or STEPPED_PERIOD_S
            for _ in range(200):
                rt.tick()
                op = rt.operation(op.operation_id)
                if op.state in ("succeeded", "failed", "interrupted"):
                    break
                self._manual_clock.advance(dt)
            return op
        return rt.operation(op.operation_id, after_state="running", wait_s=30.0)

    def unproject_pixel(
        self,
        capture: CachedCapture,
        u: float,
        v: float,
        *,
        plane_z: float | None = None,
    ) -> UnprojectOutcome:
        if capture.depth_bytes is not None:
            return _unproject_from_depth_or_plane(capture, u, v, plane_z=plane_z)
        if isinstance(self._backend, StudioHost) and capture.rgb_image.calibration != "uncalibrated":
            import mujoco

            origin, ray_dir = camera_ray(
                (u, v),
                capture.rgb_image,
                transforms=capture.observation.transforms,
                out_frame="world",
            )
            direction = np.asarray(ray_dir, dtype=np.float64)
            direction /= max(float(np.linalg.norm(direction)), 1e-12)
            pnt = np.asarray(origin, dtype=np.float64)
            model = self._backend.studio_model()
            geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
            geomid = np.array([-1], dtype=np.int32)
            with self._scratch_lock:
                self._backend.studio_copy_frame(self._scratch_data)
                dist = float(mujoco.mj_ray(model, self._scratch_data, pnt, direction, geomgroup, 1, -1, geomid))
            if dist > 0.0:
                hit = pnt + dist * direction
                gname = (
                    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geomid[0]))
                    if int(geomid[0]) >= 0
                    else None
                )
                return UnprojectOutcome(
                    is_valid=True,
                    world_xyz=[round(float(c), 4) for c in hit],
                    depth_m=round(dist, 4),
                    hit_geom=gname,
                    method="raycast",
                )
        return _unproject_from_depth_or_plane(capture, u, v, plane_z=plane_z if plane_z is not None else 0.0)

    def task_snapshots(self) -> tuple[dict[str, Any], dict[str, Any]]:
        if self._hooks is None or not isinstance(self._backend, StudioHost):
            return {}, {}
        model = self._backend.studio_model()
        with self._scratch_lock:
            self._backend.studio_copy_frame(self._scratch_data)
            return self._hooks.telemetry(model, self._scratch_data), self._hooks.grade_preview(
                model, self._scratch_data
            )

    def cameras_state(self) -> dict[str, Any]:
        if isinstance(self._backend, StudioHost):
            return self._backend.studio_cameras()
        return _fallback_cameras_state(self._runtime.describe())

    def check_visibility(self, point_world_m: Sequence[float], *, use_preview: bool = False) -> list[dict[str, Any]]:
        if not isinstance(self._backend, StudioHost):
            return []
        if use_preview:
            with self._scratch_lock:
                return self._backend.studio_check_visibility(point_world_m, preview_data=self._scratch_data)
        return self._backend.studio_check_visibility(point_world_m)

    def export_cameras(self, *, replace: bool = False, out_path: Path) -> dict[str, Any]:
        if not isinstance(self._backend, StudioHost):
            raise RobotError("unsupported_operation", "this backend does not support exporting cameras.toml")
        rig = self._backend.studio_camera_rig(replace=replace)
        header = (
            f"Exported from homunculus studio for {self._robot_id!r} — "
            "pass with `--cameras` to MuJoCo, Studio, custom forks, or real robots"
        )
        saved = save_camera_rig(rig, out_path, header_comment=header)
        return {
            "path": str(saved),
            "toml_text": dumps_camera_rig_toml(rig, header_comment=header),
            "camera_count": len(rig.cameras),
            "replace": rig.replace,
        }

    def capture_preview_frame(self, camera: str) -> tuple[CameraImage, bytes] | None:
        frame = self._runtime.video_frame(camera)
        return frame.image, frame.data

    @property
    def arranger(self) -> SceneArranger | None:
        return self._backend if isinstance(self._backend, SceneArranger) else None


@contextmanager
def _open_local_driver(spec: LocalLaunch, studio_home: Path, cache_dir: Path) -> Iterator[_LocalDriver]:
    hooks = _load_hooks(spec.hooks_spec)
    req_ids = itertools.count(1)
    client = Principal("studio")
    operator = Principal("studio-op", operator=True)
    with ExitStack() as resources:
        clock_mode: Literal["stepped", "realtime"] = spec.clock_mode
        manual_clock: ManualClock | None = None
        if spec.backend is not None:
            b_args = dict(spec.backend_args)
            if spec.backend == "mujoco" and spec.cameras is not None and "cameras" not in b_args:
                b_args["cameras"] = str(spec.cameras)
            backends = load_backends(spec.backend, b_args)
            for b in backends.values():
                resources.enter_context(b)
            if spec.robot_id is not None:
                if spec.robot_id not in backends:
                    raise StartupError(f"robot_id {spec.robot_id!r} not in {sorted(backends)}")
                rid = spec.robot_id
            else:
                rid = next(iter(backends))
            backend = backends[rid]
            existing_clock = getattr(backend, "clock", None)
            if isinstance(existing_clock, ManualClock):
                manual_clock = existing_clock
                clock = existing_clock
                clock_mode = "stepped"
            else:
                clock = SystemClock()
                clock_mode = "realtime"
            attached_cameras = open_attached_cameras(backend, cameras_path=spec.cameras, stack=resources, clock=clock)
        else:
            from homunculus.backends.mujoco import MujocoBackend

            rig_name = spec.rig or "panda"
            folder = rigs.find(rig_name)
            default_rid = folder.name if ("/" in rig_name or rig_name.startswith(".")) else rig_name.lower()
            rid = spec.robot_id or default_rid
            if clock_mode == "stepped":
                manual_clock = ManualClock()
                clock = manual_clock
            else:
                clock = SystemClock()
            backend = resources.enter_context(
                MujocoBackend(
                    clock,
                    folder,
                    robot_id=rid,
                    smooth=spec.smooth,
                    scene=spec.scene,
                    mount=spec.mount,
                    mount_pos=spec.mount_pos,
                    mount_quat=spec.mount_quat,
                    cameras=spec.cameras,
                    clock_mode=clock_mode,
                    authoring=True,
                    hooks=hooks,
                )
            )
            attached_cameras = None

        boot_id = "studio-" + secrets.token_hex(6)
        studio_home.mkdir(parents=True, exist_ok=True)
        journal = resources.enter_context(Journal(studio_home / f"{boot_id}.sqlite", boot_id))
        runtime = Runtime(
            rid, backend, journal, boot_id=boot_id, clock=clock, limits=ServiceLimits(), cameras=attached_cameras
        )

        if manual_clock is None:
            principals = {
                secrets.token_urlsafe(16): client,
                secrets.token_urlsafe(16): operator,
            }
            resources.enter_context(Service({rid: runtime}, principals, boot_id, ServiceLimits()))
        else:
            runtime.tick()
            journal.flush()

        desc = runtime.describe()
        session = runtime.open_session(
            client,
            SessionOpen(request_id=f"studio-sess-{next(req_ids)}", context_id=desc.context_id, lifetime_wall_s=3600.0),
        )

        has_scene = isinstance(backend, StudioHost)
        scene_pack: ScenePack | None = None
        scratch_data: Any = None
        if has_scene:
            import mujoco

            model = backend.studio_model()
            scene_pack = build_scene_pack(model, backend.studio_scene_sha256(), cache_dir)
            scratch_data = mujoco.MjData(model)

        ops = set(desc.management)
        capabilities = StudioCapabilities(
            has_3d_scene=has_scene,
            has_preview_ik=has_scene,
            has_checkpoints={"studio.snapshot", "studio.restore"} <= ops,
            has_grader=bool(hooks and hooks.has_grader),
            has_anchors=bool(hooks and hooks.has_anchors),
            has_perturbations=bool(hooks and hooks.has_perturbations and "studio.apply_perturbation" in ops),
            has_cameras={"studio.set_camera", "studio.remove_camera"} <= ops,
            has_arrange=isinstance(backend, SceneArranger),
            clock_mode=clock_mode,
        )
        yield _LocalDriver(
            robot_id=rid,
            backend=backend,
            runtime=runtime,
            client=client,
            operator=operator,
            session_id=session.session_id,
            session_context_id=desc.context_id,
            manual_clock=manual_clock,
            scene_pack=scene_pack,
            scratch_data=scratch_data,
            hooks=hooks,
            capabilities=capabilities,
            req_ids=req_ids,
        )


class _RemoteDriver:
    """Fully initialized remote `RobotClient` driver (lifetime owned by `_open_remote_driver`)."""

    def __init__(self, *, client: RobotClient, robot_id: str, capabilities: StudioCapabilities) -> None:
        self._client = client
        self._robot_id = robot_id
        self._capabilities = capabilities

    @property
    def robot_id(self) -> str:
        return self._robot_id

    @property
    def capabilities(self) -> StudioCapabilities:
        return self._capabilities

    @property
    def scene_pack(self) -> ScenePack | None:
        return None

    @property
    def hooks(self) -> TaskHooks | None:
        return None

    def describe(self) -> RobotDescription:
        return self._client.describe()

    def observe(self, cameras: Sequence[str] = ()) -> tuple[Observation, dict[str, bytes]]:
        obs = self._client.observe(cameras=list(cameras))
        images = {img.handle: self._client.image(img.handle)[1] for img in obs.images}
        return obs, images

    def pack_live_frame(self) -> bytes | None:
        return None

    def preview(
        self,
        *,
        target: str | None = None,
        position_m: Sequence[float] | None = None,
        orientation_xyzw: Sequence[float] | None = None,
        joint_positions: Mapping[str, float] | None = None,
    ) -> tuple[PreviewResult, bytes | None]:
        raise RobotError("unsupported_operation", "3D kinematic preview is unavailable for remote targets")

    def execute_goal(
        self,
        action: Action,
        *,
        on_frame: Callable[[float, bytes | None, Observation | None], None],
        cancel_event: threading.Event,
        max_wall_s: float = 120.0,
    ) -> Goal:
        goal = self._client.submit_goal(action, max_wall_s=max_wall_s)
        deadline = time.monotonic() + max_wall_s
        cancelled = False
        while True:
            if cancel_event.is_set() and not cancelled:
                cancelled = True
                self._client.cancel_goal(goal.goal_id)
            goal = self._client.goal(goal.goal_id)
            obs = self._client.observe()
            on_frame(_observation_time_s(obs), None, obs)
            if goal.state in TERMINAL_GOAL_STATES or time.monotonic() >= deadline:
                return goal
            cancel_event.wait(0.1)

    def execute_manage(
        self,
        operation: str,
        parameters: dict[str, Any] | None = None,
    ) -> Operation:
        op = self._client.manage(operation, parameters or {})
        return self._client.wait_operation(op.operation_id, timeout_s=30.0)

    def unproject_pixel(
        self,
        capture: CachedCapture,
        u: float,
        v: float,
        *,
        plane_z: float | None = None,
    ) -> UnprojectOutcome:
        return _unproject_from_depth_or_plane(capture, u, v, plane_z=plane_z if plane_z is not None else 0.0)

    def task_snapshots(self) -> tuple[dict[str, Any], dict[str, Any]]:
        return {}, {}

    def cameras_state(self) -> dict[str, Any]:
        return _fallback_cameras_state(self._client.describe())

    def check_visibility(self, point_world_m: Sequence[float], *, use_preview: bool = False) -> list[dict[str, Any]]:
        return []

    def export_cameras(self, *, replace: bool = False, out_path: Path) -> dict[str, Any]:
        raise RobotError("unsupported_operation", "camera config export requires a local Studio backend")

    def capture_preview_frame(self, camera: str) -> tuple[CameraImage, bytes] | None:
        return None

    @property
    def arranger(self) -> SceneArranger | None:
        return None


def _safe_close_remote_session(client: RobotClient) -> None:
    try:
        client.close_session()
    except RobotError:
        # Session may already have expired or been closed by a context reset.
        return


@contextmanager
def _open_remote_driver(spec: RemoteAttach) -> Iterator[_RemoteDriver]:
    with ExitStack() as resources:
        if spec.url is not None:
            if not spec.token:
                raise StartupError("--target URL requires --token (or connect first via `homunculus connect`)")
            if spec.robot_id is None:
                raise StartupError(
                    "--target URL requires --robot-id (or use a saved target name from `homunculus targets`)"
                )
            target = Target(
                name=f"studio:{spec.robot_id}",
                url=spec.url.rstrip("/"),
                robot_id=spec.robot_id,
                token=spec.token,
                operator_token=spec.operator_token,
            )
        else:
            target = TargetStore().get(spec.target)

        client = resources.enter_context(RobotClient(target))
        desc = client.describe()
        client.open_session(lifetime_wall_s=3600.0)
        resources.callback(_safe_close_remote_session, client)
        yield _RemoteDriver(
            client=client,
            robot_id=desc.robot_id,
            capabilities=StudioCapabilities(clock_mode=desc.clock_mode),
        )


class StudioSession:
    """Owns the Studio checkpoint DAG, on-disk session files, observation cache, and driver lifecycle."""

    def __init__(
        self,
        launch: LocalLaunch | RemoteAttach,
        *,
        studio_root: Path | None = None,
        session_id: str | None = None,
    ) -> None:
        self._launch = launch
        self.root = (studio_root or (default_home() / "studio")).expanduser().resolve()
        self.cache_dir = self.root / "cache"
        self.sessions_dir = self.root / "sessions"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._initial_session_id = session_id

        self._stack = ExitStack()
        self._driver_ref: _Driver | None = None
        self.session_meta: dict[str, Any] = {}
        self.session_dir: Path = self.sessions_dir / "pending"
        self.nodes: dict[str, dict[str, Any]] = {}
        self.active_node_id: str = "n_0000"
        self.latest_captures: dict[str, CachedCapture] = {}

    @property
    def _driver(self) -> _Driver:
        if self._driver_ref is None:
            raise RuntimeError("StudioSession must be entered with a `with` block before use")
        return self._driver_ref

    def __enter__(self) -> Self:
        self._stack = self._open(self._initial_session_id)
        return self

    def __exit__(self, *exc: object) -> None:
        self._stack.close()

    def _open(self, session_id: str | None) -> ExitStack:
        """Start the driver and a session on it. The returned stack closes the driver and forgets it."""
        with ExitStack() as resources:
            driver_cm = (
                _open_local_driver(self._launch, self.root / "runtime", self.cache_dir)
                if isinstance(self._launch, LocalLaunch)
                else _open_remote_driver(self._launch)
            )
            self._driver_ref = resources.enter_context(driver_cm)
            resources.callback(setattr, self, "_driver_ref", None)
            self._init_session(session_id)
            return resources.pop_all()

    def reload(self) -> None:
        """Rebuild the world from its files under a new session; earlier sessions stay on disk."""
        self._stack.close()
        self._stack = self._open(None)

    @property
    def capabilities(self) -> StudioCapabilities:
        return self._driver.capabilities

    @property
    def scene_pack(self) -> ScenePack | None:
        return self._driver.scene_pack

    def _init_session(self, session_id: str | None) -> dict[str, Any]:
        sid = session_id
        if sid is None:  # a timestamp to the second; two sessions in one second must not share a folder
            base = f"{self._driver.robot_id}_{datetime.datetime.now(datetime.UTC).strftime('%Y%m%d_%H%M%S')}"
            sid = base
            for n in itertools.count(2):
                if not (self.sessions_dir / sid).exists():
                    break
                sid = f"{base}_{n}"
        self.session_dir = self.sessions_dir / sid
        (self.session_dir / "nodes").mkdir(parents=True, exist_ok=True)
        self.nodes = {}
        self.latest_captures = {}

        pack = self._driver.scene_pack
        self.session_meta = {
            "session_id": sid,
            "robot_id": self._driver.robot_id,
            "scene_sha256": pack.scene_sha256 if pack is not None else None,
            "capabilities": self.capabilities.model_dump(),
        }
        write_atomic_text(self.session_dir / "session.json", json.dumps(self.session_meta, indent=2))
        return self._save_checkpoint(
            parent_id=None,
            edge=None,
            label="root",
            is_playable=True,
            node_id="n_0000",
        )

    def _next_node_id(self) -> str:
        idx = len(self.nodes)
        while f"n_{idx:04d}" in self.nodes:
            idx += 1
        return f"n_{idx:04d}"

    def _save_checkpoint(
        self,
        *,
        parent_id: str | None,
        edge: dict[str, Any] | None,
        label: str,
        is_playable: bool,
        is_precarious_root: bool = False,
        node_id: str | None = None,
    ) -> dict[str, Any]:
        nid = node_id or self._next_node_id()
        nodes_dir = self.session_dir / "nodes"

        if self.capabilities.has_checkpoints:
            op = self._driver.execute_manage("studio.snapshot", {})
            if op.state != "succeeded" or not op.outcome or "snapshot_b64" not in op.outcome:
                raise RobotError("backend_error", f"studio.snapshot failed: {op.error}")
            blob = base64.b64decode(op.outcome["snapshot_b64"])
            bin_path = nodes_dir / f"{nid}.bin"
            bin_tmp = bin_path.with_name(f".{bin_path.name}.tmp")
            bin_tmp.write_bytes(blob)
            bin_tmp.replace(bin_path)

        obs, _ = self._driver.observe()
        telemetry, grade = self._driver.task_snapshots()
        meta: dict[str, Any] = {
            "node_id": nid,
            "parent_id": parent_id,
            "created_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "sim_time_s": _observation_time_s(obs),
            "label": label or nid,
            "is_playable": bool(is_playable),
            "is_precarious_root": bool(is_precarious_root),
            "has_snapshot": self.capabilities.has_checkpoints,
            "edge": edge,
            "samples": {rid: sample.values for rid, sample in obs.samples.items()},
            "telemetry": telemetry,
            "grade_preview": grade,
        }
        write_atomic_text(nodes_dir / f"{nid}.json", json.dumps(meta, separators=(",", ":")))
        self.nodes[nid] = meta
        self.active_node_id = nid
        return meta

    def bootstrap_payload(self) -> dict[str, Any]:
        desc = self._driver.describe()
        obs, _ = self._driver.observe()
        frame = self._driver.pack_live_frame()
        hooks = self._driver.hooks
        return {
            "session": self.session_meta,
            "capabilities": self.capabilities.model_dump(),
            "description": desc.model_dump(),
            "observation": obs.model_dump(),
            "cameras": self._driver.cameras_state(),
            "sim_time_s": _observation_time_s(obs),
            "active_node_id": self.active_node_id,
            "nodes": list(self.nodes.values()),
            "perturbations": [p.model_dump() for p in hooks.perturbations()] if hooks else [],
            "frame_b64": base64.b64encode(frame).decode("ascii") if frame is not None else None,
            "launch": self._launch_summary(),
        }

    def _launch_summary(self) -> dict[str, Any]:
        """What Studio was started with, so the UI can say what is loaded and how to change it."""
        launch = self._launch
        if isinstance(launch, RemoteAttach):
            return {"kind": "remote", "target": launch.url or launch.target}
        return {
            "kind": "local",
            "rig": None if launch.backend else (launch.rig or "panda"),
            "scene": str(launch.scene) if launch.scene else None,
            "hooks": launch.hooks_spec,
            "cameras": str(launch.cameras) if launch.cameras else None,
            "backend": launch.backend,
        }

    def reset_session(self, session_id: str | None = None) -> dict[str, Any]:
        op = self._driver.execute_manage("world.reset", {})
        if op.state != "succeeded":
            raise RobotError("backend_error", f"world.reset failed: {op.error}")
        self._init_session(session_id)
        return self.bootstrap_payload()

    def restore_checkpoint(self, node_id: str) -> dict[str, Any]:
        if not self.capabilities.has_checkpoints:
            raise RobotError("unsupported_operation", "this backend does not support checkpoint restore")
        if node_id not in self.nodes:
            raise KeyError(f"Unknown node_id {node_id!r}")
        bin_path = self.session_dir / "nodes" / f"{node_id}.bin"
        if not bin_path.is_file():
            raise RobotError("invalid_request", f"checkpoint {node_id!r} has no saved binary snapshot")
        snap_b64 = base64.b64encode(bin_path.read_bytes()).decode("ascii")
        op = self._driver.execute_manage("studio.restore", {"snapshot_b64": snap_b64})
        if op.state != "succeeded":
            raise RobotError("backend_error", f"studio.restore failed: {op.error}")
        self.active_node_id = node_id
        obs, _ = self._driver.observe()
        frame = self._driver.pack_live_frame()
        return {
            "node": self.nodes[node_id],
            "observation": obs.model_dump(),
            "frame_b64": base64.b64encode(frame).decode("ascii") if frame is not None else None,
        }

    def relabel_node(self, node_id: str, label: str) -> dict[str, Any]:
        if node_id not in self.nodes:
            raise KeyError(f"Unknown node_id {node_id!r}")
        node = self.nodes[node_id]
        node["label"] = label.strip() or node_id
        write_atomic_text(
            self.session_dir / "nodes" / f"{node_id}.json",
            json.dumps(node, separators=(",", ":")),
        )
        return node

    def preview_kinematics(
        self,
        *,
        target: str | None = None,
        position_m: Sequence[float] | None = None,
        orientation_xyzw: Sequence[float] | None = None,
        joint_positions: Mapping[str, float] | None = None,
        check_point_m: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        result, frame = self._driver.preview(
            target=target,
            position_m=position_m,
            orientation_xyzw=orientation_xyzw,
            joint_positions=joint_positions,
        )
        vis_point = check_point_m
        if vis_point is None:
            if target and target in result.tool_poses:
                vis_point = result.tool_poses[target].position_m
            elif result.tool_poses:
                vis_point = next(iter(result.tool_poses.values())).position_m
        visibility = self._driver.check_visibility(vis_point, use_preview=True) if vis_point is not None else []
        return {
            "preview": result.model_dump(),
            "visibility": visibility,
            "frame_b64": base64.b64encode(frame).decode("ascii") if frame is not None else None,
        }

    def cameras_state(self) -> dict[str, Any]:
        return self._driver.cameras_state()

    def _require_arranger(self) -> SceneArranger:
        arranger = self._driver.arranger
        if arranger is None:
            raise RobotError(
                "unsupported_operation",
                "this environment places its objects in its own code, so Studio cannot arrange them",
            )
        return arranger

    def scene_bodies(self) -> dict[str, Any]:
        return {"bodies": [b.model_dump(mode="json") for b in self._require_arranger().studio_scene_bodies()]}

    def set_body_pose(
        self, body: str, position_m: Sequence[float], orientation_xyzw: Sequence[float]
    ) -> dict[str, Any]:
        arranger = self._require_arranger()
        if len(self.nodes) != 1:
            raise RobotError("invalid_request", "objects can only be arranged before any steps are recorded")
        arranger.studio_set_body_pose(body, position_m, orientation_xyzw)
        # The start checkpoint now holds the arranged layout, so going back to Start keeps it.
        self._save_checkpoint(parent_id=None, edge=None, label="root", is_playable=True, node_id="n_0000")
        frame = self._driver.pack_live_frame()
        return {
            "bodies": [b.model_dump(mode="json") for b in arranger.studio_scene_bodies()],
            "frame_b64": base64.b64encode(frame).decode("ascii") if frame is not None else None,
        }

    def save_arrangement(self) -> dict[str, Any]:
        """Write moved objects into the MJCF files that place them, back the files up, and reload the world.

        If writing or reloading fails, every file goes back to what it was and the old world is reloaded.
        """
        moved = [b for b in self._require_arranger().studio_scene_bodies() if b.moved]
        if not moved:
            raise RobotError("invalid_request", "nothing has been moved yet")
        poses: defaultdict[Path, dict[str, tuple[list[float], list[float]]]] = defaultdict(dict)
        for b in moved:
            poses[b.file.resolve()][b.xml_name] = (b.position_m, b.orientation_xyzw)
        originals = {path: path.read_text(encoding="utf-8") for path in poses}
        rewritten = {path: set_body_poses(originals[path], body_poses) for path, body_poses in poses.items()}
        ts = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d_%H%M%S")
        backup_dir = self.root / "arrange-backups" / ts
        for path, text in originals.items():
            write_atomic_text(backup_dir / path.relative_to(path.anchor), text)
        try:
            for path, text in rewritten.items():
                write_atomic_text(path, text)
            self.reload()
        except Exception:
            for path, text in originals.items():
                write_atomic_text(path, text)
            self.reload()
            raise
        return {
            "files": [str(path) for path in rewritten],
            "bodies": [b.body for b in moved],
            "backup_dir": str(backup_dir),
        }

    def set_camera(self, name: str, spec: dict[str, Any]) -> dict[str, Any]:
        if not self.capabilities.has_cameras:
            raise RobotError("unsupported_operation", "this backend does not support live camera editing")
        op = self._driver.execute_manage("studio.set_camera", {"name": name, "spec": spec})
        if op.state != "succeeded":
            raise RobotError("invalid_request", f"studio.set_camera failed: {op.error}")
        frame = self._driver.pack_live_frame()
        return {
            "camera": op.outcome,
            "cameras": self._driver.cameras_state(),
            "description": self._driver.describe().model_dump(),
            "frame_b64": base64.b64encode(frame).decode("ascii") if frame is not None else None,
        }

    def remove_camera(self, name: str) -> dict[str, Any]:
        if not self.capabilities.has_cameras:
            raise RobotError("unsupported_operation", "this backend does not support live camera editing")
        op = self._driver.execute_manage("studio.remove_camera", {"name": name})
        if op.state != "succeeded":
            raise RobotError("invalid_request", f"studio.remove_camera failed: {op.error}")
        self.latest_captures.pop(name, None)
        frame = self._driver.pack_live_frame()
        return {
            "removed": name,
            "cameras": self._driver.cameras_state(),
            "description": self._driver.describe().model_dump(),
            "frame_b64": base64.b64encode(frame).decode("ascii") if frame is not None else None,
        }

    def check_visibility(self, point_world_m: Sequence[float], *, use_preview: bool = False) -> list[dict[str, Any]]:
        return self._driver.check_visibility(point_world_m, use_preview=use_preview)

    def export_cameras(self, *, replace: bool = False, out_path: Path | None = None) -> dict[str, Any]:
        target = out_path if out_path is not None else (self.session_dir / "exports" / "cameras.toml")
        return self._driver.export_cameras(replace=replace, out_path=target)

    def execute_action(
        self,
        action: Action,
        *,
        label: str = "",
        anchor: dict[str, Any] | None = None,
        max_wall_s: float = 120.0,
        on_frame: Callable[[float, bytes | None, Observation | None], None],
        cancel_event: threading.Event,
    ) -> tuple[dict[str, Any], Goal, bytes | None]:
        parent_id = self.active_node_id
        cli_cmd = action_to_cli(action, wait=True)
        goal = self._driver.execute_goal(
            action,
            on_frame=on_frame,
            cancel_event=cancel_event,
            max_wall_s=max_wall_s,
        )
        edge: dict[str, Any] = {
            "kind": "goal",
            "profile": action.profile,
            "action": action.model_dump(exclude_none=True),
            "cli": cli_cmd.argv,
            "cli_stdin": cli_cmd.stdin_json,
            "cli_display": cli_cmd.display(),
            "goal_id": goal.goal_id,
            "goal_state": goal.state,
            "goal_result": goal.result.model_dump() if goal.result is not None else None,
        }
        if anchor is not None:
            edge["anchor"] = anchor
        step_label = label.strip() or f"{action.profile}:{getattr(action, 'target', 'robot')}"
        if goal.state != "succeeded":
            step_label = f"{step_label} ({goal.state})"
        node = self._save_checkpoint(
            parent_id=parent_id,
            edge=edge,
            label=step_label,
            is_playable=goal.state == "succeeded",
        )
        return node, goal, self._driver.pack_live_frame()

    def execute_management_step(
        self,
        operation: str,
        parameters: dict[str, Any] | None = None,
        *,
        label: str = "",
    ) -> tuple[dict[str, Any], Operation]:
        parent_id = self.active_node_id
        cli_cmd = management_to_cli(operation, parameters)
        op = self._driver.execute_manage(operation, parameters or {})
        edge = {
            "kind": "manage",
            "operation": operation,
            "parameters": parameters or {},
            "cli": cli_cmd.argv,
            "cli_stdin": None,
            "cli_display": cli_cmd.display(),
            "operation_state": op.state,
            "outcome": op.outcome,
        }
        node = self._save_checkpoint(
            parent_id=parent_id,
            edge=edge,
            label=label.strip() or f"manage:{operation}",
            is_playable=op.state == "succeeded",
        )
        return node, op

    def observe_camera(self, camera: str, *, record_step: bool = False) -> dict[str, Any]:
        desc = self._driver.describe()
        sensor_info = next((s for s in desc.sensors if s.id == camera), None)
        if sensor_info is not None and sensor_info.kind == "spectator_camera" and not record_step:
            preview = self._driver.capture_preview_frame(camera)
            if preview is None:
                raise RobotError("unsupported_sensor", f"spectator camera {camera!r} preview is unavailable")
            rgb_img, rgb_raw = preview
            obs, _ = self._driver.observe()
            self.latest_captures[camera] = CachedCapture(
                camera=camera,
                observation=obs,
                rgb_image=rgb_img,
                rgb_bytes=rgb_raw,
                depth_bytes=None,
            )
            return {
                "camera": camera,
                "role": "spectator",
                "media_type": rgb_img.media_type,
                "width": rgb_img.width,
                "height": rgb_img.height,
                "focal_px": rgb_img.focal_px,
                "principal_px": rgb_img.principal_px,
                "rgb_b64": base64.b64encode(rgb_raw).decode("ascii"),
                "has_depth": False,
                "depth_b64": None,
                "detections": [],
                "node": None,
            }

        obs, img_bytes = self._driver.observe([camera])
        rgb_img = next((img for img in obs.images if img.kind == "rgb"), None)
        if rgb_img is None:
            raise RobotError("unsupported_sensor", f"camera {camera!r} did not return an RGB frame")
        depth_img = next((img for img in obs.images if img.kind == "depth"), None)
        rgb_raw = img_bytes[rgb_img.handle]
        depth_raw = img_bytes[depth_img.handle] if depth_img is not None else None
        depth_b64 = _depth_npy_to_png_b64(depth_raw) if depth_raw is not None else None

        capture = CachedCapture(
            camera=camera,
            observation=obs,
            rgb_image=rgb_img,
            rgb_bytes=rgb_raw,
            depth_bytes=depth_raw,
        )
        self.latest_captures[camera] = capture

        detections: list[dict[str, Any]] = []
        if self._driver.hooks is not None and self._driver.hooks.has_anchors:
            found = self._driver.hooks.detect_anchors(obs, img_bytes)
            detections = [det.model_dump() for det in found]

        node_out: dict[str, Any] | None = None
        if record_step:
            cli_cmd = observe_to_cli([camera])
            node_out = self._save_checkpoint(
                parent_id=self.active_node_id,
                edge={
                    "kind": "observe",
                    "camera": camera,
                    "cli": cli_cmd.argv,
                    "cli_stdin": None,
                    "cli_display": cli_cmd.display(),
                },
                label=f"observe:{camera}",
                is_playable=True,
            )

        return {
            "camera": camera,
            "role": "robot",
            "media_type": rgb_img.media_type,
            "width": rgb_img.width,
            "height": rgb_img.height,
            "focal_px": rgb_img.focal_px,
            "principal_px": rgb_img.principal_px,
            "rgb_b64": base64.b64encode(rgb_raw).decode("ascii"),
            "has_depth": depth_raw is not None,
            "depth_b64": depth_b64,
            "detections": detections,
            "node": node_out,
        }

    def unproject_pixel(self, camera: str, u: float, v: float, *, plane_z: float | None = None) -> dict[str, Any]:
        capture = self.latest_captures.get(camera)
        if capture is None:
            raise RobotError("invalid_request", f"no captured image for camera {camera!r}; capture first")
        outcome = self._driver.unproject_pixel(capture, u, v, plane_z=plane_z)
        return {
            "is_valid": outcome.is_valid,
            "world_xyz": outcome.world_xyz,
            "depth_m": outcome.depth_m,
            "hit_geom": outcome.hit_geom,
            "method": outcome.method,
        }

    def fork_precarious(
        self,
        parent_node_id: str,
        kind: str,
        params: dict[str, Any],
        label: str = "",
    ) -> dict[str, Any]:
        if not self.capabilities.has_perturbations:
            raise RobotError("unsupported_operation", "no TaskHooks perturbations are configured")
        self.restore_checkpoint(parent_node_id)
        op = self._driver.execute_manage("studio.apply_perturbation", {"kind": kind, "params": params})
        if op.state != "succeeded":
            raise RobotError("backend_error", f"perturbation {kind!r} failed: {op.error}")
        node = self._save_checkpoint(
            parent_id=parent_node_id,
            edge={"kind": f"precarious:{kind}", "params": params},
            label=label.strip() or f"precarious:{kind}",
            is_playable=False,
            is_precarious_root=True,
        )
        obs, _ = self._driver.observe()
        frame = self._driver.pack_live_frame()
        return {
            "node": node,
            "nodes": list(self.nodes.values()),
            "observation": obs.model_dump(),
            "frame_b64": base64.b64encode(frame).decode("ascii") if frame is not None else None,
        }

    def export(self, target: Literal["oracle", "dataset"], leaf_node_id: str | None = None) -> dict[str, Any]:
        leaf = leaf_node_id or self.active_node_id
        out_dir = self.session_dir / "exports" / leaf
        if target == "oracle":
            return export_oracle_cli(self.session_meta, self.nodes, leaf, out_dir)
        return export_dataset(self.session_meta, self.nodes, self.session_dir / "exports" / "dataset")
