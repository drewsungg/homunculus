"""Authoring-time capability protocols for interactive Oracle Studio backends and task hooks.

Core `homunculus` remains free of UI, Three.js, and Studio dependencies. A MuJoCo-backed
Backend may optionally satisfy `StudioHost` when started in authoring mode, and a task
environment may optionally provide a `TaskHooks` subclass for grading previews, perception
anchors, and precarious perturbations without touching motion control.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field

from .models import Model, Observation, Pose

STUDIO_CAMERA_SLOT_PREFIX = "_studio_cam_slot_"


class ManualClock:
    """Deterministic clock advanced explicitly by stepped execution loops (checks and Studio)."""

    def __init__(self, start_s: float = 0.0) -> None:
        self._ns = round(start_s * 1_000_000_000)

    @property
    def t(self) -> float:
        return self._ns / 1_000_000_000

    @t.setter
    def t(self, value: float) -> None:
        self._ns = round(value * 1_000_000_000)

    def now(self) -> float:
        return self._ns / 1_000_000_000

    def advance(self, dt_s: float) -> float:
        self._ns += round(dt_s * 1_000_000_000)
        return self.now()


class StudioCapabilities(Model):
    """Positive capability flags advertised to the Studio cockpit."""

    has_3d_scene: bool = False
    has_preview_ik: bool = False
    has_checkpoints: bool = False
    has_grader: bool = False
    has_anchors: bool = False
    has_perturbations: bool = False
    has_cameras: bool = False
    has_arrange: bool = False
    clock_mode: Literal["stepped", "realtime"] = "realtime"


class PreviewResult(Model):
    """Outcome of a non-mutating kinematic IK/FK preview on a scratch MjData."""

    reachable: bool = True
    position_error_m: float | None = None
    orientation_error_rad: float | None = None
    tool_poses: dict[str, Pose] = Field(default_factory=dict)
    joint_positions: dict[str, float] = Field(default_factory=dict)
    detail: str | None = None


class AnchorDetection(Model):
    """A perceived 3D semantic anchor (e.g., detected object or button) for parameterized oracles."""

    name: str
    world_m: list[float] = Field(min_length=3, max_length=3)
    uv: list[float] | None = Field(default=None, min_length=2, max_length=2)
    camera: str | None = None


class PerturbationParam(Model):
    """One editable parameter on a task perturbation schema."""

    key: str
    label: str
    kind: Literal["number", "text", "bool"] = "number"
    default: float | str | bool = 0.0
    step: float | None = None


class PerturbationSpec(Model):
    """Schema of one precarious perturbation offered by a task environment."""

    kind: str
    label: str
    description: str = ""
    params: list[PerturbationParam] = Field(default_factory=list)


@runtime_checkable
class StudioHost(Protocol):
    """Optional authoring-only MuJoCo inspection and kinematic-preview seam on a Backend."""

    def studio_model(self) -> Any:
        """Return the compiled `mujoco.MjModel`."""
        ...

    def studio_scene_sha256(self) -> str:
        """Return a stable content digest identifying the compiled scene + assets."""
        ...

    def studio_copy_frame(self, dst: Any) -> None:
        """Copy the live `MjData` into `dst` under the backend's stepping lock."""
        ...

    def studio_preview(
        self,
        dst: Any,
        *,
        target: str | None = None,
        position_m: Sequence[float] | None = None,
        orientation_xyzw: Sequence[float] | None = None,
        joint_positions: Mapping[str, float] | None = None,
    ) -> PreviewResult:
        """Solve non-mutating kinematic preview into caller-owned `dst` MjData and return preview status."""
        ...

    def studio_cameras(self, preview_data: Any = None) -> dict[str, Any]:
        """Return live active cameras, parent frames, lens presets, and free dynamic slots."""
        ...

    def studio_camera_rig(self, *, replace: bool = False) -> Any:
        """Build a portable `CameraRig` representing every currently active camera."""
        ...

    def studio_check_visibility(
        self,
        point_world_m: Sequence[float],
        *,
        preview_data: Any = None,
    ) -> list[dict[str, Any]]:
        """Check visibility, FOV margin, depth range, and raycast occlusion of `point_world_m`."""
        ...


class TaskHooks:
    """Optional task-specific hooks attached to a Studio-hosted MuJoCo backend.

    Subclasses override only the hooks they implement. Capability flags are derived from
    which methods are overridden rather than maintained separately.
    """

    def on_step(self, model: Any, data: Any) -> None:
        """Called after each MuJoCo physics step."""

    def snapshot_extra(self) -> dict[str, Any]:
        """Serialize any task-owned mutable episode state alongside `mjSTATE_INTEGRATION`."""
        return {}

    def restore_extra(self, state: dict[str, Any]) -> None:
        """Restore task-owned mutable episode state and clear any derived caches."""

    def telemetry(self, model: Any, data: Any) -> dict[str, Any]:
        """Return lightweight task telemetry shown in the Studio HUD."""
        return {}

    def grade_preview(self, model: Any, data: Any) -> dict[str, Any]:
        """Return live task grading summary (outcome, subgoals, failure reasons)."""
        return {}

    def detect_anchors(
        self,
        observation: Observation,
        image_bytes: Mapping[str, bytes],
    ) -> list[AnchorDetection]:
        """Detect semantic 3D anchors from a fresh robot observation."""
        return []

    def perturbations(self) -> list[PerturbationSpec]:
        """Declare available precarious state forks for contrastive trajectory generation."""
        return []

    def apply_perturbation(
        self,
        kind: str,
        params: Mapping[str, Any],
        model: Any,
        data: Any,
    ) -> None:
        """Apply a declared perturbation to `(model, data)` and settle physics."""
        raise ValueError(f"TaskHooks {type(self).__name__!r} does not implement perturbation {kind!r}")

    @property
    def has_grader(self) -> bool:
        return type(self).grade_preview is not TaskHooks.grade_preview

    @property
    def has_anchors(self) -> bool:
        return type(self).detect_anchors is not TaskHooks.detect_anchors

    @property
    def has_perturbations(self) -> bool:
        return type(self).perturbations is not TaskHooks.perturbations


class SceneBody(Model):
    """An object Studio may arrange: where it is now and the `<body>` tag in the MJCF file that places it."""

    body: str
    xml_name: str
    file: Path
    free: bool
    moved: bool
    geom_ids: list[int]
    position_m: list[float]
    orientation_xyzw: list[float]


@runtime_checkable
class SceneArranger(Protocol):
    """Optional: a StudioHost whose scene objects can be moved before recording and saved back to their MJCF."""

    def studio_scene_bodies(self) -> list[SceneBody]:
        """Return the objects that can be arranged, posed as they are in the live world."""
        ...

    def studio_set_body_pose(self, body: str, position_m: Sequence[float], orientation_xyzw: Sequence[float]) -> None:
        """Move one object in the live world; a world reset puts every object back where its file has it."""
        ...
