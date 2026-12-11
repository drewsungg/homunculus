"""Robot body manifests (`body.toml` / `rig.toml`): geometry, control groups, and cameras in one file.

A body is a folder that holds `body.toml` (or `rig.toml`) and the MJCF (`.xml`) or URDF (`.urdf`) model it
names. One manifest says what URDF/MJCF alone does not: where the robot's files come from, which joints are
the arm and gripper, optional home pose, and the robot's own cameras (shared across MuJoCo, Studio, and real
hardware via `homunculus.cameras.CameraSpec`). A body is pure data — zero Python required for sim & Studio.

Built-in demo bodies live beside this file (`panda`, `ur5e`). Absorbed bodies come from either:
- `$HOMUNCULUS_HOME/bodies/<name>` (declarative folders absorbed with `homunculus absorb ./my-urdf-arm`), or
- installed `homunculus.rigs` entry points (SDK plugins absorbed with `homunculus absorb lite6`).
A local body folder can also be named directly by its path: `homunculus demo start ./my-arm`.
"""

from __future__ import annotations

import importlib.metadata
import importlib.resources
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, ValidationError, model_validator

from .. import absorb as absorb_mod
from ..cameras import CameraRig, CameraSpec
from ..models import Model
from ..runtime import StartupError

SHIPPED = Path(__file__).parent
RIG_ENTRY_POINTS = absorb_mod.RIG_ENTRY_POINTS
MANIFEST_FILENAMES = ("body.toml", "rig.toml")
# What to do when MuJoCo is not installed, for every command that needs it.
NEEDS_MUJOCO = (
    "rigs and the mujoco backend need homunculus's `mujoco` extra, for example:\n"
    '  uv tool install "homunculus[mujoco] @ git+https://github.com/kyle-compute/homunculus"'
)


class BodyTransform(Model):
    """Calibrated transform from the parent body at zero joint angle, in metres and wxyz."""

    body: str
    pos: list[float] = Field(min_length=3, max_length=3)
    quat: list[float] = Field(min_length=4, max_length=4)


def _check_joint_vectors(
    joints: Sequence[str],
    *,
    home: Sequence[float] | None,
    lower: Sequence[float] | None,
    upper: Sequence[float] | None,
) -> None:
    if len(set(joints)) != len(joints):
        raise ValueError("joint names must be unique")
    for label, values in (("home", home), ("lower", lower), ("upper", upper)):
        if values is not None and len(values) != len(joints):
            raise ValueError(f"{label} must have one value per joint ({len(joints)})")
    if (lower is None) != (upper is None):
        raise ValueError("specify both lower and upper joint limits together")
    if lower is not None and upper is not None:
        for name, lo, hi in zip(joints, lower, upper, strict=True):
            if not lo < hi:
                raise ValueError(f"joint {name!r} lower limit ({lo}) must be less than upper ({hi})")
        if home is not None:
            for name, pos, lo, hi in zip(joints, home, lower, upper, strict=True):
                if not lo - 1e-6 <= pos <= hi + 1e-6:
                    raise ValueError(f"home puts {name!r} at {pos}, outside [{lo}, {hi}]")


class ArmGroup(Model):
    """One named position-controlled arm group (`[arms.<side>]`) on a multi-limb body."""

    joints: list[str] = Field(min_length=1)
    home: list[float] | None = None
    lower: list[float] | None = None
    upper: list[float] | None = None
    max_velocity: float = Field(default=1.5, gt=0.0)
    max_acceleration: float = Field(default=6.0, gt=0.0)
    tool_site: str | None = None
    tool_joints: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_group(self) -> Self:
        _check_joint_vectors(self.joints, home=self.home, lower=self.lower, upper=self.upper)
        unknown = [name for name in self.tool_joints if name not in self.joints]
        if unknown:
            raise ValueError(f"tool_joints names {unknown}, which are not in joints")
        return self


class HandGroup(Model):
    """One named dexterous hand group (`[hands.<side>]`) with discrete target postures."""

    joints: list[str] = Field(min_length=1)
    home: list[float] | None = None
    lower: list[float] | None = None
    upper: list[float] | None = None
    max_speed_rad_s: float = Field(default=2.0, gt=0.0)
    postures: dict[str, list[float]] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_group(self) -> Self:
        _check_joint_vectors(self.joints, home=self.home, lower=self.lower, upper=self.upper)
        for posture, angles in self.postures.items():
            if len(angles) != len(self.joints):
                raise ValueError(f"posture {posture!r} must have one angle per joint ({len(self.joints)})")
            if self.lower is not None and self.upper is not None:
                for name, angle, lo, hi in zip(self.joints, angles, self.lower, self.upper, strict=True):
                    if not lo - 1e-6 <= angle <= hi + 1e-6:
                        raise ValueError(f"posture {posture!r} puts {name!r} at {angle}, outside [{lo}, {hi}]")
        return self


class BaseSpec(Model):
    """Planar mobile base limits (`[base]`) matching `base.planar_velocity/1`."""

    link: str = Field(min_length=1)
    max_forward_m_s: float = Field(default=0.5, gt=0.0)
    max_left_m_s: float = Field(default=0.3, ge=0.0)
    max_yaw_rate_rad_s: float = Field(default=0.8, gt=0.0)
    max_goal_duration_s: float = Field(default=20.0, gt=0.0)
    tracking_window_s: float = Field(default=0.1, ge=0.0)
    transient_s: float = Field(default=0.5, ge=0.0)
    max_tracking_error_m_s: float = Field(default=0.05, gt=0.0)
    max_tracking_error_rad_s: float = Field(default=0.1, gt=0.0)
    max_tracking_error_ratio: float = Field(default=0.0, ge=0.0, lt=1.0)
    max_tracking_error_duration_s: float = Field(default=0.5, gt=0.0)
    stop_speed_m_s: float = Field(default=0.02, gt=0.0)
    stop_yaw_rate_rad_s: float = Field(default=0.05, gt=0.0)
    settle_time_s: float = Field(default=0.2, gt=0.0)
    brake_lead_s: float = Field(default=0.0, ge=0.0)


class Rig(Model):
    """Declarative robot embodiment manifest (`body.toml` or `rig.toml`)."""

    name: str | None = None  # optional explicit body name for `homunculus absorb ./my-robot`
    description: str
    menagerie: str | None = None  # the MuJoCo Menagerie robot whose files load beside this folder's
    model: str | None = Field(default=None, pattern=r"^[^/]+$")  # MJCF (.xml) or URDF (.urdf) file in this folder
    usd: str | None = Field(default=None, min_length=1)  # optional USD asset path or simulator URI
    arm: list[str] | None = Field(default=None, min_length=1)
    arms: dict[str, ArmGroup] = Field(default_factory=dict)
    gripper: list[str] = Field(default_factory=list)  # finger joints that slide; none means no gripper.width/1
    hands: dict[str, HandGroup] = Field(default_factory=dict)
    base: BaseSpec | None = None
    home: dict[str, float] = Field(default_factory=dict)  # optional home joint positions (for `home` keyframe)
    smooth: bool = False  # bind joints.smooth/1 by default when served by the MuJoCo backend
    arm_gravity_feedforward: bool = False
    collision_hulls: dict[str, Annotated[str, Field(pattern=r"^[\w.-]+\.json$")]] = Field(default_factory=dict)
    body_transform: list[BodyTransform] = Field(default_factory=list)
    cameras: dict[str, CameraSpec] = Field(default_factory=dict)  # unified camera specs (sim, Studio, and hardware)
    tool_site: str | None = None  # optional site or body for tool.pose.linear/1 and live TF
    tool_joints: list[str] = Field(default_factory=list)  # optional subset of arm joints driven by IK

    @model_validator(mode="after")
    def _validate_structure(self) -> Self:
        if self.model is None and self.usd is None:
            raise ValueError("give at least one of model or usd")
        if self.arm is None and not self.arms and not self.hands and self.base is None:
            raise ValueError("give at least one of arm, arms, hands, or base")
        if self.arm is not None and self.arms:
            raise ValueError("use either arm or arms, not both")
        if self.tool_joints and (self.arm is None or any(j not in self.arm for j in self.tool_joints)):
            unknown = [j for j in self.tool_joints if self.arm is None or j not in self.arm]
            raise ValueError(f"tool_joints names {unknown}, which are not in arm")
        return self

    def camera_rig(self) -> CameraRig:
        return CameraRig(version=1, replace=False, cameras=dict(self.cameras))

    def robot_camera_names(self) -> list[str]:
        return [name for name, spec in self.cameras.items() if spec.enabled and spec.role == "robot"]


def manifest_path(folder: Path) -> Path | None:
    """Return `body.toml` (preferred) or `rig.toml` inside `folder`, or None."""
    for filename in MANIFEST_FILENAMES:
        candidate = folder / filename
        if candidate.is_file():
            return candidate
    return None


def shipped_names() -> list[str]:
    """The built-in demo rigs that ship with homunculus."""
    return sorted(p.name for p in SHIPPED.iterdir() if p.is_dir() and manifest_path(p) is not None)


def plugin_rigs() -> dict[str, Path]:
    """Rigs contributed by installed/absorbed `homunculus.rigs` entry points."""
    absorb_mod.activate_plugins()
    found: dict[str, Path] = {}
    for ep in importlib.metadata.entry_points(group=RIG_ENTRY_POINTS):
        name = ep.name.lower()
        if name in found:
            continue
        try:
            ref = importlib.resources.files(ep.value)
            folder = Path(str(ref))
        except Exception:
            continue
        if manifest_path(folder) is not None:
            found[name] = folder.resolve()
    return found


def catalog() -> dict[str, tuple[Path, str]]:
    """All available named rigs mapped to `(folder, source)` where source is `'demo'` or `'absorbed'`."""
    out: dict[str, tuple[Path, str]] = {name: (SHIPPED / name, "demo") for name in shipped_names()}
    for name, folder in absorb_mod.list_data_bodies().items():
        out.setdefault(name, (folder, "absorbed"))
    for name, folder in plugin_rigs().items():
        out.setdefault(name, (folder, "absorbed"))
    return out


def names() -> list[str]:
    """All built-in demo rigs and absorbed bodies/plugin rigs."""
    return sorted(catalog())


def find(rig: str) -> Path:
    """The folder of the rig a command names.

    A path has a slash or starts with a dot, as `./my-arm` does. Anything else is the name of a demo or
    absorbed rig, in any case: `PANDA` is `panda`, `LITE6` is `lite6`.
    """
    if "/" in rig or rig.startswith("."):
        folder = Path(rig).expanduser().resolve()
        if manifest_path(folder) is None:
            raise StartupError(f"{folder} is not a rig: it has no body.toml or rig.toml")
        return folder
    available = catalog()
    key = rig.lower()
    if key in available:
        return available[key][0]
    hint = absorb_mod.hint_for_rig(rig)
    if hint:
        raise StartupError(f"rig {rig!r} is not absorbed yet — {hint}")
    raise StartupError(
        f"no rig named {rig!r}; available rigs: {', '.join(sorted(available))}. "
        f"Run `homunculus absorb` to install embodiment bodies/plugins, or pass a folder path such as ./{rig}"
    )


def load(folder: Path) -> Rig:
    """Read a body folder's `body.toml` or `rig.toml`. Invalid manifests are refused with the reason."""
    path = manifest_path(folder)
    if path is None:
        raise StartupError(f"{folder} is not a rig: it has no body.toml or rig.toml")
    try:
        return Rig.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except tomllib.TOMLDecodeError as error:
        raise StartupError(f"{path} is not TOML: {error}") from None
    except ValidationError as error:
        first = error.errors()[0]
        loc = ".".join(str(part) for part in first["loc"])
        prefix = f"{loc}: " if loc else ""
        raise StartupError(f"{path}: {prefix}{first['msg']}") from None
