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
from pathlib import Path
from typing import Annotated

from pydantic import Field, ValidationError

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


class Rig(Model):
    """Declarative robot embodiment manifest (`body.toml` or `rig.toml`)."""

    name: str | None = None  # optional explicit body name for `homunculus absorb ./my-robot`
    description: str
    menagerie: str | None = None  # the MuJoCo Menagerie robot whose files load beside this folder's
    model: str = Field(pattern=r"^[^/]+$")  # MJCF (.xml) or URDF (.urdf) file in this folder
    arm: list[str] = Field(min_length=1)
    gripper: list[str] = []  # finger joints that slide; none means the rig has no gripper.width/1
    home: dict[str, float] = {}  # optional home joint positions (used when synthesizing a `home` keyframe)
    smooth: bool = False  # bind joints.smooth/1 by default when served by the MuJoCo backend
    arm_gravity_feedforward: bool = False
    collision_hulls: dict[str, Annotated[str, Field(pattern=r"^[\w.-]+\.json$")]] = {}
    body_transform: list[BodyTransform] = []
    cameras: dict[str, CameraSpec] = {}  # unified camera specs (sim, Studio, and physical [device] bindings)
    tool_site: str | None = None  # optional site or body for tool.pose.linear/1 and live TF
    tool_joints: list[str] = []  # optional subset of arm joints driven by IK (default: all arm joints)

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
        raise StartupError(f"{path}: {'.'.join(str(part) for part in first['loc'])}: {first['msg']}") from None
