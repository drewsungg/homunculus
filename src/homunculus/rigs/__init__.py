"""Rigs: the robot bodies the MuJoCo backend serves.

A rig is a folder that holds `rig.toml` and the MJCF model it names. rig.toml says what MJCF does not: where the
robot's own files come from, which joints are the arm and the gripper, which cameras are the robot's own, and
which cameras are fixed to the robot's bodies. A rig is data. Nothing in it runs.

Built-in demo rigs live beside this file (`panda`, `ur5e`) and work out of the box. Additional embodiment rigs
are discovered from installed `homunculus.rigs` entry points (installed via `homunculus absorb <body-name>`).
A rig of your own can also be named directly by its path: `homunculus demo start ./my-arm`.

`menagerie` names a robot in MuJoCo Menagerie. The `mujoco-menagerie` package downloads its files, checks them,
and pins them to one revision; the backend loads them beside the rig's own files, so the rig's model can
`<include>` them. A rig without `menagerie` holds every file its model needs.

This module reads rigs and nothing more, so `homunculus rigs` works without MuJoCo. backends/mujoco.py loads
and checks them.
"""

from __future__ import annotations

import importlib.metadata
import importlib.resources
import tomllib
from pathlib import Path
from typing import Annotated

from pydantic import Field, ValidationError

from .. import absorb as absorb_mod
from ..models import Model
from ..runtime import StartupError

SHIPPED = Path(__file__).parent
RIG_ENTRY_POINTS = absorb_mod.RIG_ENTRY_POINTS
# What to do when MuJoCo is not installed, for every command that needs it.
NEEDS_MUJOCO = (
    "rigs and the mujoco backend need homunculus's `mujoco` extra, for example:\n"
    '  uv tool install "homunculus[mujoco] @ git+https://github.com/kyle-compute/homunculus"'
)


class Mount(Model):
    """A camera fixed to one of the robot's bodies, in that body's frame, as MuJoCo states a camera."""

    camera: str
    body: str
    pos: list[float] = Field(min_length=3, max_length=3)
    quat: list[float] = Field(min_length=4, max_length=4)  # w x y z; the camera looks along its -z, with y up
    fovy: float = Field(gt=0, lt=180)  # vertical field of view, in degrees


class BodyTransform(Model):
    """Calibrated transform from the parent body at zero joint angle, in metres and wxyz."""

    body: str
    pos: list[float] = Field(min_length=3, max_length=3)
    quat: list[float] = Field(min_length=4, max_length=4)


class Rig(Model):
    """What rig.toml holds."""

    description: str
    menagerie: str | None = None  # the MuJoCo Menagerie robot whose files load beside this folder's
    model: str = Field(pattern=r"^[^/]+$")  # an MJCF file in this folder, not in a folder below it
    arm: list[str] = Field(min_length=1)
    smooth: bool = False  # bind joints.smooth/1 by default when served by the MuJoCo backend
    arm_gravity_feedforward: bool = False
    collision_hulls: dict[str, Annotated[str, Field(pattern=r"^[\w.-]+\.json$")]] = {}
    body_transform: list[BodyTransform] = []
    gripper: list[str] = []  # finger joints that slide; none means the rig has no gripper.width/1
    cameras: list[str] = []  # the model cameras that are the robot's own; the others are for spectators
    mount: list[Mount] = []
    tool_site: str | None = None  # optional site or body for tool.pose.linear/1 and live TF
    tool_joints: list[str] = []  # optional subset of arm joints driven by IK (default: all arm joints)


def shipped_names() -> list[str]:
    """The built-in demo rigs that ship with homunculus."""
    return sorted(path.parent.name for path in SHIPPED.glob("*/rig.toml"))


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
        if (folder / "rig.toml").is_file():
            found[name] = folder.resolve()
    return found


def catalog() -> dict[str, tuple[Path, str]]:
    """All available named rigs mapped to `(folder, source)` where source is `'demo'` or `'absorbed'`."""
    out: dict[str, tuple[Path, str]] = {name: (SHIPPED / name, "demo") for name in shipped_names()}
    for name, folder in plugin_rigs().items():
        out.setdefault(name, (folder, "absorbed"))
    return out


def names() -> list[str]:
    """All built-in demo rigs and absorbed plugin rigs."""
    return sorted(catalog())


def find(rig: str) -> Path:
    """The folder of the rig a command names.

    A path has a slash or starts with a dot, as `./my-arm` does. Anything else is the name of a demo or
    absorbed rig, in any case: `PANDA` is `panda`, `LITE6` is `lite6`.
    """
    if "/" in rig or rig.startswith("."):
        folder = Path(rig).expanduser().resolve()
        if not (folder / "rig.toml").is_file():
            raise StartupError(f"{folder} is not a rig: it has no rig.toml")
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
        f"Run `homunculus absorb` to install embodiment plugins, or pass a rig path such as ./{rig}"
    )


def load(folder: Path) -> Rig:
    """Read a rig folder's rig.toml. A file the backend could not use is refused here, with the reason."""
    path = folder / "rig.toml"
    try:
        return Rig.model_validate(tomllib.loads(path.read_text()))
    except tomllib.TOMLDecodeError as error:
        raise StartupError(f"{path} is not TOML: {error}") from None
    except ValidationError as error:
        first = error.errors()[0]
        raise StartupError(f"{path}: {'.'.join(str(part) for part in first['loc'])}: {first['msg']}") from None
