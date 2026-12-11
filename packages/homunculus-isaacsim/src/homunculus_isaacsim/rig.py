"""A homunculus rig, for Isaac Sim.

A rig (`homunculus.rigs`) names a MuJoCo model: MJCF or URDF, with its arm and gripper joints, its tool site and
its cameras. The MuJoCo backend compiles it and steps it. Here it is compiled too, but only to read it: the
model's joint names, home pose, servo gains and kinematics come from MuJoCo, in the service's process, and the
physics runs in Isaac Sim, which is given the same model as one flat MJCF file to convert to USD (Isaac Sim
ships `mujoco-usd-converter`).

Needs the `mujoco` extra, as the MuJoCo backend does.
"""

from __future__ import annotations

import functools
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from homunculus import rigs
from homunculus.runtime import StartupError

FALLBACK_GAINS = {"hinge": (1000.0, 100.0), "slide": (500.0, 50.0)}


@dataclass(frozen=True)
class RigModules:
    mujoco: Any
    menagerie: Any
    backend: Any


@functools.cache
def modules() -> RigModules:
    """mujoco, mujoco_menagerie and the MuJoCo backend, or a StartupError that says what is missing."""
    try:
        import mujoco
        import mujoco_menagerie

        from homunculus.backends import mujoco as backend
    except ImportError as error:
        raise StartupError(
            f"serving a rig in Isaac Sim reads its model with MuJoCo, which is not installed ({error}); "
            "install homunculus with the `mujoco` extra"
        ) from None
    return RigModules(mujoco=mujoco, menagerie=mujoco_menagerie, backend=backend)


def export(folder: Path, rig: rigs.Rig, out: Path, scene: Path | None = None, **mount: Any) -> Path:
    """Write the rig as one MJCF file with every mesh and texture beside it, and return the file.

    `MjSpec.to_xml` writes one file for a model made of several, and loses where each included model kept its
    meshes: the file names survive, the folders do not. So each mesh and texture is found again in the rig's
    files, copied into one folder under the name of the element that uses it, and the file is pointed there.
    """
    mods = modules()
    mujoco, menagerie, backend = mods.mujoco, mods.menagerie, mods.backend
    source = out / "src"
    source.mkdir(parents=True)
    for entry in folder.iterdir():
        if not entry.name.startswith("."):
            (shutil.copytree if entry.is_dir() else shutil.copy)(entry, source / entry.name)
    if rig.menagerie is not None:
        try:
            files = menagerie.get(rig.menagerie).path()
        except menagerie.MenagerieError as error:
            raise StartupError(f"cannot get the robot {rig.menagerie!r} from MuJoCo Menagerie: {error}") from None
        for entry in files.iterdir():
            if entry.name in backend.MENAGERIE_DOCUMENTS or entry.name.startswith("."):
                continue
            (shutil.copytree if entry.is_dir() else shutil.copy)(entry, source / entry.name)
    try:
        spec = mujoco.MjSpec.from_file(str(source / rig.model))
        backend.configure_rig(spec, folder, rig)
        if scene is not None:
            backend._compose_scene(spec, rig, scene, **mount)
        spec.compile()
        root = ET.fromstring(spec.to_xml())
    except ValueError as error:
        raise StartupError(f"cannot load the model {rig.model} of the rig {folder}: {error}") from None

    found: dict[str, list[Path]] = {}
    for file in source.rglob("*"):
        if file.is_file():
            found.setdefault(file.name, []).append(file)
    flat = source / "flat"
    flat.mkdir()
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    folders = [source / compiler.get(key, "") for key in ("meshdir", "texturedir", "assetdir") if compiler.get(key)]
    scene_folders = _asset_folders(scene) if scene is not None else []
    for element in root.iter():
        file = element.get("file")
        if element.tag not in ("mesh", "texture", "hfield", "skin") or not file:
            continue
        wanted, name = PurePosixPath(file.replace("\\", "/")).name, element.get("name") or ""
        candidates = found.get(wanted, [])
        if scene is not None and name.startswith("env_"):
            # The scene's own: its elements are prefixed `env_` when it is attached, and its files are where
            # its compiler says, beside the scene.
            candidates = [asset_dir / file for asset_dir in scene_folders if (asset_dir / file).is_file()]
        if len(candidates) > 1:
            # One file name under several objects: the folder the element is named for (an attached model's
            # elements carry its prefix), else the compiler's own folder.
            named = [c for c in candidates if any(name.startswith(part) for part in c.relative_to(source).parts[:-1])]
            candidates = named or [c for c in candidates if c.parent in folders] or candidates
        if not candidates:
            raise StartupError(f"the rig {folder} names the file {file!r} for {element.tag} {name!r}; it is not there")
        target = f"{name or Path(wanted).stem}{Path(wanted).suffix}"
        shutil.copy(candidates[0], flat / target)
        element.set("file", target)
    compiler.attrib.pop("assetdir", None)
    compiler.set("meshdir", "flat")
    compiler.set("texturedir", "flat")
    compiled = source / "compiled.xml"
    compiled.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    try:
        mujoco.MjModel.from_xml_path(str(compiled))  # the file must load on its own, as the converter will load it
    except ValueError as error:
        raise StartupError(f"the rig {folder} did not survive being written as one file: {error}") from None
    return compiled


def _asset_folders(scene: Path) -> list[Path]:
    """Where a scene file's meshes and textures are looked for: its compiler's folders, then its own."""
    compiler = ET.parse(scene).getroot().find("compiler")
    named = [compiler.get(key) for key in ("meshdir", "texturedir", "assetdir")] if compiler is not None else []
    return [*(scene.parent / folder for folder in named if folder), scene.parent]


def home(model: Any, rig: rigs.Rig, names: list[str]) -> list[float]:
    """Each joint's home position: the model's `home` keyframe, else the rig's `home` table, else zero."""
    mujoco = modules().mujoco
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    positions = []
    for name in names:
        address = int(model.jnt_qposadr[model.joint(name).id])
        positions.append(float(model.key_qpos[key][address]) if key >= 0 else float(rig.home.get(name, 0.0)))
    return positions


def gains(model: Any, names: list[str]) -> tuple[list[float], list[float]]:
    """The stiffness and damping of each joint's position servo, for a PhysX drive to take over.

    A MuJoCo position actuator's force is gain*ctrl + bias1*length + bias2*velocity, with bias1 = -gain: a
    spring of stiffness -bias1 and a damper of -bias2. One on a tendon (the Panda's fingers) is taken as that
    spring and damper on each joint the tendon runs over, which leaves out how the tendon couples them.
    """
    mujoco = modules().mujoco
    stiffness, damping = [], []
    for name in names:
        joint = model.joint(name).id
        kind = "slide" if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_SLIDE else "hinge"
        kp, kd = FALLBACK_GAINS[kind]
        for actuator in range(model.nu):
            target, what = int(model.actuator_trnid[actuator][0]), model.actuator_trntype[actuator]
            if what == mujoco.mjtTrn.mjTRN_TENDON:
                first, count = int(model.tendon_adr[target]), int(model.tendon_num[target])
                over = [int(model.wrap_objid[w]) for w in range(first, first + count)]
                moves = joint in over
            else:
                moves = what == mujoco.mjtTrn.mjTRN_JOINT and target == joint
            if moves and float(model.actuator_biasprm[actuator][1]) < 0:
                kp, kd = -float(model.actuator_biasprm[actuator][1]), -float(model.actuator_biasprm[actuator][2])
                break
        stiffness.append(kp)
        damping.append(max(kd, 0.0))
    return stiffness, damping


def has_floor(model: Any) -> bool:
    mujoco = modules().mujoco
    return bool((model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE).any())
