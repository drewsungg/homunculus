"""Isaac Sim behind the worker's simulator interface: one articulation, driven by joint position targets, with
an optional scene round it, an optional planar base under it, and optional cameras.

Runs only under Isaac Sim's own Python (3.11 in Isaac Sim 5.x, 3.12 in 6.x), so nothing here is newer than
Python 3.10 and nothing is imported from homunculus. It is written against the `isaacsim.core.api` /
`isaacsim.core.prims` / `isaacsim.core.utils` modules of Isaac Sim 5.x. Isaac Sim 6.x still ships them, marked
deprecated in favour of `isaacsim.core.experimental`.

Every `isaacsim.*` import except SimulationApp has to come after the app is made: the extensions that hold them
load only then.
"""

import base64
import contextlib
import io
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass, field

BASE_JOINTS = ("base_x", "base_y", "base_yaw")


@dataclass(frozen=True)
class _TrailSample:
    time_s: float
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class _RootState:
    pose: list
    height_m: float
    tilt_rad: float
    quat_wxyz: tuple


@dataclass
class _CarriageBase:
    origin: tuple
    yaw: float
    command: tuple = (0.0, 0.0, 0.0)
    indices: object = None


@dataclass
class _WalkBase:
    config: dict
    command: tuple = (0.0, 0.0, 0.0)
    legs: object = None
    stiff: object = None
    stiff_at: object = None
    stance: object = None
    policy: object = None
    every: int = 1
    period: float = 0.8
    scale: float = 0.25
    pose_gain: object = None
    bias_gain: float = 0.5
    most: object = None
    slack: object = None
    action: object = None
    reference: object = None
    bias: object = None
    clock: float = 0.0
    trail: list = field(default_factory=list)


@dataclass
class _Camera:
    path: str
    width: int
    height: int
    focal_px: float
    subframes: int
    made: bool
    depth: bool
    depth_range: list
    annotator: object = None
    product: object = None
    ranger: object = None

    def detach(self):
        if self.annotator is None:
            return
        for annotator in (self.annotator, self.ranger):
            if annotator is not None:
                annotator.detach()
        self.product.destroy()
        self.annotator = None
        self.ranger = None
        self.product = None


def drive_joints(config):
    """The joints the backend commands by position, and their home: `drive` if the backend sent it, else the
    [arm] and [gripper] tables as they stand in a robot config."""
    if "drive" in config:
        return list(config["drive"]["joints"]), list(config["drive"]["home"])
    joints, home = [], []
    for part in ("arm", "gripper"):
        group = config.get(part)
        if group is not None:
            joints += group["joints"]
            home += group["home"]
    return joints, home


def local_path(path, distro=None):
    """A file path this process can open. A service in WSL names files as /mnt/<drive>/..., or, for a file
    inside the distribution (a temporary folder), as a plain /..., neither of which a Windows Isaac Sim can
    open: the first is a drive, the second is on the network share WSL offers Windows."""
    if os.name != "nt" or not path.startswith("/"):
        return path
    match = re.match(r"^/mnt/([a-zA-Z])/(.*)$", path)
    if match:
        return match.group(1).upper() + ":/" + match.group(2)
    return f"//wsl.localhost/{distro}{path}" if distro else path


class IsaacSim:
    name = "isaacsim"

    def __init__(self, headless=True):
        from isaacsim import SimulationApp

        self._headless = headless
        self._stack = contextlib.ExitStack()
        self._app = SimulationApp({"headless": headless})
        self.versions = {"isaacsim": _version()}
        self._world = None
        self._base = None
        self._cameras = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def load(self, config):
        import numpy as np

        self._np = np
        self._dt = float(config["physics_dt"])
        distro = config.get("wsl_distro")
        usd = config.get("usd")
        if config.get("mjcf"):
            usd = self._convert(local_path(config["mjcf"], distro))
        elif usd.startswith("isaac:"):
            from isaacsim.storage.native import get_assets_root_path

            usd = get_assets_root_path() + usd[len("isaac:") :]
        else:
            usd = local_path(usd, distro)
        if config.get("scene"):
            # Before the World is made: a World belongs to the stage it found.
            self._open_scene(local_path(config["scene"], distro))

        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.utils.stage import add_reference_to_stage

        prim_path = self._prim_path = config["prim_path"]
        self._world = World(physics_dt=self._dt, stage_units_in_meters=1.0)
        if config.get("ground", True):
            self._world.scene.add_default_ground_plane()
        add_reference_to_stage(usd_path=usd, prim_path=prim_path)
        if config.get("pose") is not None:
            self._place(prim_path, config["pose"])
        if config.get("inertia_scale") is not None:
            self._scale_inertias(prim_path, float(config["inertia_scale"]))
        articulation = config.get("articulation", prim_path)
        if config.get("root_joint"):
            articulation = self._articulation_of(prim_path, config["root_joint"])
            self._add_drives(prim_path, (config.get("drive") or {}).get("joints", []))
        base = config.get("base")
        if base is not None and base.get("walk") is not None:
            articulation = prim_path + "/" + base["link"]  # free-standing: the root link carries the root
            self._base = _WalkBase(config=dict(base["walk"]))
        elif base is not None:
            self._add_carriage(prim_path, base)
            articulation = prim_path  # the carriage moved the articulation's root there
        for name, camera in (config.get("cameras") or {}).items():
            self._add_camera(name, camera, prim_path)
        if config.get("mjcf"):
            self._light()
        self._robot = self._world.scene.add(SingleArticulation(prim_path=articulation, name="robot"))
        self._settle_wall_s = float(config.get("settle_wall_s", 150.0))
        # Physics is read through the articulation, not through USD, so it need not write every body's transform
        # to USD on every step: with a hundred loose objects that write takes longer than the step itself
        # (7 ms against 2 ms). _sync writes them when a picture is about to be drawn.
        import carb.settings

        carb.settings.get_settings().set("/physics/updateToUsd", False)
        carb.settings.get_settings().set("/physics/updateVelocitiesToUsd", False)
        self._world.reset()  # starts physics; the articulation has no joints to name before this

        names = list(self._robot.dof_names)
        wanted, home = drive_joints(config)
        missing = [name for name in wanted if name not in names]
        if missing:
            raise ValueError(f"the articulation has no joints named {missing}; it has {names}")
        self._indices = np.array([names.index(name) for name in wanted], dtype=np.int32)
        start = np.array(self._robot.get_joint_positions(), dtype=float)
        # Drive gains: the asset's, unless the config brings its own (a rig's servo gains; a walking policy's).
        kp, kd = (np.array(gains, dtype=float) for gains in self._robot.get_articulation_controller().get_gains())
        drive = config.get("drive") or {}
        if drive.get("stiffness") is not None:
            kp[self._indices], kd[self._indices] = drive["stiffness"], drive["damping"]
        walking = isinstance(self._base, _WalkBase)
        if walking:
            self._load_walk(names, start, kp, kd, distro)
        elif isinstance(self._base, _CarriageBase):
            self._base.indices = np.array([names.index(name) for name in BASE_JOINTS], dtype=np.int32)
        self._gains = (kp, kd) if walking or drive.get("stiffness") is not None else None

        # The world starts, and restarts, with the configured joints at home and every other joint where the
        # asset put it (a walking robot's legs: in the stance its policy was trained from).
        start[self._indices] = home
        self._robot.set_joints_default_state(positions=start, velocities=np.zeros_like(start))
        self._home = np.array(home, dtype=float)
        self.reset()
        if not self._headless and config.get("view") is not None:
            from isaacsim.core.utils.viewports import set_camera_view

            set_camera_view(eye=config["view"]["eye"], target=config["view"]["target"])

        properties = self._robot.dof_properties
        joints = [
            {
                "name": name,
                "lower": float(properties["lower"][index]),
                "upper": float(properties["upper"][index]),
                # In rad/s for a hinge (Isaac Sim 6.2: 2.175 for panda_joint1, which the USD gives as 124.6 deg/s).
                "max_velocity": float(properties["maxVelocity"][index]),
            }
            for name, index in zip(wanted, self._indices.tolist(), strict=True)
        ]
        cameras = [{"name": name, "width": c.width, "height": c.height} for name, c in self._cameras.items()]
        return {"physics_dt": self._dt, "joints": joints, "base": self._base is not None, "cameras": cameras}

    # ------------------------------------------------------------------ the stage, before physics starts

    def _open_scene(self, path):
        """Open a stage for the robot to stand in, and wait for everything it references to arrive."""
        import omni.usd

        context = omni.usd.get_context()
        if not context.open_stage(path):
            raise ValueError(f"cannot open the scene {path}")
        for frame in range(20000):
            self._app.update()
            _, loaded, total = context.get_stage_loading_status()
            if frame > 5 and loaded >= total:
                break

    def _place(self, prim_path, pose):
        """Put the robot's prim at pose = [x, y, z, yaw in degrees]."""
        from isaacsim.core.prims import SingleXFormPrim

        x, y, z, yaw = (float(value) for value in pose)
        half = math.radians(yaw) / 2
        SingleXFormPrim(prim_path).set_world_pose(
            position=self._np.array([x, y, z]), orientation=self._np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
        )

    def _scale_inertias(self, prim_path, scale):
        """Multiply the authored inertia of every link under prim_path, before physics reads it.

        For an asset whose inertias are in the wrong unit. It has to be the USD that changes: physics takes the
        values from there when the world is reset.
        """
        from isaacsim.core.utils.stage import get_current_stage

        scaled = 0
        for prim in get_current_stage().Traverse():
            path = str(prim.GetPath())
            if path != prim_path and not path.startswith(prim_path + "/"):
                continue
            inertia = prim.GetAttribute("physics:diagonalInertia")
            value = inertia.Get() if inertia else None
            if value is None or not any(value):
                continue  # not authored, or zero, which asks physics to work it out from the shapes
            inertia.Set(type(value)(*[float(part) * scale for part in value]))
            scaled += 1
        if not scaled:
            raise ValueError(f"inertia_scale is set, but nothing under {prim_path} has an authored inertia")

    def _add_carriage(self, prim_path, base):
        """Stand the robot on a planar carriage: its root link rides two slides and a turntable fixed to the
        world, each with a velocity drive of limited force. The robot then goes where its base velocity is
        commanded, upright at a fixed height, and still pushes on what it meets only as hard as the drives can.

        It is a stand-in for a gait: the legs hang. The joints are base_x and base_y, along the robot's heading
        and its left at the start, and base_yaw.
        """
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = get_current_stage()
        root = stage.GetPrimAtPath(prim_path)
        link = stage.GetPrimAtPath(prim_path + "/" + base["link"])
        if not link:
            raise ValueError(f"[base] link: {prim_path} has no prim named {base['link']!r}")
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        UsdPhysics.ArticulationRootAPI.Apply(root)  # with a joint to the world below it: a fixed-base articulation

        cache = UsdGeom.XformCache()
        to_world = cache.GetLocalToWorldTransform(link).RemoveScaleShear()
        in_root = (to_world * cache.GetLocalToWorldTransform(root).RemoveScaleShear().GetInverse()).RemoveScaleShear()
        heading = cache.GetLocalToWorldTransform(root).RemoveScaleShear().ExtractRotationQuat()
        position = to_world.ExtractTranslation()
        yaw = 2 * math.atan2(heading.GetImaginary()[2], heading.GetReal())

        def quat(q):
            return Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*[float(v) for v in q.GetImaginary()]))

        def body(name):
            xform = UsdGeom.Xform.Define(stage, f"{prim_path}/{name}")
            xform.AddTranslateOp().Set(in_root.ExtractTranslation())
            UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
            mass = UsdPhysics.MassAPI.Apply(xform.GetPrim())
            mass.CreateMassAttr(1.0)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.05, 0.05, 0.05))
            return xform.GetPrim().GetPath()

        anchor, slide_x, slide_y = body("carriage_anchor"), body("carriage_x"), body("carriage_y")

        def joint(kind, name, body0, body1, rotation0=None):
            made = kind.Define(stage, f"{prim_path}/carriage_joints/{name}")
            if body0 is not None:
                made.CreateBody0Rel().SetTargets([body0])
            made.CreateBody1Rel().SetTargets([body1])
            made.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0))
            made.CreateLocalRot0Attr(rotation0 or Gf.Quatf(1, 0, 0, 0))
            made.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
            made.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
            return made

        UsdGeom.Scope.Define(stage, f"{prim_path}/carriage_joints")
        fixed = joint(UsdPhysics.FixedJoint, "world", None, anchor, quat(heading))
        fixed.GetLocalPos0Attr().Set(Gf.Vec3f(*[float(v) for v in position]))
        force, torque = float(base.get("max_force_n", 250.0)), float(base.get("max_torque_nm", 80.0))
        for name, axis, body0, body1 in (("base_x", "X", anchor, slide_x), ("base_y", "Y", slide_x, slide_y)):
            slide = joint(UsdPhysics.PrismaticJoint, name, body0, body1)
            slide.CreateAxisAttr(axis)
            slide.CreateLowerLimitAttr(-1000.0)
            slide.CreateUpperLimitAttr(1000.0)
            drive = UsdPhysics.DriveAPI.Apply(slide.GetPrim(), "linear")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(0.0)
            drive.CreateDampingAttr(float(base.get("damping_n_s_per_m", 3000.0)))
            drive.CreateMaxForceAttr(force)
            drive.CreateTargetVelocityAttr(0.0)
        # The turntable has no limits, so it can turn round and round. Its drive is authored per degree.
        turn = joint(UsdPhysics.RevoluteJoint, "base_yaw", slide_y, link.GetPath(), quat(in_root.ExtractRotationQuat()))
        turn.CreateAxisAttr("Z")
        drive = UsdPhysics.DriveAPI.Apply(turn.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(float(base.get("damping_nm_s_per_rad", 400.0)) * math.pi / 180.0)
        drive.CreateMaxForceAttr(torque)
        drive.CreateTargetVelocityAttr(0.0)
        self._base = _CarriageBase(origin=(float(position[0]), float(position[1])), yaw=yaw)

    def _convert(self, mjcf):
        """A MuJoCo model as USD, by the mujoco-usd-converter Isaac Sim ships. Returns the USD file."""
        import mujoco_usd_converter

        out = self._stack.enter_context(tempfile.TemporaryDirectory(prefix="homunculus-rig-usd-"))
        asset = mujoco_usd_converter.Converter().convert(mjcf, out)
        return asset.path if hasattr(asset, "path") else str(asset)

    def _articulation_of(self, prim_path, joint):
        """The articulation root a named joint belongs to: the nearest prim above it that is one."""
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import Usd, UsdPhysics

        stage = get_current_stage()
        for prim in Usd.PrimRange(stage.GetPrimAtPath(prim_path)):
            if prim.GetName() == joint and prim.IsA(UsdPhysics.Joint):
                while prim and prim.GetPath().pathElementCount > 0:
                    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                        return str(prim.GetPath())
                    prim = prim.GetParent()
        raise ValueError(f"{prim_path} has no articulation with a joint named {joint!r}")

    def set_camera(self, name, camera):
        """Add a camera while the world runs, change one, or with no `camera` take one away. Only cameras this
        made are taken off the stage; one the scene brought stays there."""
        from isaacsim.core.utils.stage import get_current_stage

        old = self._cameras.pop(name, None)
        if old is not None:
            old.detach()
            if old.made:
                get_current_stage().RemovePrim(old.path)
        if camera is not None:
            self._add_camera(name, camera, self._prim_path)

    def _light(self):
        """Light the stage if nothing does: a model converted from MJCF brings no lights the renderer knows, and
        with no ground plane added there is no default light either, so every picture would be black."""
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import Usd, UsdLux

        stage = get_current_stage()
        if any(prim.HasAPI(UsdLux.LightAPI) for prim in Usd.PrimRange(stage.GetPseudoRoot())):
            return
        UsdLux.DomeLight.Define(stage, "/World/homunculus_sky").CreateIntensityAttr(900.0)
        sun = UsdLux.DistantLight.Define(stage, "/World/homunculus_sun")
        sun.CreateIntensityAttr(2500.0)
        sun.AddRotateXYZOp().Set((-50.0, 20.0, 0.0))

    def _add_drives(self, prim_path, joints):
        """Give each named joint a position drive. A model converted from MJCF has its actuators as MuJoCo
        schemas, which PhysX does not read: without a drive a position target moves nothing. The gains are set
        once physics runs (load), in the articulation's units; these are only there to be replaced."""
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import Usd, UsdPhysics

        wanted = set(joints)
        for prim in Usd.PrimRange(get_current_stage().GetPrimAtPath(prim_path)):
            if prim.GetName() in wanted and prim.IsA(UsdPhysics.Joint):
                kind = "linear" if prim.IsA(UsdPhysics.PrismaticJoint) else "angular"
                drive = UsdPhysics.DriveAPI.Apply(prim, kind)
                drive.CreateTypeAttr("force")
                drive.CreateStiffnessAttr(100.0)
                drive.CreateDampingAttr(10.0)
                wanted.discard(prim.GetName())
        if wanted:
            raise ValueError(f"{prim_path} has no joints named {sorted(wanted)}")

    def _add_camera(self, name, camera, prim_path):
        """A camera the backend may ask pictures from: one already on the stage (`prim`), or a new one mounted
        on `parent` (a link of the robot, by name, or the world) at `position` and `orientation_xyzw` there, in
        optical axes (x right, y down, z forward), with a pinhole lens of `fx` pixels."""
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import Gf, Usd, UsdGeom

        stage = get_current_stage()
        width, height = int(camera["width"]), int(camera["height"])
        if "prim" in camera:
            path = camera["prim"]
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsA(UsdGeom.Camera):
                raise ValueError(f"[cameras.{name}] prim: {path} is not a camera on the stage")
            made = UsdGeom.Camera(prim)
        else:
            parent = None
            if camera["parent"] == "world":
                parent = "/World"
                if not stage.GetPrimAtPath(parent):
                    UsdGeom.Xform.Define(stage, parent)
            else:
                for prim in Usd.PrimRange(stage.GetPrimAtPath(prim_path)):
                    if prim.GetName() == camera["parent"] and prim.IsA(UsdGeom.Xformable):
                        parent = str(prim.GetPath())
                        break
            if parent is None:
                raise ValueError(f"[cameras.{name}] parent_frame: {prim_path} has no link named {camera['parent']!r}")
            path = f"{parent}/camera_{name}"
            made = UsdGeom.Camera.Define(stage, path)
            x, y, z, w = (float(v) for v in camera["orientation_xyzw"])
            # The optical axes in the parent's frame. A USD camera looks along -Z with +Y up: its right is the
            # optical x, its up the optical -y, its back the optical -z. Matrix rows are those axes.
            right = (1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w))
            down = (2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w))
            ahead = (2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y))
            px, py, pz = (float(v) for v in camera["position"])
            made.AddTransformOp().Set(
                Gf.Matrix4d(
                    right[0], right[1], right[2], 0,
                    -down[0], -down[1], -down[2], 0,
                    -ahead[0], -ahead[1], -ahead[2], 0,
                    px, py, pz, 1,
                )
            )  # fmt: skip
            # The renderer takes its field of view from the horizontal aperture and the picture's shape, so the
            # lens is fx; an fy that differs from it (pixels that are not square) is not drawn.
            focal = 10.0
            made.CreateFocalLengthAttr(focal)
            made.CreateHorizontalApertureAttr(focal * width / float(camera["fx"]))
            made.CreateVerticalApertureAttr(focal * height / float(camera["fx"]))
            made.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
        focal_px = width * float(made.GetFocalLengthAttr().Get()) / float(made.GetHorizontalApertureAttr().Get())
        self._cameras[name] = _Camera(
            path=path,
            width=width,
            height=height,
            focal_px=focal_px,
            subframes=int(camera.get("subframes", 8)),
            made="prim" not in camera,
            depth=bool(camera.get("depth")),
            depth_range=[float(v) for v in camera.get("depth_range", (0.1, 10.0))],
        )

    # ------------------------------------------------------------------------------------- running

    def reset(self):
        self._world.reset()
        self._loose = None  # views of the scene's other bodies are made again on a new physics run
        if self._gains is not None:
            self._robot.get_articulation_controller().set_gains(kps=self._gains[0], kds=self._gains[1])
        self._steps = 0
        self._ticks = 0  # physics steps of this world, the uncounted ones of settling included
        self._draw_after = 0.0
        if self._base is not None:
            self._base.command = (0.0, 0.0, 0.0)
            if isinstance(self._base, _WalkBase):
                self._reset_walk()
        self.command(self._home, [0.0] * len(self._home))
        self._settle()

    # ------------------------------------------------------------------------------------- walking

    def _load_walk(self, names, start, kp, kd, distro):
        """Read `[base.walk]`: a trained policy that turns a planar velocity into targets for the leg joints.

        The policy is TorchScript, with the inputs and outputs of unitree_rl_gym's deployed policies: every
        `control_dt` it is given the root link's angular velocity and the direction of gravity, both in the
        link's frame, the commanded velocity, the leg joints' positions (from `stance`) and velocities, its last
        output and the sine and cosine of a gait clock of `period_s`; it answers with one offset per leg joint,
        which times `action_scale` and added to `stance` is that joint's position target. The joint drives are
        given the `stiffness` and `damping` the policy was trained with.
        """
        import torch

        np, base = self._np, self._base
        walk = base.config
        missing = [name for name in [*walk["joints"], *walk.get("stiff", [])] if name not in names]
        if missing:
            raise ValueError(f"the articulation has no joints named {missing}; it has {names}")
        legs = np.array([names.index(name) for name in walk["joints"]], dtype=np.int32)
        stiff = np.array([names.index(name) for name in walk.get("stiff", [])], dtype=np.int32)
        stance = np.array(walk["stance"], dtype=np.float32)
        start[legs] = stance
        kp[legs], kd[legs] = walk["stiffness"], walk["damping"]
        # A joint between the legs and the load (the G1's waist) that the policy was trained without: held hard.
        kp[stiff], kd[stiff] = float(walk.get("stiff_stiffness", 20000.0)), float(walk.get("stiff_damping", 200.0))
        self._torch = torch
        base.legs = legs
        base.stiff = stiff
        base.stiff_at = start[stiff].copy()
        base.stance = stance
        base.policy = torch.jit.load(local_path(walk["policy"], distro), map_location="cpu")
        base.every = max(1, round(float(walk.get("control_dt", 0.02)) / self._dt))
        base.period = float(walk.get("period_s", 0.8))
        base.scale = float(walk.get("action_scale", 0.25))
        base.pose_gain = np.array(walk.get("pose_gain", [1.5, 1.5, 2.0]), dtype=float)
        base.bias_gain = float(walk.get("bias_gain", 0.5))
        base.most = np.array(walk.get("max_command", [0.8, 0.5, 1.2]), dtype=float)
        base.slack = np.array(walk.get("max_pose_error", [0.35, 0.35, 0.5]), dtype=float)

    def _reset_walk(self):
        from isaacsim.core.utils.types import ArticulationAction

        np, base = self._np, self._base
        # World.reset puts a free-standing articulation's root link back where it started and leaves it the
        # velocity it had (Isaac Sim 6.2: a robot reset while walking came back turning at 2.4 rad/s, and fell).
        self._robot.set_linear_velocity(np.zeros(3))
        self._robot.set_angular_velocity(np.zeros(3))
        for memory in ("hidden_state", "cell_state"):  # a recurrent policy remembers the world before
            if hasattr(base.policy, memory):
                getattr(base.policy, memory).zero_()
        if len(base.stiff):
            self._robot.apply_action(ArticulationAction(joint_positions=base.stiff_at, joint_indices=base.stiff))
        base.action = np.zeros(len(base.legs), dtype=np.float32)
        base.reference = None  # where the commands so far should have brought the root link: x, y, yaw
        base.bias = np.zeros(3)
        base.clock = 0.0
        base.trail = []  # samples at each control tick, for one gait period back

    def _root(self):
        """The root link's x, y, yaw and height, its tilt from upright, and its quaternion (w, x, y, z)."""
        position, quat = self._robot.get_world_pose()
        w, x, y, z = (float(v) for v in quat)
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        tilt = math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y))))
        return _RootState(
            pose=[float(position[0]), float(position[1]), yaw],
            height_m=float(position[2]),
            tilt_rad=tilt,
            quat_wxyz=(w, x, y, z),
        )

    def _into_link(self, quat, vector):
        """A world vector in the frame of the link with this quaternion."""
        w, x, y, z = quat
        rotation = self._np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        return rotation.T @ self._np.asarray(vector, dtype=float)

    def _walk(self):
        """One control tick of the gait: read the robot, ask the policy, set the leg joints' targets.

        The policy follows a velocity only roughly, and it steps on the spot when asked to stand, drifting a few
        centimetres a second. So the command it is given is not the one asked for. A reference pose is moved at
        the velocity asked for, and the policy is asked for that velocity plus a correction toward the reference
        (`pose_gain` times the error, and an integral with `bias_gain`). A robot asked to stand then stays where
        it stopped, and one asked for 0.5 m/s for 6 s ends 3 m on. The reference is never let more than
        `max_pose_error` ahead: a blocked robot does not store up travel.
        """
        from isaacsim.core.utils.types import ArticulationAction

        np, base, torch = self._np, self._base, self._torch
        dt = base.every * self._dt
        want = np.array(base.command, dtype=float)
        root = self._root()
        pose, quat = root.pose, root.quat_wxyz
        if base.reference is None:
            base.reference = np.array(pose)
        ref = base.reference
        c, s = math.cos(ref[2]), math.sin(ref[2])
        ref += np.array([c * want[0] - s * want[1], s * want[0] + c * want[1], want[2]]) * dt
        c, s = math.cos(pose[2]), math.sin(pose[2])
        dx, dy = ref[0] - pose[0], ref[1] - pose[1]
        turn = (ref[2] - pose[2] + math.pi) % (2 * math.pi) - math.pi
        error = np.clip([c * dx + s * dy, -s * dx + c * dy, turn], -base.slack, base.slack)
        ref[:] = [pose[0] + c * error[0] - s * error[1], pose[1] + s * error[0] + c * error[1], pose[2] + error[2]]
        base.bias = np.clip(base.bias + base.bias_gain * error * dt, -0.3, 0.3)
        command = np.clip(want + base.pose_gain * error + base.bias, -base.most, base.most)

        legs = base.legs
        spin = self._into_link(quat, self._robot.get_angular_velocity())
        gravity = self._into_link(quat, [0.0, 0.0, -1.0])
        positions = np.asarray(self._robot.get_joint_positions(joint_indices=legs))
        velocities = np.asarray(self._robot.get_joint_velocities(joint_indices=legs))
        base.clock += dt
        phase = 2 * math.pi * (base.clock % base.period) / base.period
        seen = np.concatenate(
            [
                spin * 0.25,
                gravity,
                command * [2.0, 2.0, 0.25],
                positions - base.stance,
                velocities * 0.05,
                base.action,
                [math.sin(phase), math.cos(phase)],
            ]
        ).astype(np.float32)
        with torch.no_grad():
            base.action = base.policy(torch.from_numpy(seen).unsqueeze(0)).numpy().squeeze()
        self._robot.apply_action(
            ArticulationAction(joint_positions=base.action * base.scale + base.stance, joint_indices=legs)
        )
        # Velocity is reported over one gait period: within a step the root link sways faster than it travels.
        trail, now = base.trail, self._ticks * self._dt
        yaw = pose[2] if not trail else trail[-1].yaw + (pose[2] - trail[-1].yaw + math.pi) % (2 * math.pi) - math.pi
        trail.append(_TrailSample(time_s=now, x=pose[0], y=pose[1], yaw=yaw))
        while len(trail) > 2 and now - trail[1].time_s >= base.period - 1e-9:
            del trail[0]

    def _advance(self):
        """One physics step, with whatever moves the base."""
        from isaacsim.core.utils.types import ArticulationAction

        if isinstance(self._base, _WalkBase):
            if self._ticks % self._base.every == 0:
                self._walk()
        elif isinstance(self._base, _CarriageBase):
            # The command is in the robot's heading frame now; the slides run along its heading at the start.
            forward, left, yaw_rate = self._base.command
            turned = float(self._robot.get_joint_positions(joint_indices=self._base.indices)[2])
            c, s = math.cos(turned), math.sin(turned)
            self._robot.apply_action(
                ArticulationAction(
                    joint_velocities=self._np.array([forward * c - left * s, forward * s + left * c, yaw_rate]),
                    joint_indices=self._base.indices,
                )
            )
        self._ticks += 1
        self._world.step(render=False)

    def _settle(self):
        """Step, uncounted, until stepping is quick. For most of a minute after a furnished scene starts, a step
        takes a quarter of a second (measured on Isaac Sim 6.2 with the two-bedroom apartment, with or without
        a window), and then a few milliseconds. The wait is taken here, inside load and reset, so that no step
        the backend asks for has to sit through it. Quick means ten steps in a row that each take less than two
        physics steps of wall time; `settle_wall_s` in the config bounds the wait."""
        began, quick = time.monotonic(), 0
        while quick < 10 and time.monotonic() - began < self._settle_wall_s:
            start = time.monotonic()
            self._advance()  # a walking robot has to be kept on its feet meanwhile
            quick = quick + 1 if time.monotonic() - start < 2 * self._dt else 0
        self._draw()

    def _draw(self):
        """Draw the window's next frame, if there is a window. Physics does not write its transforms to USD on
        every step (see load), so they are written here, just before they are looked at."""
        self._sync()
        if not self._headless:
            self._world.render()

    def _sync(self):
        import omni.physx

        # (to the fast cache, to USD, velocities to USD, velocities in local space)
        omni.physx.get_physx_interface().update_transformations(False, True, True, False)

    def command(self, positions, velocities, base=None):
        from isaacsim.core.utils.types import ArticulationAction

        np = self._np
        if len(self._indices):
            self._robot.apply_action(
                ArticulationAction(
                    joint_positions=np.array(positions, dtype=float),
                    joint_velocities=np.array(velocities, dtype=float),
                    joint_indices=self._indices,
                )
            )
        if self._base is not None and base is not None:
            self._base.command = tuple(float(value) for value in base)

    def step(self):
        self._steps += 1
        self._advance()
        # With a window open, draw at most 20 times a second of wall time, and spend no more than about a third
        # of the time drawing. Headless, never draw: a picture is drawn when a camera is asked for one. Drawing
        # is kept apart from stepping, because World.step(render=True) lets the app run physics for a whole
        # frame, 1/60 s, which is more than one step and is not counted here.
        if not self._headless and time.monotonic() >= self._draw_after:
            began = time.monotonic()
            self._draw()
            self._draw_after = time.monotonic() + max(1.0 / 20.0, 2.0 * (time.monotonic() - began))

    def state(self):
        np = self._np
        if len(self._indices):
            efforts = self._robot.get_measured_joint_efforts(joint_indices=self._indices)
            positions = np.asarray(self._robot.get_joint_positions(joint_indices=self._indices)).tolist()
            velocities = np.asarray(self._robot.get_joint_velocities(joint_indices=self._indices)).tolist()
        else:
            efforts, positions, velocities = None, [], []
        state = {
            "time_s": self._steps * self._dt,
            "positions": positions,
            "velocities": velocities,
            "efforts": [0.0] * len(self._indices) if efforts is None else np.asarray(efforts).tolist(),
        }
        if self._base is not None:
            state["base"] = self._base_state()
        return state

    def _base_state(self):
        base = self._base
        if isinstance(base, _WalkBase):
            root = self._root()
            pose = root.pose
            trail, velocity = base.trail, [0.0, 0.0, 0.0]
            if len(trail) > 1 and trail[-1].time_s > trail[0].time_s:
                first, last = trail[0], trail[-1]
                dt = last.time_s - first.time_s
                c, s = math.cos(pose[2]), math.sin(pose[2])
                vx, vy = (last.x - first.x) / dt, (last.y - first.y) / dt
                velocity = [vx * c + vy * s, -vx * s + vy * c, (last.yaw - first.yaw) / dt]
            fallen = root.height_m < base.config.get("fallen_below_m", 0.45) or root.tilt_rad > 1.0
            return {
                "pose": pose,
                "velocity": velocity,
                "height_m": root.height_m,
                "tilt_rad": root.tilt_rad,
                "fallen": fallen,
            }
        along, across, turned = (float(v) for v in self._robot.get_joint_positions(joint_indices=base.indices))
        rates = [float(v) for v in self._robot.get_joint_velocities(joint_indices=base.indices)]
        c0, s0 = math.cos(base.yaw), math.sin(base.yaw)
        c, s = math.cos(turned), math.sin(turned)
        yaw = base.yaw + turned
        return {
            "pose": [
                base.origin[0] + c0 * along - s0 * across,
                base.origin[1] + s0 * along + c0 * across,
                math.atan2(math.sin(yaw), math.cos(yaw)),
            ],
            # In the heading frame: forward, left, yaw rate.
            "velocity": [rates[0] * c + rates[1] * s, -rates[0] * s + rates[1] * c, rates[2]],
        }

    def capture(self, name):
        """A picture from a camera as the world stands now, as JPEG, with what it takes to read it: the lens in
        pixels and the camera's pose in the world with optical axes (x right, y down, z forward)."""
        import omni.replicator.core as rep
        import omni.usd
        from PIL import Image

        np = self._np
        camera = self._cameras[name]
        first = camera.annotator is None
        if first:  # made on first use: a render product costs GPU memory whether or not anyone looks
            camera.product = rep.create.render_product(camera.path, (camera.width, camera.height))
            camera.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            camera.annotator.attach([camera.product])
            if camera.depth:
                camera.ranger = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
                camera.ranger.attach([camera.product])
            # World.render, not app.update: an app update with the timeline playing also runs physics, 1/60 s
            # of it each time, uncounted and with no gait policy asked. A walking robot stumbled 0.3 m on it.
            for _ in range(8):
                self._world.render()
        self._sync()
        # delta_time=0: draw the world as it is, without moving the timeline, so no physics runs here.
        subframes = camera.subframes * (3 if first else 1)
        try:
            rep.orchestrator.step(rt_subframes=subframes, delta_time=0.0, pause_timeline=False)
        except TypeError:  # an older replicator without pause_timeline
            rep.orchestrator.step(rt_subframes=subframes, delta_time=0.0)
        pixels = np.asarray(camera.annotator.get_data())
        if pixels.size == 0:
            raise RuntimeError(f"camera {name} drew nothing")
        encoded = io.BytesIO()
        Image.fromarray(pixels[:, :, :3]).save(encoded, format="JPEG", quality=85)
        depth = None
        if camera.depth:
            # Metres along the optical axis, pixel for pixel with the colour picture; 0 where nothing was hit or
            # it was nearer or further than the camera's range.
            metres = np.asarray(camera.ranger.get_data(), dtype=np.float32).reshape(camera.height, camera.width)
            near, far = camera.depth_range
            metres = np.where(np.isfinite(metres) & (metres >= near) & (metres <= far), metres, 0.0).astype("<f4")
            depth = base64.b64encode(metres.tobytes()).decode("ascii")

        stage = omni.usd.get_context().get_stage()
        matrix = np.array(omni.usd.get_world_transform_matrix(stage.GetPrimAtPath(camera.path)))
        # Rows 0 to 2 are the camera's right, up and back in the world. Optical axes are right, down, forward.
        rotation = np.array([matrix[0, :3], -matrix[1, :3], -matrix[2, :3]]).T
        rotation /= np.linalg.norm(rotation, axis=0)
        return {
            "image": base64.b64encode(encoded.getvalue()).decode("ascii"),
            "media_type": "image/jpeg",
            "width": camera.width,
            "height": camera.height,
            "focal_px": [camera.focal_px, camera.focal_px],
            "principal_px": [camera.width / 2, camera.height / 2],
            "position_m": [float(v) for v in matrix[3, :3]],
            "orientation_xyzw": _quaternion(rotation),
            "time_s": self._steps * self._dt,
            "depth": depth,
        }

    # ------------------------------------------------------------------------------------- authoring

    def _others(self):
        """The scene's rigid bodies that are not the robot's and can move: a view of them, and their paths."""
        if self._loose is None:
            from isaacsim.core.prims import RigidPrim
            from isaacsim.core.utils.stage import get_current_stage
            from pxr import Usd, UsdPhysics

            stage, robot = get_current_stage(), self._prim_path
            paths = []
            for prim in Usd.PrimRange(stage.GetPseudoRoot()):
                path = str(prim.GetPath())
                if not prim.HasAPI(UsdPhysics.RigidBodyAPI) or path == robot or path.startswith(robot + "/"):
                    continue
                body = UsdPhysics.RigidBodyAPI(prim)
                if body.GetRigidBodyEnabledAttr().Get() is False or body.GetKinematicEnabledAttr().Get():
                    continue
                paths.append(path)
            view = None
            if paths:
                view = RigidPrim(prim_paths_expr=paths, name=f"others_{self._world.current_time_step_index}")
                view.initialize()
            self._loose = (view, paths)
        return self._loose

    def snapshot(self):
        """Everything it takes to put the world back as it is now: the robot's root and joints, every other
        loose body's pose and velocity, the walking controller's state, and the clock."""
        np = self._np
        view, paths = self._others()
        position, quat = self._robot.get_world_pose()
        snap = {
            "steps": self._steps,
            "ticks": self._ticks,
            "root": [np.asarray(v, dtype=float).tolist() for v in (position, quat)],
            "root_velocity": [
                np.asarray(v, dtype=float).tolist()
                for v in (self._robot.get_linear_velocity(), self._robot.get_angular_velocity())
            ],
            "joint_positions": np.asarray(self._robot.get_joint_positions(), dtype=float).tolist(),
            "joint_velocities": np.asarray(self._robot.get_joint_velocities(), dtype=float).tolist(),
            "bodies": paths,
        }
        if view is not None:
            positions, orientations = view.get_world_poses()
            snap["poses"] = np.concatenate([np.asarray(positions), np.asarray(orientations)], axis=1).tolist()
            snap["velocities"] = np.asarray(view.get_velocities()).tolist()
        if self._base is not None:
            snap["command"] = list(self._base.command)
            if isinstance(self._base, _WalkBase):
                base = self._base
                snap["walk"] = {
                    "action": base.action.tolist(),
                    "reference": None if base.reference is None else base.reference.tolist(),
                    "bias": base.bias.tolist(),
                    "clock": base.clock,
                    "memory": {
                        name: getattr(base.policy, name).flatten().tolist()
                        for name in ("hidden_state", "cell_state")
                        if hasattr(base.policy, name)
                    },
                }
        return snap

    def restore(self, snap):
        np = self._np
        view, paths = self._others()
        if paths != snap["bodies"]:
            raise ValueError("the snapshot is of a scene with other bodies than this one")
        if not isinstance(self._base, _CarriageBase):
            # A carriage's root is pinned to the world: where it stands is in its joints, not here.
            root_pos = np.array(snap["root"][0])
            root_rot = np.array(snap["root"][1])
            root_lin = np.array(snap["root_velocity"][0])
            root_ang = np.array(snap["root_velocity"][1])
            if isinstance(self._base, _WalkBase):
                self._robot.set_world_pose(position=root_pos, orientation=root_rot)
                self._robot.set_linear_velocity(root_lin)
                self._robot.set_angular_velocity(root_ang)
            else:
                # Fixed-base arms have no free root to move; free-floating robots without a base do.
                with contextlib.suppress(RuntimeError, AttributeError):
                    self._robot.set_world_pose(position=root_pos, orientation=root_rot)
                    self._robot.set_linear_velocity(root_lin)
                    self._robot.set_angular_velocity(root_ang)
        self._robot.set_joint_positions(np.array(snap["joint_positions"]))
        self._robot.set_joint_velocities(np.array(snap["joint_velocities"]))
        if view is not None:
            poses = np.array(snap["poses"])
            view.set_world_poses(positions=poses[:, :3], orientations=poses[:, 3:])
            view.set_velocities(np.array(snap["velocities"]))
        self._steps, self._ticks = int(snap["steps"]), int(snap["ticks"])
        if self._base is not None:
            self._base.command = tuple(snap.get("command", (0.0, 0.0, 0.0)))
            walk = snap.get("walk")
            if walk is not None and isinstance(self._base, _WalkBase):
                base = self._base
                base.action = np.array(walk["action"], dtype=np.float32)
                base.reference = None if walk["reference"] is None else np.array(walk["reference"])
                base.bias = np.array(walk["bias"])
                base.clock = float(walk["clock"])
                base.trail = []
                for name, values in walk["memory"].items():
                    memory = getattr(base.policy, name)
                    memory.copy_(self._torch.tensor(values, dtype=memory.dtype).reshape(memory.shape))
        self._draw()

    def perturb(self, kind, params):
        """Disturb the world. `push`: give a body a velocity (`velocity_m_s`, and optionally
        `angular_velocity_rad_s`). `move`: put a body somewhere (`position_m`, optionally `orientation_xyzw`),
        at rest. `body` is a prim path, or `robot` for the robot's root link."""
        np = self._np
        if kind not in ("push", "move"):
            raise ValueError(f"unknown perturbation {kind!r}; this simulator has push and move")
        body = params.get("body")
        view, paths = self._others()
        if body == "robot":
            target, index = self._robot, None
        elif body in paths:
            target, index = view, np.array([paths.index(body)])
        else:
            raise ValueError(f"perturbation body {body!r} is not `robot` or a loose body of the scene")
        if kind == "push":
            linear = np.array(params["velocity_m_s"], dtype=float)
            angular = np.array(params.get("angular_velocity_rad_s", (0.0, 0.0, 0.0)), dtype=float)
            if index is None:
                target.set_linear_velocity(linear)
                target.set_angular_velocity(angular)
            else:
                target.set_velocities(np.concatenate([linear, angular])[None, :], indices=index)
        else:
            position = np.array(params["position_m"], dtype=float)
            quat = params.get("orientation_xyzw")
            wxyz = None if quat is None else np.array([quat[3], quat[0], quat[1], quat[2]], dtype=float)
            if index is None:
                target.set_world_pose(position=position, orientation=wxyz)
                target.set_linear_velocity(np.zeros(3))
                target.set_angular_velocity(np.zeros(3))
            else:
                target.set_world_poses(
                    positions=position[None, :], orientations=None if wxyz is None else wxyz[None, :], indices=index
                )
                target.set_velocities(np.zeros((1, 6)), indices=index)
        self._draw()

    def close(self):
        try:
            self._app.close()
        finally:
            self._stack.close()


def _quaternion(m):
    """The unit quaternion (x, y, z, w) of a rotation matrix whose columns are the rotated axes."""
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        w, x, y, z = s / 4, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        w, x, y, z = (m[2][1] - m[1][2]) / s, s / 4, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        w, x, y, z = (m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, s / 4, (m[1][2] + m[2][1]) / s
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        w, x, y, z = (m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, s / 4
    return [float(x), float(y), float(z), float(w)]


def _version():
    try:
        from isaacsim.core.version import get_version

        return ".".join(str(part) for part in get_version()[2:5])
    except (ImportError, AttributeError, RuntimeError):  # fmt: skip  # Py 3.10+ parens; version is informational only
        return "unknown"
