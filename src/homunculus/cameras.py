"""Portable camera specification, pinhole optics math, MuJoCo injection, visibility, and sim-real overlay.

Owns one invariant for the entire homunculus ecosystem:
  - Every camera (in a robot's `body.toml`, a room/task `--cameras` override, MuJoCo, Studio, or real hardware)
    shares one canonical optical frame (+X right, +Y down, +Z forward) and pinhole matrix K = (W, H, fx, fy, cx, cy).
  - Pure Python at import time; MuJoCo/NumPy/PIL are imported lazily inside simulation/rendering helpers.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import Field, ValidationError, model_validator

from .kinematics import compose_tf, mat3_to_xyzw, project, quat_to_mat, resolve_transform
from .models import CalibrationStatus, CameraImage, FrameTransform, Model, RobotCalibration, RobotError
from .runtime import StartupError

MUJOCO_PIXEL_PITCH_M = 1e-5
DEFAULT_RESOLUTION: tuple[int, int] = (640, 480)
DEFAULT_FOVY_DEG = 58.0


@dataclass(frozen=True)
class LensPreset:
    """Nominal optical profile of a physical camera sensor at its native aspect ratio."""

    name: str
    description: str
    native_width: int
    native_height: int
    native_fovx_deg: float
    native_fovy_deg: float
    default_depth: bool = False
    depth_range_m: tuple[float, float] = (0.10, 5.0)

    def focal_for_resolution(self, width: int, height: int) -> tuple[float, float]:
        """Compute aspect-cropped pinhole (fx, fy) in pixels for an arbitrary output (width, height)."""
        fx0 = (self.native_width / 2.0) / math.tan(math.radians(self.native_fovx_deg) / 2.0)
        fy0 = (self.native_height / 2.0) / math.tan(math.radians(self.native_fovy_deg) / 2.0)
        scale = min(self.native_width / width, self.native_height / height)
        return fx0 / scale, fy0 / scale


LENS_PRESETS: dict[str, LensPreset] = {
    "realsense_d435i_color": LensPreset(
        "realsense_d435i_color",
        "Intel RealSense D435i RGB (69 x 42 deg at 16:9)",
        1920,
        1080,
        69.4,
        42.5,
        True,
        (0.20, 3.0),
    ),
    "realsense_d435i_depth": LensPreset(
        "realsense_d435i_depth",
        "Intel RealSense D435i depth (87 x 58 deg at 16:9)",
        1280,
        720,
        87.0,
        58.0,
        True,
        (0.20, 3.0),
    ),
    "realsense_d405": LensPreset(
        "realsense_d405",
        "Intel RealSense D405 close-range wrist RGB-D (87 x 58 deg)",
        1280,
        720,
        87.0,
        58.0,
        True,
        (0.07, 0.50),
    ),
    "logitech_c920": LensPreset(
        "logitech_c920", "Logitech C920 HD Pro webcam (78 deg diag at 16:9)", 1920, 1080, 70.42, 43.30
    ),
    "logitech_brio": LensPreset(
        "logitech_brio", "Logitech Brio 4K webcam (90 deg diag wide at 16:9)", 1920, 1080, 82.1, 52.2
    ),
    "arducam_ov9782": LensPreset(
        "arducam_ov9782",
        "Arducam OV9782 global-shutter USB wrist camera (85 x 58 deg)",
        1280,
        800,
        85.0,
        58.0,
        False,
        (0.05, 3.0),
    ),
    "usb_90deg": LensPreset(
        "usb_90deg",
        "Generic 90 deg diagonal UVC wrist/desk camera (4:3 native)",
        640,
        480,
        77.32,
        61.93,
        False,
        (0.05, 5.0),
    ),
    "generic_60deg": LensPreset(
        "generic_60deg", "Standard 60 deg vertical FOV pinhole camera", 640, 480, 75.18, 60.0, False, (0.05, 5.0)
    ),
}


# --------------------------------------------------------------------------
# Optical Orientation & Intrinsics Math
# --------------------------------------------------------------------------


def _unit3(v: Sequence[float], label: str) -> list[float]:
    n = math.hypot(v[0], v[1], v[2])
    if n <= 1e-12:
        raise ValueError(f"{label} must have non-zero length")
    return [float(v[0]) / n, float(v[1]) / n, float(v[2]) / n]


def optical_xyzw_to_mujoco_wxyz(xyzw: Sequence[float]) -> list[float]:
    """Convert optical frame (+X right, +Y down, +Z forward) xyzw to MuJoCo (-Z forward, +Y up) wxyz."""
    rot = quat_to_mat(xyzw)
    q_mj = mat3_to_xyzw([[r[0], -r[1], -r[2]] for r in rot])
    return [q_mj[3], q_mj[0], q_mj[1], q_mj[2]]


def mujoco_wxyz_to_optical_xyzw(wxyz: Sequence[float]) -> list[float]:
    """Convert MuJoCo camera quat wxyz (-Z forward, +Y up) to canonical optical xyzw (+Z forward, +Y down)."""
    rot = quat_to_mat((float(wxyz[1]), float(wxyz[2]), float(wxyz[3]), float(wxyz[0])))
    return mat3_to_xyzw([[r[0], -r[1], -r[2]] for r in rot])


def euler_xyz_deg_to_xyzw(euler_deg: Sequence[float]) -> list[float]:
    """Convert extrinsic XYZ Euler angles in degrees (Rz @ Ry @ Rx) to unit xyzw quaternion."""
    rx, ry, rz = (math.radians(float(a)) for a in euler_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return mat3_to_xyzw([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ])


def look_at_optical_xyzw(pos_m: Sequence[float], look_at_m: Sequence[float], *, roll_deg: float = 0.0) -> list[float]:
    """Build optical orientation_xyzw (+X right, +Y down, +Z toward look_at_m) with +Z world up."""
    z = _unit3([float(look_at_m[i]) - float(pos_m[i]) for i in range(3)], "look_at_m - pos_m")
    up = [0.0, 0.0, 1.0] if abs(z[2]) < 0.999 else [0.0, 1.0, 0.0]
    x = _unit3([z[1] * up[2] - z[2] * up[1], z[2] * up[0] - z[0] * up[2], z[0] * up[1] - z[1] * up[0]], "right axis")
    y = _unit3([z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]], "down axis")
    if abs(roll_deg) > 1e-12:
        cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
        x, y = [x[i] * cr + y[i] * sr for i in range(3)], [-x[i] * sr + y[i] * cr for i in range(3)]
    return mat3_to_xyzw([[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]])


def transform_intrinsics(
    width: int,
    height: int,
    focal_px: Sequence[float],
    principal_px: Sequence[float],
    *,
    trim_bottom_px: int = 0,
    rotate_deg: Literal[0, 90, 180, 270] = 0,
) -> tuple[int, int, list[float], list[float]]:
    """Adjust (width, height, focal_px, principal_px) for bottom crop followed by clockwise rotation."""
    if trim_bottom_px < 0 or trim_bottom_px >= height:
        raise ValueError(f"trim_bottom_px={trim_bottom_px} must be in 0..{height - 1}")
    w, h = int(width), int(height) - int(trim_bottom_px)
    fx, fy = float(focal_px[0]), float(focal_px[1])
    cx, cy = float(principal_px[0]), float(principal_px[1])
    if rotate_deg == 0:
        return w, h, [fx, fy], [cx, cy]
    if rotate_deg == 90:
        return h, w, [fy, fx], [h - cy, cx]
    if rotate_deg == 180:
        return w, h, [fx, fy], [w - cx, h - cy]
    if rotate_deg == 270:
        return h, w, [fy, fx], [cy, w - cx]
    raise ValueError(f"rotate_deg={rotate_deg} must be 0, 90, 180 or 270")


# --------------------------------------------------------------------------
# Portable CameraRig / CameraSpec Models
# --------------------------------------------------------------------------


class CameraDevice(Model):
    """Physical capture binding (ignored by simulation, opened by core Runtime on real robots)."""

    driver: Literal["avfoundation"] = "avfoundation"
    source: str = "0"
    fps: int = Field(default=30, gt=0, le=240)
    capture_resolution: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None
    rotate_deg: Literal[0, 90, 180, 270] = 0
    trim_bottom_px: int = Field(default=0, ge=0)
    quality: int = Field(default=5, ge=1, le=31)

    @model_validator(mode="after")
    def _valid_capture_res(self) -> Self:
        if self.capture_resolution is not None and any(v <= 0 for v in self.capture_resolution):
            raise ValueError("capture_resolution entries must be positive")
        return self


_ORIENTATION_FIELDS = ("orientation_xyzw", "euler_deg", "look_at_m")


class CameraSpec(Model):
    """One portable camera specification shared by `body.toml`, `--cameras`, MuJoCo, Studio, and real robots."""

    enabled: bool = True
    role: Literal["robot", "spectator"] = "robot"
    parent_frame: str = Field(default="world", min_length=1)

    pos_m: Annotated[list[float], Field(min_length=3, max_length=3)] | None = None
    orientation_xyzw: Annotated[list[float], Field(min_length=4, max_length=4)] | None = None
    euler_deg: Annotated[list[float], Field(min_length=3, max_length=3)] | None = None
    look_at_m: Annotated[list[float], Field(min_length=3, max_length=3)] | None = None
    roll_deg: float = 0.0

    resolution: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None
    preset: str | None = None
    fovy_deg: float | None = Field(default=None, gt=0.0, lt=180.0)
    focal_px: Annotated[list[float], Field(min_length=2, max_length=2)] | None = None
    principal_px: Annotated[list[float], Field(min_length=2, max_length=2)] | None = None
    distortion: list[float] = Field(default_factory=list)
    calibration: CalibrationStatus = "nominal"
    reprojection_error_px: float | None = Field(default=None, ge=0.0)

    depth: bool = False
    depth_range_m: Annotated[list[float], Field(min_length=2, max_length=2)] = Field(
        default_factory=lambda: [0.10, 5.0]
    )
    device: CameraDevice | None = None

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if not self.enabled:
            return self
        finite_fields = (
            "pos_m",
            "orientation_xyzw",
            "euler_deg",
            "look_at_m",
            "focal_px",
            "principal_px",
            "distortion",
            "depth_range_m",
        )
        for name in finite_fields:
            val = getattr(self, name)
            if val is not None and any(not math.isfinite(x) for x in val):
                raise ValueError(f"{name} values must be finite")
        if not math.isfinite(self.roll_deg):
            raise ValueError("roll_deg must be finite")
        if self.resolution is not None and any(v <= 0 for v in self.resolution):
            raise ValueError("resolution [width, height] must be positive")
        if self.preset is not None and self.preset not in LENS_PRESETS:
            raise ValueError(f"unknown camera preset {self.preset!r}; known: {', '.join(sorted(LENS_PRESETS))}")
        if self.preset is not None and self.fovy_deg is not None:
            raise ValueError(f"cannot combine preset={self.preset!r} with fovy_deg")
        if self.focal_px is not None and any(v <= 0.0 for v in self.focal_px):
            raise ValueError("focal_px entries must be positive")
        if self.distortion and len(self.distortion) not in (4, 5, 8):
            raise ValueError("distortion must have 4, 5, or 8 OpenCV coefficients")
        if self.depth_range_m[0] <= 0.0 or self.depth_range_m[1] <= self.depth_range_m[0]:
            raise ValueError("depth_range_m must satisfy 0 < min_m < max_m")
        orient_set = [f for f in _ORIENTATION_FIELDS if getattr(self, f) is not None]
        if len(orient_set) > 1:
            raise ValueError(f"specify at most one orientation form, got {', '.join(orient_set)}")
        if self.orientation_xyzw is not None and math.sqrt(sum(v * v for v in self.orientation_xyzw)) <= 1e-12:
            raise ValueError("orientation_xyzw must have non-zero norm")
        if (
            self.pos_m is not None
            and self.look_at_m is not None
            and math.dist(self.pos_m, self.look_at_m) <= 1e-9
        ):
            raise ValueError("look_at_m must be distinct from pos_m")
        return self


class CameraRig(Model):
    """Portable multi-camera override/config file (`cameras.toml` or JSON)."""

    version: Literal[1] = 1
    replace: bool = False
    cameras: dict[str, CameraSpec] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _valid_names(self) -> Self:
        for name in self.cameras:
            if not name or any(ch.isspace() for ch in name):
                raise ValueError(f"camera name {name!r} must be non-empty without whitespace")
        return self


@dataclass(frozen=True)
class ResolvedIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    fovx_deg: float
    fovy_deg: float
    fovd_deg: float

    @property
    def focal_px(self) -> list[float]:
        return [self.fx, self.fy]

    @property
    def principal_px(self) -> list[float]:
        return [self.cx, self.cy]


@dataclass(frozen=True)
class ResolvedCamera:
    name: str
    role: Literal["robot", "spectator"]
    parent_frame: str
    position_m: list[float]
    orientation_xyzw: list[float]
    mujoco_quat_wxyz: list[float]
    intrinsics: ResolvedIntrinsics
    calibration: CalibrationStatus
    depth: bool
    depth_range_m: tuple[float, float]
    distortion: list[float]
    preset: str | None = None
    reprojection_error_px: float | None = None
    device: CameraDevice | None = None
    look_at_m: list[float] | None = None
    roll_deg: float = 0.0

    def to_camera_spec(self) -> CameraSpec:
        data: dict[str, Any] = {
            "enabled": True,
            "role": self.role,
            "parent_frame": self.parent_frame,
            "pos_m": [round(v, 6) for v in self.position_m],
            "resolution": [self.intrinsics.width, self.intrinsics.height],
            "calibration": self.calibration,
            "depth": self.depth,
            "depth_range_m": [round(self.depth_range_m[0], 4), round(self.depth_range_m[1], 4)],
        }
        if self.look_at_m is not None:
            data["look_at_m"] = [round(v, 6) for v in self.look_at_m]
            if abs(self.roll_deg) > 1e-6:
                data["roll_deg"] = round(self.roll_deg, 3)
        else:
            data["orientation_xyzw"] = [round(v, 6) for v in self.orientation_xyzw]
        if self.calibration == "calibrated":
            data["focal_px"] = [round(self.intrinsics.fx, 3), round(self.intrinsics.fy, 3)]
            data["principal_px"] = [round(self.intrinsics.cx, 3), round(self.intrinsics.cy, 3)]
            if self.distortion:
                data["distortion"] = [round(v, 6) for v in self.distortion]
            if self.reprojection_error_px is not None:
                data["reprojection_error_px"] = round(self.reprojection_error_px, 4)
        elif self.preset is not None:
            data["preset"] = self.preset
        elif (
            abs(self.intrinsics.fx - self.intrinsics.fy) < 1e-3
            and abs(self.intrinsics.cx - self.intrinsics.width / 2.0) < 1e-3
            and abs(self.intrinsics.cy - self.intrinsics.height / 2.0) < 1e-3
        ):
            data["fovy_deg"] = round(self.intrinsics.fovy_deg, 3)
        else:
            data["focal_px"] = [round(self.intrinsics.fx, 3), round(self.intrinsics.fy, 3)]
            data["principal_px"] = [round(self.intrinsics.cx, 3), round(self.intrinsics.cy, 3)]
        if self.device is not None:
            data["device"] = self.device
        return CameraSpec.model_validate(data)


@dataclass(frozen=True)
class VisibilityReport:
    camera: str
    visible: bool
    in_fov: bool
    in_front: bool
    occluded: bool
    in_depth_range: bool
    pixel_uv: list[float] | None
    depth_m: float | None
    margin_px: float | None
    occluder: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera": self.camera,
            "visible": self.visible,
            "in_fov": self.in_fov,
            "in_front": self.in_front,
            "occluded": self.occluded,
            "in_depth_range": self.in_depth_range,
            "pixel_uv": [round(v, 1) for v in self.pixel_uv] if self.pixel_uv is not None else None,
            "depth_m": round(self.depth_m, 4) if self.depth_m is not None else None,
            "margin_px": round(self.margin_px, 1) if self.margin_px is not None else None,
            "occluder": self.occluder,
            "reason": self.reason,
        }


def resolve_intrinsics(spec: CameraSpec) -> ResolvedIntrinsics:
    w, h = tuple(spec.resolution) if spec.resolution is not None else DEFAULT_RESOLUTION
    if spec.focal_px is not None:
        fx, fy = float(spec.focal_px[0]), float(spec.focal_px[1])
    elif spec.preset is not None:
        fx, fy = LENS_PRESETS[spec.preset].focal_for_resolution(w, h)
    else:
        fovy = spec.fovy_deg if spec.fovy_deg is not None else DEFAULT_FOVY_DEG
        fx = fy = (h / 2.0) / math.tan(math.radians(fovy) / 2.0)
    cx, cy = (float(spec.principal_px[0]), float(spec.principal_px[1])) if spec.principal_px else (w / 2.0, h / 2.0)
    fovx_deg = math.degrees(math.atan(cx / fx) + math.atan((w - cx) / fx))
    fovy_deg = math.degrees(math.atan(cy / fy) + math.atan((h - cy) / fy))
    fovd_deg = 2.0 * math.degrees(math.atan(math.hypot(w / 2.0, h / 2.0) / math.sqrt(fx * fy)))
    return ResolvedIntrinsics(w, h, fx, fy, cx, cy, fovx_deg, fovy_deg, fovd_deg)


def resolve_camera(name: str, spec: CameraSpec) -> ResolvedCamera:
    if not spec.enabled:
        raise ValueError(f"camera {name!r} is disabled")
    if spec.pos_m is None:
        raise ValueError(f"camera {name!r} requires pos_m")
    pos = [float(v) for v in spec.pos_m]
    look_at: list[float] | None = None
    if spec.orientation_xyzw is not None:
        norm = math.sqrt(sum(v * v for v in spec.orientation_xyzw))
        q_opt = [float(v) / norm for v in spec.orientation_xyzw]
    elif spec.euler_deg is not None:
        q_opt = euler_xyz_deg_to_xyzw(spec.euler_deg)
    elif spec.look_at_m is not None:
        q_opt = look_at_optical_xyzw(pos, spec.look_at_m, roll_deg=spec.roll_deg)
        look_at = [float(v) for v in spec.look_at_m]
    else:
        q_opt = [0.0, 0.0, 0.0, 1.0]

    intr = resolve_intrinsics(spec)
    preset_obj = LENS_PRESETS[spec.preset] if spec.preset is not None else None
    depth = preset_obj.default_depth if (preset_obj and "depth" not in spec.model_fields_set) else spec.depth
    depth_range = (
        preset_obj.depth_range_m
        if (preset_obj and "depth_range_m" not in spec.model_fields_set)
        else (float(spec.depth_range_m[0]), float(spec.depth_range_m[1]))
    )
    return ResolvedCamera(
        name=name,
        role=spec.role,
        parent_frame=spec.parent_frame,
        position_m=pos,
        orientation_xyzw=q_opt,
        mujoco_quat_wxyz=optical_xyzw_to_mujoco_wxyz(q_opt),
        intrinsics=intr,
        calibration=spec.calibration,
        depth=depth,
        depth_range_m=depth_range,
        distortion=list(spec.distortion),
        preset=spec.preset,
        reprojection_error_px=spec.reprojection_error_px,
        device=spec.device,
        look_at_m=look_at,
        roll_deg=spec.roll_deg,
    )


def frustum_corners_optical(
    intrinsics: ResolvedIntrinsics,
    near_m: float = 0.08,
    far_m: float = 0.65,
) -> tuple[list[list[float]], list[list[float]]]:
    """Exact 4 near-plane and 4 far-plane corners in optical camera frame (+X right, +Y down, +Z forward)."""
    w, h = float(intrinsics.width), float(intrinsics.height)
    near_pts: list[list[float]] = []
    far_pts: list[list[float]] = []
    for u, v in ((0.0, 0.0), (w, 0.0), (w, h), (0.0, h)):
        rx, ry = (u - intrinsics.cx) / intrinsics.fx, (v - intrinsics.cy) / intrinsics.fy
        near_pts.append([rx * near_m, ry * near_m, near_m])
        far_pts.append([rx * far_m, ry * far_m, far_m])
    return near_pts, far_pts


# --------------------------------------------------------------------------
# Loading, Merging & TOML Serialization
# --------------------------------------------------------------------------


def load_camera_rig(path: Path) -> tuple[CameraRig, str]:
    target = Path(path).expanduser().resolve()
    try:
        raw = target.read_bytes()
    except FileNotFoundError:
        raise StartupError(f"camera config file not found: {target}") from None
    except OSError as error:
        raise StartupError(f"cannot read camera config {target}: {error.strerror}") from None
    try:
        text = raw.decode("utf-8")
        data = json.loads(text) if target.suffix.lower() == ".json" else tomllib.loads(text)
        rig = CameraRig.model_validate(data)
    except (UnicodeDecodeError, json.JSONDecodeError, tomllib.TOMLDecodeError, ValidationError) as error:
        raise StartupError(f"invalid camera config {target}: {error}") from None
    return rig, hashlib.sha256(raw).hexdigest()[:12]


def camera_rig_from_calibration(calibration: RobotCalibration) -> CameraRig:
    """Convert legacy `RobotCalibration.cameras` entries into a mergeable `CameraRig`."""
    return CameraRig(
        cameras={
            name: CameraSpec(
                parent_frame=cal.parent_frame,
                pos_m=list(cal.position_m),
                orientation_xyzw=list(cal.orientation_xyzw),
                focal_px=list(cal.focal_px),
                principal_px=list(cal.principal_px),
                calibration="calibrated",
                reprojection_error_px=cal.reprojection_error_px,
            )
            for name, cal in calibration.cameras.items()
        }
    )


def _merge_spec(base: CameraSpec, overlay: CameraSpec) -> CameraSpec:
    if not overlay.enabled:
        return overlay
    merged = base.model_dump()
    fields = set(overlay.model_fields_set)
    if fields & set(_ORIENTATION_FIELDS):
        for key in _ORIENTATION_FIELDS:
            merged[key] = None
    if fields & {"preset", "fovy_deg"}:
        for key in ("preset", "fovy_deg", "focal_px", "principal_px"):
            merged[key] = None
    elif "focal_px" in fields:
        merged["fovy_deg"] = None
        if "preset" not in fields:
            merged["preset"] = None
    over_dump = overlay.model_dump()
    for key in fields:
        merged[key] = over_dump[key]
    return CameraSpec.model_validate(merged)


def merge_camera_rigs(base: CameraRig, overlay: CameraRig) -> CameraRig:
    if overlay.replace:
        return CameraRig(replace=True, cameras={k: v for k, v in overlay.cameras.items() if v.enabled})
    merged = dict(base.cameras)
    for name, spec in overlay.cameras.items():
        if not spec.enabled:
            merged.pop(name, None)
        elif name in merged:
            merged[name] = _merge_spec(merged[name], spec)
        else:
            merged[name] = spec
    return CameraRig(replace=base.replace, cameras=merged)


def _toml_val(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        text = f"{value:.6f}".rstrip("0").rstrip(".")
        return f"{text}.0" if "." not in text else text
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_val(v) for v in value) + "]"
    raise TypeError(f"unsupported TOML value: {value!r}")


def dumps_camera_rig_toml(rig: CameraRig, *, header_comment: str | None = None) -> str:
    header = header_comment or "Portable homunculus camera config (MuJoCo, Studio, custom forks, and real robots)"
    lines = [f"# {line}" for line in header.strip().splitlines()]
    lines.append(f"version = {rig.version}")
    if rig.replace:
        lines.append("replace = true")
    lines.append("")
    for name, spec in rig.cameras.items():
        key = name if all(ch.isalnum() or ch in ("_", "-") for ch in name) else json.dumps(name)
        lines.append(f"[cameras.{key}]")
        if not spec.enabled:
            lines.extend(["enabled = false", ""])
            continue
        dump = spec.model_dump(exclude_none=True)
        dev = dump.pop("device", None)
        for field_name in (
            "role",
            "parent_frame",
            "pos_m",
            "look_at_m",
            "euler_deg",
            "orientation_xyzw",
            "roll_deg",
            "resolution",
            "preset",
            "fovy_deg",
            "focal_px",
            "principal_px",
            "distortion",
            "calibration",
            "reprojection_error_px",
            "depth",
            "depth_range_m",
        ):
            if field_name not in dump:
                continue
            val = dump[field_name]
            if (field_name == "roll_deg" and abs(val) < 1e-6) or (field_name == "distortion" and not val):
                continue
            if field_name == "calibration" and val == "nominal":
                continue
            if field_name == "depth" and not val:
                continue
            if field_name == "depth_range_m" and not dump.get("depth"):
                continue
            lines.append(f"{field_name} = {_toml_val(val)}")
        if dev is not None:
            lines.extend(["", f"[cameras.{key}.device]"])
            for dk, dv in dev.items():
                if dv is not None and not (dk in ("rotate_deg", "trim_bottom_px") and dv == 0):
                    lines.append(f"{dk} = {_toml_val(dv)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def save_camera_rig(rig: CameraRig, path: Path, *, header_comment: str | None = None) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    text = (
        rig.model_dump_json(indent=2) + "\n"
        if target.suffix.lower() == ".json"
        else dumps_camera_rig_toml(rig, header_comment=header_comment)
    )
    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(target)
    return target


# --------------------------------------------------------------------------
# Visibility, MuJoCo 4.0 Bridge & Sim-over-Real Overlay
# --------------------------------------------------------------------------


def check_point_visibility(
    point_world_m: Sequence[float],
    camera_name: str,
    image: CameraImage,
    *,
    transforms: Sequence[FrameTransform] = (),
    depth_range_m: tuple[float, float] = (0.05, 10.0),
    raycast_fn: Callable[[Sequence[float], Sequence[float]], tuple[float, str | None]] | None = None,
    occlusion_margin_m: float = 0.025,
) -> VisibilityReport:
    if image.calibration == "uncalibrated" or image.camera_pose is None:
        return VisibilityReport(camera_name, False, False, False, False, False, None, None, None, None, "uncalibrated")
    try:
        u, v, z = project(point_world_m, image, transforms=transforms, frame_id="world")
    except RobotError:
        return VisibilityReport(
            camera_name, False, False, False, False, False, None, None, None, None, "behind camera"
        )

    margin_px = min(u, v, image.width - u, image.height - v)
    in_fov = margin_px >= 0.0
    in_depth_range = depth_range_m[0] <= z <= depth_range_m[1]

    cam_origin = list(image.camera_pose.position_m)
    if image.camera_pose.frame_id != "world":
        tf, _ = resolve_transform(transforms, image.camera_pose.frame_id, "world")
        cam_origin, _ = compose_tf(tf.position_m, tf.orientation_xyzw, cam_origin, [0.0, 0.0, 0.0, 1.0])

    occluded, occluder = False, None
    if in_fov and raycast_fn is not None:
        delta = [float(point_world_m[i]) - cam_origin[i] for i in range(3)]
        dist = math.hypot(*delta)
        if dist > 1e-6:
            hit_dist, hit_name = raycast_fn(cam_origin, [d / dist for d in delta])
            if 0.0 < hit_dist < dist - occlusion_margin_m:
                occluded, occluder = True, hit_name

    if not in_fov:
        horiz = "left" if u < 0 else ("right" if u > image.width else "")
        vert = "above" if v < 0 else ("below" if v > image.height else "")
        side = " ".join(p for p in (horiz, vert) if p)
        reason = f"out of FOV ({side or 'outside'})"
    elif occluded:
        reason = f"occluded by {occluder or 'geometry'}"
    elif not in_depth_range:
        if z < depth_range_m[0]:
            reason = f"too close ({z:.2f} m < {depth_range_m[0]:.2f} m)"
        else:
            reason = f"beyond range ({z:.2f} m)"
    else:
        reason = "clear"

    return VisibilityReport(
        camera_name,
        in_fov and not occluded and in_depth_range,
        in_fov,
        True,
        occluded,
        in_depth_range,
        [u, v],
        z,
        margin_px,
        occluder,
        reason,
    )


def camera_resolution_for_model(model: Any, cam_id: int) -> tuple[int, int]:
    """Return `(width, height)` for `cam_id` (MuJoCo initializes unspecified XML resolutions to `[1, 1]`)."""
    w, h = int(model.cam_resolution[cam_id, 0]), int(model.cam_resolution[cam_id, 1])
    if w > 0 and h > 0 and (w > 1 or h > 1):
        return w, h
    offw = int(model.vis.global_.offwidth) or DEFAULT_RESOLUTION[0]
    offh = int(model.vis.global_.offheight) or DEFAULT_RESOLUTION[1]
    return offw, offh


def read_mujoco_intrinsics(model: Any, cam_id: int, width: int, height: int) -> tuple[list[float], list[float]]:
    if model.cam_sensorsize[cam_id].any():
        sx, sy = float(model.cam_sensorsize[cam_id, 0]), float(model.cam_sensorsize[cam_id, 1])
        fx_m, fy_m, px_m, py_m = (float(v) for v in model.cam_intrinsic[cam_id])
        return (
            [fx_m * (width / sx), fy_m * (height / sy)],
            [width / 2.0 - px_m * (width / sx), height / 2.0 - py_m * (height / sy)],
        )
    focal = height / 2.0 / math.tan(math.radians(float(model.cam_fovy[cam_id])) / 2.0)
    return [focal, focal], [width / 2.0, height / 2.0]


def mujoco_camera_world_optical_pose(data: Any, cam_id: int) -> tuple[list[float], list[float]]:
    import numpy as np

    pos = [float(v) for v in data.cam_xpos[cam_id]]
    rot_opt = np.asarray(data.cam_xmat[cam_id], dtype=float).reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    return pos, mat3_to_xyzw(rot_opt.tolist())


def extract_cameras_from_model(
    model: Any,
    *,
    robot_cameras: Sequence[str] | None = None,
    resolved_meta: Mapping[str, ResolvedCamera] | None = None,
) -> CameraRig:
    import mujoco

    robot_set = set(robot_cameras) if robot_cameras is not None else None
    out: dict[str, CameraSpec] = {}
    for cid in range(model.ncam):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cid)
        if not name:
            continue
        if resolved_meta and name in resolved_meta:
            out[name] = resolved_meta[name].to_camera_spec()
            continue
        body_id = int(model.cam_bodyid[cid])
        w, h = camera_resolution_for_model(model, cid)
        focal_px, principal_px = read_mujoco_intrinsics(model, cid, w, h)
        spec_dict: dict[str, Any] = {
            "role": "robot" if (robot_set is None or name in robot_set) else "spectator",
            "parent_frame": "world" if body_id == 0 else (model.body(body_id).name or "world"),
            "pos_m": [round(float(v), 6) for v in model.cam_pos[cid]],
            "orientation_xyzw": [round(v, 6) for v in mujoco_wxyz_to_optical_xyzw(model.cam_quat[cid])],
            "resolution": [w, h],
            "calibration": "sim_exact",
        }
        if model.cam_sensorsize[cid].any():
            spec_dict["focal_px"] = [round(v, 3) for v in focal_px]
            spec_dict["principal_px"] = [round(v, 3) for v in principal_px]
        else:
            spec_dict["fovy_deg"] = round(float(model.cam_fovy[cid]), 3)
        out[name] = CameraSpec.model_validate(spec_dict)
    return CameraRig(cameras=out)


def apply_cameras_to_spec(
    spec: Any,
    camera_rig: CameraRig,
    *,
    base_robot_cameras: Sequence[str] = (),
) -> dict[str, ResolvedCamera]:
    """Apply a portable `CameraRig` onto any MuJoCo `MjSpec` before `spec.compile()`."""
    if camera_rig.replace:
        for existing in list(spec.cameras):
            spec.delete(existing)

    need_existing = {
        name
        for name, cspec in camera_rig.cameras.items()
        if cspec.enabled
        and cspec.pos_m is None
        and spec.camera(name) is not None
        and bool(cspec.model_fields_set - {"role", "enabled", "device"})
    }
    existing_specs = (
        extract_cameras_from_model(spec.compile(), robot_cameras=base_robot_cameras).cameras if need_existing else {}
    )

    resolved_out: dict[str, ResolvedCamera] = {}
    max_w = int(spec.visual.global_.offwidth) or DEFAULT_RESOLUTION[0]
    max_h = int(spec.visual.global_.offheight) or DEFAULT_RESOLUTION[1]
    for name, raw_spec in camera_rig.cameras.items():
        existing_cam = spec.camera(name)
        if not raw_spec.enabled:
            if existing_cam is not None:
                spec.delete(existing_cam)
            continue
        if raw_spec.pos_m is None:
            if existing_cam is None:
                existing_names = [cam.name for cam in spec.cameras if cam.name]
                raise StartupError(f"the model has no camera named {name!r}; it has {existing_names}")
            if name not in existing_specs:
                continue  # pure role/device marker on an existing XML camera
        effective = _merge_spec(existing_specs[name], raw_spec) if name in existing_specs else raw_spec
        try:
            resolved = resolve_camera(name, effective)
        except ValueError as error:
            raise StartupError(f"camera {name!r}: {error}") from None
        parent_body = spec.worldbody if resolved.parent_frame == "world" else spec.body(resolved.parent_frame)
        if parent_body is None:
            raise StartupError(f"camera {name!r} mounts on unknown body {resolved.parent_frame!r}")
        if existing_cam is not None:
            spec.delete(existing_cam)
        cam = parent_body.add_camera(name=name, pos=resolved.position_m, quat=resolved.mujoco_quat_wxyz)
        intr = resolved.intrinsics
        cam.resolution = [intr.width, intr.height]
        cam.sensor_size = [intr.width * MUJOCO_PIXEL_PITCH_M, intr.height * MUJOCO_PIXEL_PITCH_M]
        cam.focal_pixel = [intr.fx, intr.fy]
        cam.principal_pixel = [intr.width / 2.0 - intr.cx, intr.height / 2.0 - intr.cy]
        max_w, max_h = max(max_w, intr.width), max(max_h, intr.height)
        resolved_out[name] = resolved
    spec.visual.global_.offwidth, spec.visual.global_.offheight = max_w, max_h
    return resolved_out


def update_live_camera(model: Any, data: Any, name: str, resolved: ResolvedCamera, *, cam_id: int | None = None) -> int:
    import mujoco

    cid = int(cam_id) if cam_id is not None else int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name))
    if cid < 0 or cid >= model.ncam:
        raise RobotError("unsupported_sensor", f"no camera named {name!r} in compiled model")
    parent_bid = (
        0
        if resolved.parent_frame == "world"
        else int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, resolved.parent_frame))
    )
    if parent_bid < 0:
        raise RobotError("invalid_request", f"unknown parent_frame body {resolved.parent_frame!r}")
    intr = resolved.intrinsics
    model.cam_bodyid[cid] = parent_bid
    model.cam_pos[cid] = resolved.position_m
    model.cam_quat[cid] = resolved.mujoco_quat_wxyz
    model.cam_resolution[cid] = [intr.width, intr.height]
    model.cam_sensorsize[cid] = [intr.width * MUJOCO_PIXEL_PITCH_M, intr.height * MUJOCO_PIXEL_PITCH_M]
    model.cam_intrinsic[cid] = [
        intr.fx * MUJOCO_PIXEL_PITCH_M,
        intr.fy * MUJOCO_PIXEL_PITCH_M,
        (intr.width / 2.0 - intr.cx) * MUJOCO_PIXEL_PITCH_M,
        (intr.height / 2.0 - intr.cy) * MUJOCO_PIXEL_PITCH_M,
    ]
    model.cam_fovy[cid] = intr.fovy_deg
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), intr.width)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), intr.height)
    mujoco.mj_camlight(model, data)
    return cid


def render_sim_over_real_overlay(
    real_image_bytes: bytes,
    rig_folder: Path,
    camera_name: str,
    joint_positions: Mapping[str, float],
    *,
    cameras_path: Path | CameraRig | None = None,
    scene: Path | None = None,
    alpha: float = 0.45,
) -> tuple[bytes, dict[str, Any]]:
    """Render the MuJoCo body at `joint_positions` and blend cyan sim edges over a real photo."""
    import numpy as np
    from PIL import Image

    from .backends.mujoco import MujocoBackend
    from .studio_host import ManualClock

    with MujocoBackend(ManualClock(), rig_folder, scene=scene, cameras=cameras_path, clock_mode="stepped") as backend:
        frames = backend.render_at_joints(camera_name, joint_positions)

    rgb_frame = next((f for f in frames if f.image.kind == "rgb"), None)
    if rgb_frame is None:
        raise StartupError(f"camera {camera_name!r} returned no RGB frame")

    sim_img = Image.open(io.BytesIO(rgb_frame.data)).convert("RGB")
    real_img = Image.open(io.BytesIO(real_image_bytes)).convert("RGB")
    if real_img.size != sim_img.size:
        real_img = real_img.resize(sim_img.size, Image.Resampling.BILINEAR)

    sim_arr = np.asarray(sim_img, dtype=np.float32)
    blend = (1.0 - alpha) * np.asarray(real_img, dtype=np.float32) + alpha * sim_arr
    gray = 0.299 * sim_arr[:, :, 0] + 0.587 * sim_arr[:, :, 1] + 0.114 * sim_arr[:, :, 2]
    gx, gy = np.zeros_like(gray), np.zeros_like(gray)
    gx[:, 1:-1] = np.abs(gray[:, 2:] - gray[:, :-2])
    gy[1:-1, :] = np.abs(gray[2:, :] - gray[:-2, :])
    edge = (gx + gy) > 28.0
    blend[edge] = (35.0, 240.0, 255.0)

    out_buf = io.BytesIO()
    Image.fromarray(np.clip(blend, 0, 255).astype(np.uint8), mode="RGB").save(out_buf, format="JPEG", quality=92)
    return out_buf.getvalue(), {
        "camera": camera_name,
        "width": rgb_frame.image.width,
        "height": rgb_frame.image.height,
        "focal_px": rgb_frame.image.focal_px,
        "principal_px": rgb_frame.image.principal_px,
    }
