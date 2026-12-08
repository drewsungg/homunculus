"""Unified, portable camera configuration, pinhole optics math, MuJoCo injection, and visibility checks.

Owns one invariant for the entire homunculus ecosystem (MuJoCo sim, Studio, custom forks, and physical robots):
  - Every camera is specified once in a portable TOML/JSON `CameraRig` using ergonomic placement
    (`pos_m` + `look_at_m`, spherical orbit around a point, `euler_deg`, canonical optical `orientation_xyzw`,
    or MuJoCo `mujoco_quat_wxyz`) and optics (sensor `preset`, `fovy_deg`, `fovx_deg`, `fovd_deg`, or exact
    calibrated `focal_px` / `principal_px` / `distortion`).
  - All placement and optics forms normalize to the single canonical optical camera frame
    (+X right in image, +Y down in image, +Z forward out of lens) and exact pinhole matrix K = (W, H, fx, fy, cx, cy).
  - Pure-Python at import time (no top-level MuJoCo or NumPy dependency); MuJoCo helpers import `mujoco` lazily.
"""

from __future__ import annotations

import hashlib
import json
import math
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import Field, ValidationError, model_validator

from .client import default_home
from .kinematics import compose_tf, project, quat_to_mat, resolve_transform, rotate_vec
from .models import CalibrationStatus, CameraImage, FrameTransform, Model, RobotCalibration, RobotError
from .runtime import StartupError

# Arbitrary positive pixel pitch (metres per pixel) used when writing pinhole intrinsics to MuJoCo MjSpec.
# Cancels identically in projection; 1e-5 m/px (10 um) matches typical CMOS sensor scale.
MUJOCO_PIXEL_PITCH_M = 1e-5
DEFAULT_RESOLUTION: tuple[int, int] = (640, 480)
DEFAULT_FOVY_DEG = 58.0


# --------------------------------------------------------------------------
# Real-world sensor / lens presets (native sensor dims + datasheet FOV)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LensPreset:
    """Nominal optical profile of a real camera sensor at its native aspect ratio."""

    name: str
    description: str
    native_width: int
    native_height: int
    native_fovx_deg: float
    native_fovy_deg: float
    default_depth: bool = False
    depth_range_m: tuple[float, float] = (0.10, 5.0)

    def focal_for_resolution(self, width: int, height: int) -> tuple[float, float]:
        """Compute cropped pinhole (fx, fy) in pixels for an arbitrary output (width, height).

        Standard UVC/RealSense sensors aspect-crop the native image to the largest centered rectangle matching
        width/height and then scale uniformly, so downscale = min(native_width / width, native_height / height).
        """
        fx0 = (self.native_width / 2.0) / math.tan(math.radians(self.native_fovx_deg) / 2.0)
        fy0 = (self.native_height / 2.0) / math.tan(math.radians(self.native_fovy_deg) / 2.0)
        scale = min(self.native_width / width, self.native_height / height)
        return fx0 / scale, fy0 / scale


LENS_PRESETS: dict[str, LensPreset] = {
    "realsense_d435i_color": LensPreset(
        name="realsense_d435i_color",
        description="Intel RealSense D435i RGB sensor (69 x 42 deg at 16:9)",
        native_width=1920,
        native_height=1080,
        native_fovx_deg=69.4,
        native_fovy_deg=42.5,
        default_depth=True,
        depth_range_m=(0.20, 3.0),
    ),
    "realsense_d435i_depth": LensPreset(
        name="realsense_d435i_depth",
        description="Intel RealSense D435i stereo depth sensor (87 x 58 deg at 16:9)",
        native_width=1280,
        native_height=720,
        native_fovx_deg=87.0,
        native_fovy_deg=58.0,
        default_depth=True,
        depth_range_m=(0.20, 3.0),
    ),
    "realsense_d405": LensPreset(
        name="realsense_d405",
        description="Intel RealSense D405 close-range wrist RGB-D (87 x 58 deg)",
        native_width=1280,
        native_height=720,
        native_fovx_deg=87.0,
        native_fovy_deg=58.0,
        default_depth=True,
        depth_range_m=(0.07, 0.50),
    ),
    "logitech_c920": LensPreset(
        name="logitech_c920",
        description="Logitech C920 HD Pro webcam (78 deg diagonal at 16:9)",
        native_width=1920,
        native_height=1080,
        native_fovx_deg=70.42,
        native_fovy_deg=43.30,
        default_depth=False,
        depth_range_m=(0.10, 5.0),
    ),
    "logitech_brio": LensPreset(
        name="logitech_brio",
        description="Logitech Brio 4K webcam (90 deg diagonal wide mode at 16:9)",
        native_width=1920,
        native_height=1080,
        native_fovx_deg=82.1,
        native_fovy_deg=52.2,
        default_depth=False,
        depth_range_m=(0.10, 5.0),
    ),
    "arducam_ov9782": LensPreset(
        name="arducam_ov9782",
        description="Arducam OV9782 global-shutter USB wrist camera (~85 x 58 deg)",
        native_width=1280,
        native_height=800,
        native_fovx_deg=85.0,
        native_fovy_deg=58.0,
        default_depth=False,
        depth_range_m=(0.05, 3.0),
    ),
    "usb_90deg": LensPreset(
        name="usb_90deg",
        description="Generic 90 deg diagonal UVC wrist/desk camera (4:3 native)",
        native_width=640,
        native_height=480,
        native_fovx_deg=77.32,
        native_fovy_deg=61.93,
        default_depth=False,
        depth_range_m=(0.05, 5.0),
    ),
    "generic_60deg": LensPreset(
        name="generic_60deg",
        description="Standard 60 deg vertical FOV pinhole camera",
        native_width=640,
        native_height=480,
        native_fovx_deg=75.18,
        native_fovy_deg=60.0,
        default_depth=False,
        depth_range_m=(0.05, 5.0),
    ),
}


# --------------------------------------------------------------------------
# Pure-Python 3D rotation & optics helpers
# --------------------------------------------------------------------------


def _vec_norm(v: Sequence[float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _vec_normalize(v: Sequence[float], name: str = "vector") -> list[float]:
    n = _vec_norm(v)
    if n <= 1e-12:
        raise ValueError(f"{name} must have non-zero length")
    return [v[0] / n, v[1] / n, v[2] / n]


def _vec_cross(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _vec_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def mat3_to_xyzw(m: Sequence[Sequence[float]]) -> list[float]:
    """Convert a 3x3 proper rotation matrix into a unit [x, y, z, w] quaternion."""
    m00, m01, m02 = float(m[0][0]), float(m[0][1]), float(m[0][2])
    m10, m11, m12 = float(m[1][0]), float(m[1][1]), float(m[1][2])
    m20, m21, m22 = float(m[2][0]), float(m[2][1]), float(m[2][2])
    trace = m00 + m11 + m22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return [x / norm, y / norm, z / norm, w / norm]


def _mat3_mul_diag(m: Sequence[Sequence[float]], d: tuple[float, float, float]) -> list[list[float]]:
    return [[m[r][c] * d[c] for c in range(3)] for r in range(3)]


def optical_xyzw_to_mujoco_wxyz(xyzw: Sequence[float]) -> list[float]:
    """Convert canonical optical frame (+X right, +Y down, +Z forward) xyzw to MuJoCo (-Z forward, +Y up) wxyz."""
    rot_opt = quat_to_mat(xyzw)
    rot_mj = _mat3_mul_diag(rot_opt, (1.0, -1.0, -1.0))
    q_mj = mat3_to_xyzw(rot_mj)
    return [q_mj[3], q_mj[0], q_mj[1], q_mj[2]]


def mujoco_wxyz_to_optical_xyzw(wxyz: Sequence[float]) -> list[float]:
    """Convert MuJoCo camera quat wxyz (-Z forward, +Y up) to canonical optical xyzw (+Z forward, +Y down)."""
    xyzw_mj = [float(wxyz[1]), float(wxyz[2]), float(wxyz[3]), float(wxyz[0])]
    rot_mj = quat_to_mat(xyzw_mj)
    rot_opt = _mat3_mul_diag(rot_mj, (1.0, -1.0, -1.0))
    return mat3_to_xyzw(rot_opt)


def euler_xyz_deg_to_xyzw(euler_deg: Sequence[float]) -> list[float]:
    """Convert extrinsic XYZ Euler angles in degrees (Rz @ Ry @ Rx) to unit xyzw quaternion."""
    rx, ry, rz = (math.radians(float(a)) for a in euler_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot = [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]
    return mat3_to_xyzw(rot)


def look_at_optical_xyzw(
    pos_m: Sequence[float],
    look_at_m: Sequence[float],
    *,
    up_axis: Sequence[float] = (0.0, 0.0, 1.0),
    roll_deg: float = 0.0,
) -> list[float]:
    """Build canonical optical orientation_xyzw (+X right, +Y down, +Z toward look_at_m)."""
    forward = [float(look_at_m[i]) - float(pos_m[i]) for i in range(3)]
    z_opt = _vec_normalize(forward, "look_at_m - pos_m")
    up = _vec_normalize([float(v) for v in up_axis], "up_axis")
    if abs(_vec_dot(z_opt, up)) > 0.999:
        up = [0.0, 1.0, 0.0] if abs(z_opt[1]) < 0.9 else [1.0, 0.0, 0.0]
    x_opt = _vec_normalize(_vec_cross(z_opt, up), "camera right axis")
    y_opt = _vec_normalize(_vec_cross(z_opt, x_opt), "camera down axis")
    if abs(roll_deg) > 1e-12:
        rad = math.radians(float(roll_deg))
        cr, sr = math.cos(rad), math.sin(rad)
        x_rot = [x_opt[i] * cr + y_opt[i] * sr for i in range(3)]
        y_rot = [-x_opt[i] * sr + y_opt[i] * cr for i in range(3)]
        x_opt, y_opt = x_rot, y_rot
    rot = [
        [x_opt[0], y_opt[0], z_opt[0]],
        [x_opt[1], y_opt[1], z_opt[1]],
        [x_opt[2], y_opt[2], z_opt[2]],
    ]
    return mat3_to_xyzw(rot)


def spherical_to_pos_and_optical_xyzw(
    around_m: Sequence[float],
    distance_m: float,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 30.0,
    *,
    roll_deg: float = 0.0,
) -> tuple[list[float], list[float]]:
    """Compute camera position and optical orientation_xyzw orbiting `around_m`."""
    az = math.radians(float(azimuth_deg))
    el = math.radians(float(elevation_deg))
    pos = [
        float(around_m[0]) + distance_m * math.cos(el) * math.cos(az),
        float(around_m[1]) + distance_m * math.cos(el) * math.sin(az),
        float(around_m[2]) + distance_m * math.sin(el),
    ]
    return pos, look_at_optical_xyzw(pos, around_m, roll_deg=roll_deg)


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
# Portable CameraRig / CameraSpec Pydantic Models
# --------------------------------------------------------------------------


class CameraDevice(Model):
    """Physical hardware capture binding (ignored by simulation backends, consumed by real robots)."""

    driver: Literal["avfoundation", "v4l2", "opencv", "realsense", "rtsp"] = "avfoundation"
    source: str = "0"
    fps: int = Field(default=30, gt=0, le=240)
    capture_resolution: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None
    rotate_deg: Literal[0, 90, 180, 270] = 0
    trim_bottom_px: int = Field(default=0, ge=0)
    quality: int = Field(default=5, ge=1, le=31)

    @model_validator(mode="after")
    def _valid_capture_res(self) -> Self:
        if self.capture_resolution is not None and any(v <= 0 for v in self.capture_resolution):
            raise ValueError("capture_resolution width and height must be positive integers")
        return self


_ORIENTATION_FIELDS = ("orientation_xyzw", "mujoco_quat_wxyz", "euler_deg", "look_at_m")
_OPTICS_NOMINAL_FIELDS = ("preset", "fovy_deg", "fovx_deg", "fovd_deg")


class CameraSpec(Model):
    """One portable camera specification consumable by MuJoCo, Studio, custom forks, and real robots."""

    enabled: bool = True
    role: Literal["robot", "spectator"] = "robot"
    parent_frame: str = Field(default="world", min_length=1)

    # Placement (ergonomic forms; all resolve to canonical optical pose in parent_frame)
    pos_m: Annotated[list[float], Field(min_length=3, max_length=3)] | None = None
    orientation_xyzw: Annotated[list[float], Field(min_length=4, max_length=4)] | None = None
    mujoco_quat_wxyz: Annotated[list[float], Field(min_length=4, max_length=4)] | None = None
    euler_deg: Annotated[list[float], Field(min_length=3, max_length=3)] | None = None
    look_at_m: Annotated[list[float], Field(min_length=3, max_length=3)] | None = None
    up_axis: Annotated[list[float], Field(min_length=3, max_length=3)] = Field(default_factory=lambda: [0.0, 0.0, 1.0])
    roll_deg: float = 0.0

    # Spherical tripod placement around a target point
    around_m: Annotated[list[float], Field(min_length=3, max_length=3)] | None = None
    distance_m: float | None = Field(default=None, gt=0.0)
    azimuth_deg: float = 0.0
    elevation_deg: float = Field(default=30.0, gt=-89.9, lt=89.9)

    # Optics: resolution + nominal (preset / fovy / fovx / fovd) OR calibrated (focal_px / principal_px / distortion)
    resolution: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None
    preset: str | None = None
    fovy_deg: float | None = Field(default=None, gt=0.0, lt=180.0)
    fovx_deg: float | None = Field(default=None, gt=0.0, lt=180.0)
    fovd_deg: float | None = Field(default=None, gt=0.0, lt=180.0)
    focal_px: Annotated[list[float], Field(min_length=2, max_length=2)] | None = None
    principal_px: Annotated[list[float], Field(min_length=2, max_length=2)] | None = None
    distortion: list[float] = Field(default_factory=list)
    calibration: CalibrationStatus = "nominal"
    reprojection_error_px: float | None = Field(default=None, ge=0.0)

    # Depth & physical camera housing
    depth: bool = False
    depth_range_m: Annotated[list[float], Field(min_length=2, max_length=2)] = Field(
        default_factory=lambda: [0.10, 5.0]
    )
    housing_box_m: Annotated[list[float], Field(min_length=3, max_length=3)] | None = None

    # Physical device binding (used by real hardware backends)
    device: CameraDevice | None = None

    @model_validator(mode="after")
    def _validate_spec(self) -> Self:
        if not self.enabled:
            return self
        # Check finite numbers
        for field_name in (
            "pos_m",
            "orientation_xyzw",
            "mujoco_quat_wxyz",
            "euler_deg",
            "look_at_m",
            "up_axis",
            "around_m",
            "focal_px",
            "principal_px",
            "distortion",
            "depth_range_m",
            "housing_box_m",
        ):
            val = getattr(self, field_name)
            if val is not None and any(not math.isfinite(x) for x in val):
                raise ValueError(f"{field_name} values must be finite")
        if any(not math.isfinite(x) for x in (self.roll_deg, self.azimuth_deg, self.elevation_deg)):
            raise ValueError("angle fields must be finite")
        if self.resolution is not None and any(v <= 0 for v in self.resolution):
            raise ValueError("resolution [width, height] must contain positive integers")
        if self.preset is not None and self.preset not in LENS_PRESETS:
            known = ", ".join(sorted(LENS_PRESETS))
            raise ValueError(f"unknown camera preset {self.preset!r}; known presets: {known}")
        if self.focal_px is not None and any(v <= 0.0 for v in self.focal_px):
            raise ValueError("focal_px entries must be positive")
        if self.distortion and len(self.distortion) not in (4, 5, 8):
            raise ValueError("distortion must have 4, 5, or 8 OpenCV coefficients")
        if self.depth_range_m[0] <= 0.0 or self.depth_range_m[1] <= self.depth_range_m[0]:
            raise ValueError("depth_range_m must satisfy 0 < min_m < max_m")
        if self.housing_box_m is not None and any(v <= 0.0 for v in self.housing_box_m):
            raise ValueError("housing_box_m dimensions must be positive")

        # Mutually exclusive placement forms
        orient_set = [name for name in _ORIENTATION_FIELDS if getattr(self, name) is not None]
        if len(orient_set) > 1:
            raise ValueError(f"specify at most one orientation form, got {', '.join(orient_set)}")
        if (self.around_m is None) != (self.distance_m is None):
            raise ValueError("spherical placement requires both around_m and distance_m")
        if self.around_m is not None and (self.pos_m is not None or orient_set):
            raise ValueError("cannot combine spherical around_m/distance_m with pos_m or explicit orientation")
        if self.orientation_xyzw is not None and math.sqrt(sum(v * v for v in self.orientation_xyzw)) <= 1e-12:
            raise ValueError("orientation_xyzw must have non-zero norm")
        if self.mujoco_quat_wxyz is not None and math.sqrt(sum(v * v for v in self.mujoco_quat_wxyz)) <= 1e-12:
            raise ValueError("mujoco_quat_wxyz must have non-zero norm")
        if (
            self.pos_m is not None
            and self.look_at_m is not None
            and _vec_norm([self.look_at_m[i] - self.pos_m[i] for i in range(3)]) <= 1e-9
        ):
            raise ValueError("look_at_m must be distinct from pos_m")

        # Mutually exclusive nominal FOV specs (note: focal_px may coexist with preset for provenance)
        fov_set = [name for name in ("fovy_deg", "fovx_deg", "fovd_deg") if getattr(self, name) is not None]
        if len(fov_set) > 1:
            raise ValueError(f"specify at most one of fovy_deg, fovx_deg, fovd_deg (got {', '.join(fov_set)})")
        if self.preset is not None and fov_set:
            raise ValueError(f"cannot combine preset={self.preset!r} with {', '.join(fov_set)}")
        return self


class CameraRig(Model):
    """Portable multi-camera definition file (`cameras.toml` / JSON) shared across sim, Studio, and real robots."""

    version: Literal[1] = 1
    replace: bool = False
    cameras: dict[str, CameraSpec] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _valid_names(self) -> Self:
        for name in self.cameras:
            if not name or any(ch.isspace() for ch in name):
                raise ValueError(f"camera name {name!r} must be non-empty without whitespace")
        return self


# --------------------------------------------------------------------------
# Resolved Camera / Intrinsics / Visibility Dataclasses
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedIntrinsics:
    """Canonical undistorted pinhole intrinsics K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]."""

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

    def to_mujoco_params(self) -> dict[str, Any]:
        """Exact MuJoCo 4.0 MjsCamera attributes matching this pinhole matrix to < 0.5 px."""
        return {
            "resolution": [self.width, self.height],
            "sensor_size": [self.width * MUJOCO_PIXEL_PITCH_M, self.height * MUJOCO_PIXEL_PITCH_M],
            "focal_pixel": [self.fx, self.fy],
            "principal_pixel": [self.width / 2.0 - self.cx, self.height / 2.0 - self.cy],
        }


@dataclass(frozen=True)
class ResolvedCamera:
    """Fully normalized camera pose + intrinsics ready for any simulation or real backend."""

    name: str
    role: Literal["robot", "spectator"]
    parent_frame: str
    position_m: list[float]
    orientation_xyzw: list[float]  # optical (+X right, +Y down, +Z forward) in parent_frame
    mujoco_quat_wxyz: list[float]  # MuJoCo (-Z forward, +Y up) in parent_frame
    intrinsics: ResolvedIntrinsics
    calibration: CalibrationStatus
    depth: bool
    depth_range_m: tuple[float, float]
    distortion: list[float]
    preset: str | None = None
    reprojection_error_px: float | None = None
    housing_box_m: list[float] | None = None
    device: CameraDevice | None = None
    look_at_m: list[float] | None = None
    roll_deg: float = 0.0

    def to_camera_spec(self) -> CameraSpec:
        """Convert back to a portable CameraSpec (preserving look_at_m when set, else optical orientation)."""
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
        if self.housing_box_m is not None:
            data["housing_box_m"] = [round(v, 5) for v in self.housing_box_m]
        if self.device is not None:
            data["device"] = self.device
        return CameraSpec.model_validate(data)


@dataclass(frozen=True)
class VisibilityReport:
    """Per-camera visibility & occlusion verdict for a 3D target point."""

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


# --------------------------------------------------------------------------
# Optics & Pose Resolution
# --------------------------------------------------------------------------


def resolve_intrinsics(spec: CameraSpec) -> ResolvedIntrinsics:
    """Resolve any nominal or calibrated optics specification into exact (W, H, fx, fy, cx, cy) + FOVs."""
    w, h = tuple(spec.resolution) if spec.resolution is not None else DEFAULT_RESOLUTION
    if spec.focal_px is not None:
        fx, fy = float(spec.focal_px[0]), float(spec.focal_px[1])
    elif spec.preset is not None:
        fx, fy = LENS_PRESETS[spec.preset].focal_for_resolution(w, h)
    elif spec.fovy_deg is not None:
        f = (h / 2.0) / math.tan(math.radians(spec.fovy_deg) / 2.0)
        fx = fy = f
    elif spec.fovx_deg is not None:
        f = (w / 2.0) / math.tan(math.radians(spec.fovx_deg) / 2.0)
        fx = fy = f
    elif spec.fovd_deg is not None:
        diag = math.hypot(w, h)
        f = (diag / 2.0) / math.tan(math.radians(spec.fovd_deg) / 2.0)
        fx = fy = f
    else:
        f = (h / 2.0) / math.tan(math.radians(DEFAULT_FOVY_DEG) / 2.0)
        fx = fy = f

    if spec.principal_px is not None:
        cx, cy = float(spec.principal_px[0]), float(spec.principal_px[1])
    else:
        cx, cy = w / 2.0, h / 2.0

    fovx_deg = math.degrees(math.atan(cx / fx) + math.atan((w - cx) / fx))
    fovy_deg = math.degrees(math.atan(cy / fy) + math.atan((h - cy) / fy))
    fovd_deg = 2.0 * math.degrees(math.atan(math.hypot(w / 2.0, h / 2.0) / math.sqrt(fx * fy)))
    return ResolvedIntrinsics(
        width=w,
        height=h,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        fovx_deg=fovx_deg,
        fovy_deg=fovy_deg,
        fovd_deg=fovd_deg,
    )


def resolve_camera(name: str, spec: CameraSpec) -> ResolvedCamera:
    """Resolve one enabled `CameraSpec` into canonical optical + MuJoCo pose and pinhole intrinsics."""
    if not spec.enabled:
        raise ValueError(f"camera {name!r} is disabled")
    look_at: list[float] | None = None
    if spec.around_m is not None and spec.distance_m is not None:
        pos, q_opt = spherical_to_pos_and_optical_xyzw(
            spec.around_m,
            spec.distance_m,
            spec.azimuth_deg,
            spec.elevation_deg,
            roll_deg=spec.roll_deg,
        )
        look_at = [float(v) for v in spec.around_m]
    else:
        if spec.pos_m is None:
            raise ValueError(f"camera {name!r} must specify pos_m or spherical around_m + distance_m")
        pos = [float(v) for v in spec.pos_m]
        if spec.orientation_xyzw is not None:
            norm = math.sqrt(sum(v * v for v in spec.orientation_xyzw))
            q_opt = [float(v) / norm for v in spec.orientation_xyzw]
        elif spec.mujoco_quat_wxyz is not None:
            q_opt = mujoco_wxyz_to_optical_xyzw(spec.mujoco_quat_wxyz)
        elif spec.euler_deg is not None:
            q_opt = euler_xyz_deg_to_xyzw(spec.euler_deg)
        elif spec.look_at_m is not None:
            q_opt = look_at_optical_xyzw(pos, spec.look_at_m, up_axis=spec.up_axis, roll_deg=spec.roll_deg)
            look_at = [float(v) for v in spec.look_at_m]
        else:
            q_opt = [0.0, 0.0, 0.0, 1.0]

    intr = resolve_intrinsics(spec)
    preset_obj = LENS_PRESETS[spec.preset] if spec.preset is not None else None
    depth = spec.depth
    depth_range = (float(spec.depth_range_m[0]), float(spec.depth_range_m[1]))
    if preset_obj is not None:
        if "depth" not in spec.model_fields_set:
            depth = preset_obj.default_depth
        if "depth_range_m" not in spec.model_fields_set:
            depth_range = preset_obj.depth_range_m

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
        housing_box_m=list(spec.housing_box_m) if spec.housing_box_m is not None else None,
        device=spec.device,
        look_at_m=look_at,
        roll_deg=spec.roll_deg,
    )


def frustum_corners_optical(
    intrinsics: ResolvedIntrinsics,
    near_m: float = 0.08,
    far_m: float = 0.65,
) -> tuple[list[list[float]], list[list[float]]]:
    """Return the 4 near-plane and 4 far-plane corners in optical camera frame (+X right, +Y down, +Z forward).

    Corner order: top-left, top-right, bottom-right, bottom-left (exact even for off-center cx/cy and fx != fy).
    """
    w, h = float(intrinsics.width), float(intrinsics.height)
    corners_px = ((0.0, 0.0), (w, 0.0), (w, h), (0.0, h))
    near_pts: list[list[float]] = []
    far_pts: list[list[float]] = []
    for u, v in corners_px:
        rx = (u - intrinsics.cx) / intrinsics.fx
        ry = (v - intrinsics.cy) / intrinsics.fy
        near_pts.append([rx * near_m, ry * near_m, near_m])
        far_pts.append([rx * far_m, ry * far_m, far_m])
    return near_pts, far_pts


# --------------------------------------------------------------------------
# Loading, Merging, Saving & Calibration Bridge
# --------------------------------------------------------------------------


def load_camera_rig(path: Path) -> tuple[CameraRig, str]:
    """Load and validate a portable `cameras.toml` or `.json` file; returns `(CameraRig, sha256[:12])`."""
    target = Path(path).expanduser().resolve()
    try:
        raw = target.read_bytes()
    except FileNotFoundError:
        raise StartupError(f"camera config file not found: {target}") from None
    except OSError as error:
        raise StartupError(f"cannot read camera config {target}: {error.strerror}") from None

    suffix = target.suffix.lower()
    try:
        data = json.loads(raw.decode("utf-8")) if suffix == ".json" else tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, tomllib.TOMLDecodeError) as error:
        raise StartupError(f"invalid camera config syntax in {target}: {error}") from None

    try:
        rig = CameraRig.model_validate(data)
    except ValidationError as error:
        first = error.errors()[0]
        loc = ".".join(str(part) for part in first["loc"]) or "document"
        raise StartupError(f"invalid camera config {target} ({loc}: {first['msg']})") from None
    return rig, hashlib.sha256(raw).hexdigest()[:12]


def camera_rig_from_calibration(calibration: RobotCalibration) -> CameraRig:
    """Convert camera entries from legacy `RobotCalibration` JSON into a mergeable `CameraRig`."""
    cams: dict[str, CameraSpec] = {}
    for name, cal in calibration.cameras.items():
        cams[name] = CameraSpec(
            enabled=True,
            role="robot",
            parent_frame=cal.parent_frame,
            pos_m=list(cal.position_m),
            orientation_xyzw=list(cal.orientation_xyzw),
            focal_px=list(cal.focal_px),
            principal_px=list(cal.principal_px),
            calibration="calibrated",
            reprojection_error_px=cal.reprojection_error_px,
        )
    return CameraRig(version=1, replace=False, cameras=cams)


def _merge_single_spec(base: CameraSpec, overlay: CameraSpec) -> CameraSpec:
    """Field-level merge of `overlay` onto `base`, clearing conflicting placement/optics fields."""
    if not overlay.enabled:
        return overlay
    merged = base.model_dump()
    fields_set = set(overlay.model_fields_set)
    overlay_dump = overlay.model_dump()

    # If overlay sets a new placement form, clear conflicting base placement fields.
    if fields_set & {"around_m", "distance_m"}:
        merged["pos_m"] = None
        for key in _ORIENTATION_FIELDS:
            merged[key] = None
    else:
        if fields_set & set(_ORIENTATION_FIELDS):
            merged["around_m"] = None
            merged["distance_m"] = None
            for key in _ORIENTATION_FIELDS:
                if key not in fields_set:
                    merged[key] = None
        if "pos_m" in fields_set:
            merged["around_m"] = None
            merged["distance_m"] = None

    # If overlay sets new optics, clear conflicting base optics fields.
    if fields_set & set(_OPTICS_NOMINAL_FIELDS):
        for key in (*_OPTICS_NOMINAL_FIELDS, "focal_px", "principal_px"):
            if key not in fields_set:
                merged[key] = None
    elif "focal_px" in fields_set:
        for key in ("fovy_deg", "fovx_deg", "fovd_deg"):
            merged[key] = None
        if "preset" not in fields_set:
            merged["preset"] = None

    for key in fields_set:
        merged[key] = overlay_dump[key]
    return CameraSpec.model_validate(merged)


def merge_camera_rigs(base: CameraRig, overlay: CameraRig) -> CameraRig:
    """Merge `overlay` onto `base`.

    - If `overlay.replace` is True, discards all cameras from `base` and keeps only enabled cameras in `overlay`.
    - Otherwise, overlays each camera by name (`enabled = False` removes that camera from the merged rig;
      partial fields inherit from the matching base camera).
    """
    if overlay.replace:
        return CameraRig(
            version=1,
            replace=True,
            cameras={name: spec for name, spec in overlay.cameras.items() if spec.enabled},
        )
    merged: dict[str, CameraSpec] = dict(base.cameras)
    for name, spec in overlay.cameras.items():
        if not spec.enabled:
            merged.pop(name, None)
        elif name in merged:
            merged[name] = _merge_single_spec(merged[name], spec)
        else:
            merged[name] = spec
    return CameraRig(version=1, replace=base.replace, cameras=merged)


def load_user_camera_layers(
    robot_id: str,
    *,
    explicit_path: Path | None = None,
    calibration: RobotCalibration | None = None,
    home: Path | None = None,
) -> tuple[list[CameraRig], str | None]:
    """Load optional user camera layers in precedence order: calibration, home cameras, explicit file."""
    layers: list[CameraRig] = []
    digest = hashlib.sha256()
    has_layer = False

    if calibration is not None and calibration.cameras:
        cal_rig = camera_rig_from_calibration(calibration)
        layers.append(cal_rig)
        digest.update(cal_rig.model_dump_json().encode("utf-8"))
        has_layer = True

    root = home if home is not None else default_home()
    default_file = root / "cameras" / f"{robot_id}.toml"
    if default_file.is_file():
        rig, sha = load_camera_rig(default_file)
        layers.append(rig)
        digest.update(sha.encode("ascii"))
        has_layer = True

    if explicit_path is not None:
        rig, sha = load_camera_rig(explicit_path)
        layers.append(rig)
        digest.update(sha.encode("ascii"))
        has_layer = True

    return layers, (digest.hexdigest()[:12] if has_layer else None)


def _toml_value(value: Any) -> str:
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
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    raise TypeError(f"unsupported TOML value: {value!r}")


def _toml_key(name: str) -> str:
    if name and all(ch.isalnum() or ch in ("_", "-") for ch in name):
        return name
    return json.dumps(name)


def dumps_camera_rig_toml(rig: CameraRig, *, header_comment: str | None = None) -> str:
    """Serialize a `CameraRig` into clean, portable, human-editable `cameras.toml`."""
    lines: list[str] = []
    if header_comment:
        lines.extend(f"# {line}" for line in header_comment.strip().splitlines())
    else:
        lines.append("# Portable homunculus camera config (works across MuJoCo, Studio, custom forks, and real robots)")
    lines.append(f"version = {rig.version}")
    if rig.replace:
        lines.append("replace = true")
    lines.append("")

    for name, spec in rig.cameras.items():
        lines.append(f"[cameras.{_toml_key(name)}]")
        if not spec.enabled:
            lines.append("enabled = false")
            lines.append("")
            continue
        lines.append(f"role = {_toml_value(spec.role)}")
        lines.append(f"parent_frame = {_toml_value(spec.parent_frame)}")
        if spec.around_m is not None and spec.distance_m is not None:
            lines.append(f"around_m = {_toml_value(spec.around_m)}")
            lines.append(f"distance_m = {_toml_value(spec.distance_m)}")
            lines.append(f"azimuth_deg = {_toml_value(spec.azimuth_deg)}")
            lines.append(f"elevation_deg = {_toml_value(spec.elevation_deg)}")
            if abs(spec.roll_deg) > 1e-6:
                lines.append(f"roll_deg = {_toml_value(spec.roll_deg)}")
        else:
            if spec.pos_m is not None:
                lines.append(f"pos_m = {_toml_value(spec.pos_m)}")
            if spec.look_at_m is not None:
                lines.append(f"look_at_m = {_toml_value(spec.look_at_m)}")
                if spec.up_axis != [0.0, 0.0, 1.0]:
                    lines.append(f"up_axis = {_toml_value(spec.up_axis)}")
                if abs(spec.roll_deg) > 1e-6:
                    lines.append(f"roll_deg = {_toml_value(spec.roll_deg)}")
            elif spec.euler_deg is not None:
                lines.append(f"euler_deg = {_toml_value(spec.euler_deg)}")
            elif spec.mujoco_quat_wxyz is not None:
                lines.append(f"mujoco_quat_wxyz = {_toml_value(spec.mujoco_quat_wxyz)}")
            elif spec.orientation_xyzw is not None:
                lines.append(f"orientation_xyzw = {_toml_value(spec.orientation_xyzw)}")

        if spec.resolution is not None:
            lines.append(f"resolution = {_toml_value(spec.resolution)}")
        if spec.preset is not None:
            lines.append(f"preset = {_toml_value(spec.preset)}")
        elif spec.fovy_deg is not None:
            lines.append(f"fovy_deg = {_toml_value(spec.fovy_deg)}")
        elif spec.fovx_deg is not None:
            lines.append(f"fovx_deg = {_toml_value(spec.fovx_deg)}")
        elif spec.fovd_deg is not None:
            lines.append(f"fovd_deg = {_toml_value(spec.fovd_deg)}")
        if spec.focal_px is not None:
            lines.append(f"focal_px = {_toml_value(spec.focal_px)}")
        if spec.principal_px is not None:
            lines.append(f"principal_px = {_toml_value(spec.principal_px)}")
        if spec.distortion:
            lines.append(f"distortion = {_toml_value(spec.distortion)}")
        if spec.calibration != "nominal":
            lines.append(f"calibration = {_toml_value(spec.calibration)}")
        if spec.reprojection_error_px is not None:
            lines.append(f"reprojection_error_px = {_toml_value(spec.reprojection_error_px)}")
        if spec.depth:
            lines.append("depth = true")
            lines.append(f"depth_range_m = {_toml_value(spec.depth_range_m)}")
        if spec.housing_box_m is not None:
            lines.append(f"housing_box_m = {_toml_value(spec.housing_box_m)}")
        if spec.device is not None:
            lines.append("")
            lines.append(f"[cameras.{_toml_key(name)}.device]")
            lines.append(f"driver = {_toml_value(spec.device.driver)}")
            lines.append(f"source = {_toml_value(spec.device.source)}")
            lines.append(f"fps = {_toml_value(spec.device.fps)}")
            if spec.device.capture_resolution is not None:
                lines.append(f"capture_resolution = {_toml_value(spec.device.capture_resolution)}")
            if spec.device.rotate_deg:
                lines.append(f"rotate_deg = {_toml_value(spec.device.rotate_deg)}")
            if spec.device.trim_bottom_px:
                lines.append(f"trim_bottom_px = {_toml_value(spec.device.trim_bottom_px)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def save_camera_rig(rig: CameraRig, path: Path, *, header_comment: str | None = None) -> Path:
    """Atomically write a `CameraRig` to `.toml` or `.json`."""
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
# Visibility & Occlusion Checking (Backend-Agnostic)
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
    """Check whether `point_world_m` is in front of the camera, inside FOV, in depth range, and unoccluded.

    `raycast_fn(origin_world, unit_dir_world)` optionally returns `(hit_distance_m, hit_geom_name)` along the
    camera-to-point ray (negative distance means no hit).
    """
    if image.calibration == "uncalibrated" or image.camera_pose is None:
        return VisibilityReport(
            camera=camera_name,
            visible=False,
            in_fov=False,
            in_front=False,
            occluded=False,
            in_depth_range=False,
            pixel_uv=None,
            depth_m=None,
            margin_px=None,
            occluder=None,
            reason="camera is uncalibrated",
        )

    try:
        u, v, z = project(point_world_m, image, transforms=transforms, frame_id="world")
    except RobotError:
        return VisibilityReport(
            camera=camera_name,
            visible=False,
            in_fov=False,
            in_front=False,
            occluded=False,
            in_depth_range=False,
            pixel_uv=None,
            depth_m=None,
            margin_px=None,
            occluder=None,
            reason="behind camera optical plane",
        )

    margin_px = min(u, v, image.width - u, image.height - v)
    in_fov = margin_px >= 0.0
    in_depth_range = depth_range_m[0] <= z <= depth_range_m[1]

    # Resolve camera world origin for raycast occlusion check
    cam_pose = image.camera_pose
    cam_origin = list(cam_pose.position_m)
    if cam_pose.frame_id != "world":
        tf, _ = resolve_transform(transforms, cam_pose.frame_id, "world")
        cam_origin, _ = compose_tf(tf.position_m, tf.orientation_xyzw, cam_origin, [0.0, 0.0, 0.0, 1.0])

    occluded = False
    occluder: str | None = None
    if in_fov and raycast_fn is not None:
        delta = [float(point_world_m[i]) - cam_origin[i] for i in range(3)]
        target_dist = _vec_norm(delta)
        if target_dist > 1e-6:
            unit_dir = [d / target_dist for d in delta]
            hit_dist, hit_name = raycast_fn(cam_origin, unit_dir)
            if hit_dist > 0.0 and hit_dist < target_dist - occlusion_margin_m:
                occluded = True
                occluder = hit_name

    if not in_fov:
        dx_dir = "left" if u < 0 else ("right" if u > image.width else "")
        dy_dir = "above" if v < 0 else ("below" if v > image.height else "")
        side = " ".join(p for p in (dx_dir, dy_dir) if p) or "outside"
        reason = f"out of FOV ({side})"
    elif occluded:
        reason = f"occluded by {occluder or 'geometry'}"
    elif not in_depth_range:
        if z < depth_range_m[0]:
            reason = f"too close ({z:.2f} m < {depth_range_m[0]:.2f} m)"
        else:
            reason = f"beyond range ({z:.2f} m > {depth_range_m[1]:.2f} m)"
    else:
        reason = "clear"

    return VisibilityReport(
        camera=camera_name,
        visible=in_fov and not occluded and in_depth_range,
        in_fov=in_fov,
        in_front=True,
        occluded=occluded,
        in_depth_range=in_depth_range,
        pixel_uv=[u, v],
        depth_m=z,
        margin_px=margin_px,
        occluder=occluder,
        reason=reason,
    )


# --------------------------------------------------------------------------
# MuJoCo 4.0 Bridge (lazy `import mujoco`; usable by ANY MuJoCo backend/fork)
# --------------------------------------------------------------------------


def extract_cameras_from_model(
    model: Any,
    data: Any | None = None,
    *,
    robot_cameras: Sequence[str] | None = None,
    resolved_meta: Mapping[str, ResolvedCamera] | None = None,
) -> CameraRig:
    """Extract all named cameras from a compiled `MjModel` into a portable `CameraRig`.

    Uses compiled `model.cam_pos` / `model.cam_quat` (which already resolves XML `xyaxes`, `euler`, `zaxis`, etc.)
    so every rig/scene camera is captured accurately regardless of how its XML wrote orientation.
    """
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
        parent_name = "world" if body_id == 0 else (model.body(body_id).name or "world")
        role: Literal["robot", "spectator"] = (
            "robot" if (robot_set is None or name in robot_set) else "spectator"
        )
        w, h = camera_resolution_for_model(model, cid)
        focal_px, principal_px = read_mujoco_intrinsics(model, cid, w, h)
        spec_dict: dict[str, Any] = {
            "enabled": True,
            "role": role,
            "parent_frame": parent_name,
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
    return CameraRig(version=1, replace=False, cameras=out)


def read_mujoco_intrinsics(model: Any, cam_id: int, width: int, height: int) -> tuple[list[float], list[float]]:
    """Read exact `(focal_px, principal_px)` from a compiled `MjModel` camera at rendered `(width, height)`."""
    if model.cam_sensorsize[cam_id].any():
        sx, sy = float(model.cam_sensorsize[cam_id, 0]), float(model.cam_sensorsize[cam_id, 1])
        fx_m, fy_m, px_m, py_m = (float(v) for v in model.cam_intrinsic[cam_id])
        fx = fx_m * (width / sx)
        fy = fy_m * (height / sy)
        cx = width / 2.0 - px_m * (width / sx)
        cy = height / 2.0 - py_m * (height / sy)
        return [fx, fy], [cx, cy]
    focal = height / 2.0 / math.tan(math.radians(float(model.cam_fovy[cam_id])) / 2.0)
    return [focal, focal], [width / 2.0, height / 2.0]


def camera_resolution_for_model(model: Any, cam_id: int) -> tuple[int, int]:
    """Return `(width, height)` for `cam_id` (per-camera resolution if set, else global offwidth/offheight)."""
    w = int(model.cam_resolution[cam_id, 0])
    h = int(model.cam_resolution[cam_id, 1])
    # MuJoCo initializes unspecified XML camera resolutions to [1, 1]; treat that as unset.
    if w > 0 and h > 0 and (w > 1 or h > 1):
        return w, h
    return int(model.vis.global_.offwidth) or DEFAULT_RESOLUTION[0], (
        int(model.vis.global_.offheight) or DEFAULT_RESOLUTION[1]
    )


def apply_cameras_to_spec(
    spec: Any,
    camera_rig: CameraRig,
    *,
    base_robot_cameras: Sequence[str] = (),
) -> dict[str, ResolvedCamera]:
    """Apply a portable `CameraRig` onto any MuJoCo `MjSpec` before `spec.compile()`.

    Supports merge/override (default) and full replacement (`camera_rig.replace = True`).
    Automatically mounts each camera on its `parent_frame` body, writes exact pinhole intrinsics
    (`resolution`, `sensor_size`, `focal_pixel`, `principal_pixel`), bumps `offwidth`/`offheight`,
    and optionally attaches a camera housing geom.

    Returns `{camera_name: ResolvedCamera}` for all cameras configured by `camera_rig`.
    """
    import mujoco

    # When replacing, delete every existing camera in the spec first.
    if camera_rig.replace:
        for existing in list(spec.cameras):
            spec.delete(existing)

    # For partial overrides on existing cameras, extract compiled poses once if needed.
    existing_specs: dict[str, CameraSpec] = {}
    need_existing = {
        name
        for name, cspec in camera_rig.cameras.items()
        if cspec.enabled
        and cspec.pos_m is None
        and cspec.around_m is None
        and spec.camera(name) is not None
    }
    if need_existing:
        tmp_model = spec.compile()
        extracted = extract_cameras_from_model(tmp_model, robot_cameras=base_robot_cameras)
        existing_specs = extracted.cameras

    resolved_out: dict[str, ResolvedCamera] = {}
    max_w = int(spec.visual.global_.offwidth) or DEFAULT_RESOLUTION[0]
    max_h = int(spec.visual.global_.offheight) or DEFAULT_RESOLUTION[1]

    for name, raw_spec in camera_rig.cameras.items():
        existing_cam = spec.camera(name)
        if not raw_spec.enabled:
            if existing_cam is not None:
                spec.delete(existing_cam)
            continue

        effective_spec = _merge_single_spec(existing_specs[name], raw_spec) if name in existing_specs else raw_spec
        try:
            resolved = resolve_camera(name, effective_spec)
        except ValueError as error:
            raise StartupError(f"camera {name!r}: {error}") from None

        parent_body = spec.worldbody if resolved.parent_frame == "world" else spec.body(resolved.parent_frame)
        if parent_body is None:
            raise StartupError(
                f"camera {name!r} mounts on parent_frame {resolved.parent_frame!r}, "
                "which does not exist as a body in this MuJoCo model"
            )

        if existing_cam is not None:
            spec.delete(existing_cam)

        cam = parent_body.add_camera(name=name, pos=resolved.position_m, quat=resolved.mujoco_quat_wxyz)
        mj_params = resolved.intrinsics.to_mujoco_params()
        cam.resolution = mj_params["resolution"]
        cam.sensor_size = mj_params["sensor_size"]
        cam.focal_pixel = mj_params["focal_pixel"]
        cam.principal_pixel = mj_params["principal_pixel"]

        max_w = max(max_w, resolved.intrinsics.width)
        max_h = max(max_h, resolved.intrinsics.height)

        if resolved.housing_box_m is not None:
            hx, hy, hz = (v / 2.0 for v in resolved.housing_box_m)
            # Place housing slightly behind the entrance pupil along optical -Z (MuJoCo +Z).
            offset_local = rotate_vec(resolved.orientation_xyzw, [0.0, 0.0, -hz])
            housing_pos = [resolved.position_m[i] + offset_local[i] for i in range(3)]
            parent_body.add_geom(
                name=f"_cam_housing_{name}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[hx, hy, hz],
                pos=housing_pos,
                quat=resolved.mujoco_quat_wxyz,
                rgba=[0.18, 0.22, 0.28, 0.9],
                mass=0.0,
            )

        resolved_out[name] = resolved

    spec.visual.global_.offwidth = max_w
    spec.visual.global_.offheight = max_h
    return resolved_out


def update_live_camera(
    model: Any,
    data: Any,
    name: str,
    resolved: ResolvedCamera,
    *,
    cam_id: int | None = None,
) -> int:
    """Mutate a compiled MuJoCo camera's parent, pose, and pinhole intrinsics live without recompiling."""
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
    if intr.width > int(model.vis.global_.offwidth):
        model.vis.global_.offwidth = intr.width
    if intr.height > int(model.vis.global_.offheight):
        model.vis.global_.offheight = intr.height
    mujoco.mj_camlight(model, data)
    return cid


def mujoco_camera_world_optical_pose(data: Any, cam_id: int) -> tuple[list[float], list[float]]:
    """Return `(position_m, optical_orientation_xyzw)` in world frame for `cam_id` from `MjData`."""
    import numpy as np

    pos = [float(v) for v in data.cam_xpos[cam_id]]
    rot_mj = np.asarray(data.cam_xmat[cam_id], dtype=float).reshape(3, 3)
    rot_opt = rot_mj @ np.diag([1.0, -1.0, -1.0])
    return pos, mat3_to_xyzw(rot_opt.tolist())


# --------------------------------------------------------------------------
# Calibration Merge & Sim-over-Real Visual Parity Overlay
# --------------------------------------------------------------------------


def apply_calibration_to_rig(
    rig: CameraRig,
    camera_name: str,
    *,
    resolution: Sequence[int],
    focal_px: Sequence[float],
    principal_px: Sequence[float],
    distortion: Sequence[float] = (),
    reprojection_error_px: float | None = None,
    parent_frame: str | None = None,
    position_m: Sequence[float] | None = None,
    orientation_xyzw: Sequence[float] | None = None,
) -> CameraRig:
    """Merge measured IRL intrinsics (and optional extrinsics) into `rig`, preserving role/device/pose."""
    patch: dict[str, Any] = {
        "enabled": True,
        "resolution": [int(resolution[0]), int(resolution[1])],
        "focal_px": [round(float(focal_px[0]), 4), round(float(focal_px[1]), 4)],
        "principal_px": [round(float(principal_px[0]), 4), round(float(principal_px[1]), 4)],
        "distortion": [round(float(c), 7) for c in distortion],
        "calibration": "calibrated",
    }
    if reprojection_error_px is not None:
        patch["reprojection_error_px"] = round(float(reprojection_error_px), 4)
    if parent_frame is not None:
        patch["parent_frame"] = parent_frame
    if position_m is not None:
        patch["pos_m"] = [round(float(v), 6) for v in position_m]
    if orientation_xyzw is not None:
        patch["orientation_xyzw"] = [round(float(v), 6) for v in orientation_xyzw]
    overlay = CameraRig(version=1, replace=False, cameras={camera_name: CameraSpec.model_validate(patch)})
    return merge_camera_rigs(rig, overlay)


def calibrate_intrinsics_from_images(
    image_paths: Sequence[Path],
    *,
    cols: int,
    rows: int,
    square_size_m: float,
) -> dict[str, Any]:
    """Solve checkerboard pinhole intrinsics and Brown-Conrady distortion via OpenCV (optional dependency)."""
    try:
        import cv2  # type: ignore[import-not-found]
        import numpy as np
    except ImportError as error:
        raise StartupError(
            f"checkerboard calibration requires opencv-python (import failed: {error}); "
            "install with `uv pip install opencv-python-headless`"
        ) from None

    if cols < 2 or rows < 2 or square_size_m <= 0.0:
        raise StartupError("checkerboard requires cols >= 2, rows >= 2, and square_size_m > 0")

    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_m)
    obj_points: list[Any] = []
    img_points: list[Any] = []
    img_size: tuple[int, int] | None = None
    used: list[str] = []

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    for path in sorted(image_paths):
        img = cv2.imread(str(path))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        if img_size is None:
            img_size = (w, h)
        elif img_size != (w, h):
            continue
        found, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
        if not found:
            continue
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(objp)
        img_points.append(refined)
        used.append(path.name)

    if len(used) < 3 or img_size is None:
        raise StartupError(
            f"detected checkerboard ({cols}x{rows} inner corners) in only {len(used)} image(s); need at least 3"
        )

    rms, k_mat, dist, _, _ = cv2.calibrateCamera(obj_points, img_points, img_size, None, None)
    new_k, _ = cv2.getOptimalNewCameraMatrix(k_mat, dist, img_size, 0.0)
    dist_list = [float(v) for v in dist.ravel()[:5]]
    return {
        "resolution": [int(img_size[0]), int(img_size[1])],
        "focal_px": [float(k_mat[0, 0]), float(k_mat[1, 1])],
        "principal_px": [float(k_mat[0, 2]), float(k_mat[1, 2])],
        "undistorted_focal_px": [float(new_k[0, 0]), float(new_k[1, 1])],
        "undistorted_principal_px": [float(new_k[0, 2]), float(new_k[1, 2])],
        "distortion": dist_list,
        "reprojection_error_px": float(rms),
        "used_images": used,
    }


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
    """Render the MuJoCo rig at `joint_positions` through `camera_name` and blend edges onto a real photo.

    Provides an immediate visual ground-truth check that pose, FOV, aspect crop, and principal point in
    `cameras.toml` match physical camera pixels.
    """
    import io

    import mujoco
    import numpy as np
    from PIL import Image

    from .backends.mujoco import MujocoBackend
    from .studio_host import ManualClock

    with MujocoBackend(
        ManualClock(),
        rig_folder,
        scene=scene,
        cameras=cameras_path,
        clock_mode="stepped",
    ) as backend:
        model = backend.studio_model()
        with backend._stepping:
            for jname, val in joint_positions.items():
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                if jid >= 0:
                    backend._data.qpos[int(model.jnt_qposadr[jid])] = float(val)
            mujoco.mj_forward(model, backend._data)
        frames = backend.capture(camera_name)

    rgb_frame = next((f for f in frames if f.image.kind == "rgb"), None)
    if rgb_frame is None:
        raise StartupError(f"camera {camera_name!r} returned no RGB frame")

    sim_img = Image.open(io.BytesIO(rgb_frame.data)).convert("RGB")
    real_img = Image.open(io.BytesIO(real_image_bytes)).convert("RGB")
    if real_img.size != sim_img.size:
        real_img = real_img.resize(sim_img.size, Image.Resampling.BILINEAR)

    sim_arr = np.asarray(sim_img, dtype=np.float32)
    real_arr = np.asarray(real_img, dtype=np.float32)
    blend = (1.0 - alpha) * real_arr + alpha * sim_arr

    # Highlight simulated geometry edges in bright cyan so alignment error is visible at a glance.
    gray = 0.299 * sim_arr[:, :, 0] + 0.587 * sim_arr[:, :, 1] + 0.114 * sim_arr[:, :, 2]
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = np.abs(gray[:, 2:] - gray[:, :-2])
    gy[1:-1, :] = np.abs(gray[2:, :] - gray[:-2, :])
    edge = (gx + gy) > 28.0
    blend[edge, 0] = 35.0
    blend[edge, 1] = 240.0
    blend[edge, 2] = 255.0

    out_buf = io.BytesIO()
    Image.fromarray(np.clip(blend, 0, 255).astype(np.uint8), mode="RGB").save(out_buf, format="JPEG", quality=92)
    meta = {
        "camera": camera_name,
        "width": rgb_frame.image.width,
        "height": rgb_frame.image.height,
        "focal_px": rgb_frame.image.focal_px,
        "principal_px": rgb_frame.image.principal_px,
    }
    return out_buf.getvalue(), meta
