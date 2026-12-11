"""Corridor clearance from an aligned metric depth image and calibrated camera pose.

Pure NumPy: unprojects every valid depth pixel into a robot-aligned horizontal frame (default
`base_heading`), estimates the floor plane height robustly, and reports free walking distance ahead,
nearest lateral obstacles, and the camera's near blind zone.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .kinematics import quat_to_mat, resolve_transform
from .models import CameraImage, FrameTransform, Model, RobotError


class ClearanceReport(Model):
    """Free-space corridor measurement ahead of a mobile robot."""

    camera: str
    calibration: str
    frame_id: str
    corridor_width_m: float
    obstacle_height_m: float
    floor_z_m: float
    blind_zone_m: float
    visible_floor_max_m: float
    free_ahead_m: float
    nearest_left_m: float | None = None
    nearest_right_m: float | None = None
    recommended_step_m: float
    valid_points: int
    obstacle_points: int


def _camera_to_frame(
    image: CameraImage,
    transforms: Sequence[FrameTransform],
    frame_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    if image.calibration == "uncalibrated" or image.camera_pose is None:
        raise RobotError("uncalibrated_sensor", "clearance requires a calibrated camera with intrinsics and pose")
    cam_pose = image.camera_pose
    rot_cam = np.array(quat_to_mat(cam_pose.orientation_xyzw), dtype=np.float64)
    pos_cam = np.array(cam_pose.position_m, dtype=np.float64)
    if cam_pose.frame_id == frame_id:
        return rot_cam, pos_cam
    tf, _ = resolve_transform(transforms, cam_pose.frame_id, frame_id)
    rot_tf = np.array(quat_to_mat(tf.orientation_xyzw), dtype=np.float64)
    pos_tf = np.array(tf.position_m, dtype=np.float64)
    return rot_tf @ rot_cam, pos_tf + rot_tf @ pos_cam


def compute_clearance(
    depth_m: np.ndarray,
    image: CameraImage,
    *,
    camera: str,
    transforms: Sequence[FrameTransform] = (),
    frame_id: str = "base_heading",
    corridor_width_m: float = 0.6,
    obstacle_height_m: float = 0.06,
    min_depth_m: float = 0.15,
    max_depth_m: float = 6.0,
    ceiling_height_m: float = 1.8,
    margin_m: float = 0.25,
) -> ClearanceReport:
    """Estimate walkable free space ahead from a float32 HxW depth array in metres."""
    if depth_m.ndim != 2:
        raise RobotError("backend_error", f"expected 2D depth image, got shape {tuple(depth_m.shape)}")
    if image.focal_px is None or image.principal_px is None:
        raise RobotError("uncalibrated_sensor", "clearance requires calibrated focal_px and principal_px")
    height, width = depth_m.shape
    fx, fy = float(image.focal_px[0]), float(image.focal_px[1])
    cx, cy = float(image.principal_px[0]), float(image.principal_px[1])
    if image.width > 0 and image.height > 0 and (width != image.width or height != image.height):
        fx *= width / image.width
        fy *= height / image.height
        cx *= width / image.width
        cy *= height / image.height

    rot, pos = _camera_to_frame(image, transforms, frame_id)

    valid_mask = np.isfinite(depth_m) & (depth_m >= min_depth_m) & (depth_m <= max_depth_m)
    if not np.any(valid_mask):
        raise RobotError("backend_error", "depth image has no valid pixels within range")

    vs, us = np.nonzero(valid_mask)
    zs_opt = depth_m[vs, us].astype(np.float64)
    xs_opt = (us.astype(np.float64) - cx) * zs_opt / fx
    ys_opt = (vs.astype(np.float64) - cy) * zs_opt / fy
    pts_cam = np.stack((xs_opt, ys_opt, zs_opt), axis=1)
    pts = pts_cam @ rot.T + pos

    ahead = pts[:, 0] > 0.05
    if not np.any(ahead):
        raise RobotError("backend_error", f"depth image has no valid points ahead in {frame_id!r}")
    pts = pts[ahead]

    # Deterministic robust floor height: 10th percentile refined by median of points within +-5 cm.
    z_low = float(np.percentile(pts[:, 2], 10.0))
    floor_band = pts[np.abs(pts[:, 2] - z_low) <= 0.05]
    floor_z = float(np.median(floor_band[:, 2])) if floor_band.size else z_low

    half_w = corridor_width_m * 0.5
    in_corridor = np.abs(pts[:, 1]) <= half_w
    corridor_pts = pts[in_corridor] if np.any(in_corridor) else pts

    blind_zone = float(np.percentile(corridor_pts[:, 0], 1.0))
    visible_max = float(np.percentile(corridor_pts[:, 0], 99.0))

    is_obstacle = (pts[:, 2] > floor_z + obstacle_height_m) & (pts[:, 2] < floor_z + ceiling_height_m)
    corridor_obs = pts[in_corridor & is_obstacle]
    min_obs_pixels = max(5, int(corridor_pts.shape[0] * 0.002))
    if corridor_obs.shape[0] >= min_obs_pixels:
        free_ahead = float(np.percentile(corridor_obs[:, 0], 5.0))
    else:
        free_ahead = visible_max

    lateral_range = (pts[:, 0] >= max(0.05, blind_zone)) & (pts[:, 0] <= max(free_ahead + 0.5, 1.5))
    left_obs = pts[is_obstacle & lateral_range & (pts[:, 1] > half_w)]
    right_obs = pts[is_obstacle & lateral_range & (pts[:, 1] < -half_w)]
    nearest_left = float(np.percentile(left_obs[:, 1] - half_w, 5.0)) if left_obs.shape[0] >= min_obs_pixels else None
    nearest_right = (
        float(np.percentile((-right_obs[:, 1]) - half_w, 5.0)) if right_obs.shape[0] >= min_obs_pixels else None
    )

    recommended = max(0.0, min(free_ahead - margin_m, 1.5))
    if not math.isfinite(recommended):
        recommended = 0.0

    return ClearanceReport(
        camera=camera,
        calibration=image.calibration,
        frame_id=frame_id,
        corridor_width_m=corridor_width_m,
        obstacle_height_m=obstacle_height_m,
        floor_z_m=round(floor_z, 4),
        blind_zone_m=round(blind_zone, 4),
        visible_floor_max_m=round(visible_max, 4),
        free_ahead_m=round(free_ahead, 4),
        nearest_left_m=round(nearest_left, 4) if nearest_left is not None else None,
        nearest_right_m=round(nearest_right, 4) if nearest_right is not None else None,
        recommended_step_m=round(recommended, 4),
        valid_points=int(pts.shape[0]),
        obstacle_points=int(corridor_obs.shape[0]),
    )
