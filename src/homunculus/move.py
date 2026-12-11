"""base.planar_move/1: closed-loop relative planar base move ("move this far and stop").

Lives in core on top of `base.planar_velocity/1` stream mode, so every stream-capable mobile base
(real G1, MuJoCo, fake, or task simulator) executes the exact same control loop, stall detection,
and asked-vs-achieved completion checks.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import Field

from .models import BaseVelocityLimits, BaseVelocityTarget, Model, ProfileBinding, RobotError
from .profiles import ActivityStatus, MotionJudge, Pose, Profile, Reading, _base_pose, _turn, measures, register

# Minimum proportional deceleration horizon so tapering stays smooth even when brake_lead_s is 0.
MIN_TAPER_S = 0.35
# Minimum crawl speed once outside tolerance so a slow or damped base does not stall short of the box.
MIN_CRAWL_M_S = 0.05
MIN_CRAWL_RAD_S = 0.12


class BaseMoveGoal(Model):
    """Move a planar base by a relative distance and/or heading turn, then come to rest."""

    profile: Literal["base.planar_move/1"]
    target: str
    frame_id: str = "base_heading"
    forward_m: float = 0.0
    left_m: float = 0.0
    turn_rad: float = 0.0
    speed_m_s: float | None = Field(default=None, gt=0)
    yaw_rate_rad_s: float | None = Field(default=None, gt=0)
    position_tolerance_m: float | None = Field(default=None, gt=0)
    yaw_tolerance_rad: float | None = Field(default=None, gt=0)


class BaseMoveLimits(Model):
    """Bounds and closed-loop tolerances for base.planar_move/1."""

    profile: Literal["base.planar_move/1"]
    control_point: str
    frames: list[str]
    max_distance_m: float = Field(default=2.0, gt=0)
    max_turn_rad: float = Field(default=math.pi, gt=0)
    max_forward_m_s: float
    max_left_m_s: float
    max_yaw_rate_rad_s: float
    brake_lead_s: float = Field(default=0.0, ge=0)
    position_tolerance_m: float = Field(default=0.05, gt=0)
    yaw_tolerance_rad: float = Field(default=math.radians(3.0), gt=0)
    stall_timeout_s: float = Field(default=2.5, gt=0)
    stall_min_progress_m: float = Field(default=0.02, gt=0)
    stall_min_progress_rad: float = Field(default=math.radians(1.5), gt=0)
    settle_time_s: float


def move_binding_from_velocity(binding: ProfileBinding) -> ProfileBinding:
    """Derive a base.planar_move/1 binding from a stream-capable base.planar_velocity/1 binding."""
    vel = binding.limits
    assert isinstance(vel, BaseVelocityLimits)
    limits = BaseMoveLimits(
        profile="base.planar_move/1",
        control_point=vel.control_point,
        frames=list(vel.frames),
        max_forward_m_s=vel.max_forward_m_s,
        max_left_m_s=vel.max_left_m_s,
        max_yaw_rate_rad_s=vel.max_yaw_rate_rad_s,
        brake_lead_s=vel.brake_lead_s,
        settle_time_s=vel.settle_time_s,
    )
    return ProfileBinding(
        profile="base.planar_move/1",
        target=binding.target,
        role=binding.role,
        resources=list(binding.resources),
        modes=["goal"],
        controller=f"{binding.controller} (closed-loop move)",
        assistance="Homunculus closes the loop on measured base pose, tapering and braking to the target.",
        stop_deadline_wall_s=binding.stop_deadline_wall_s,
        limits=limits,
    )


def _resolve_move(action: BaseMoveGoal, limits: BaseMoveLimits) -> BaseMoveGoal:
    if action.frame_id not in limits.frames:
        raise RobotError(
            "unsupported_parameter",
            f"frame {action.frame_id!r} is not offered for {action.target!r}",
            parameter="frame_id",
            supported=limits.frames,
        )
    distance = math.hypot(action.forward_m, action.left_m)
    if distance > limits.max_distance_m:
        raise RobotError(
            "limit_exceeded",
            f"move distance {distance:.3f} m exceeds per-goal limit {limits.max_distance_m:g} m",
            reason="too_far",
            parameter="distance_m",
            value=distance,
            maximum=limits.max_distance_m,
        )
    if abs(action.turn_rad) > limits.max_turn_rad:
        raise RobotError(
            "limit_exceeded",
            f"turn {math.degrees(action.turn_rad):.1f} deg exceeds per-goal limit "
            f"{math.degrees(limits.max_turn_rad):.1f} deg",
            reason="too_far",
            parameter="turn_rad",
            value=abs(action.turn_rad),
            maximum=limits.max_turn_rad,
        )
    max_speed = max(limits.max_forward_m_s, limits.max_left_m_s)
    speed = max_speed if action.speed_m_s is None else action.speed_m_s
    if speed > max_speed:
        raise RobotError(
            "limit_exceeded",
            f"speed_m_s={speed:g} exceeds maximum {max_speed:g}",
            parameter="speed_m_s",
            value=speed,
            maximum=max_speed,
        )
    yaw_rate = limits.max_yaw_rate_rad_s if action.yaw_rate_rad_s is None else action.yaw_rate_rad_s
    if yaw_rate > limits.max_yaw_rate_rad_s:
        raise RobotError(
            "limit_exceeded",
            f"yaw_rate_rad_s={yaw_rate:g} exceeds maximum {limits.max_yaw_rate_rad_s:g}",
            parameter="yaw_rate_rad_s",
            value=yaw_rate,
            maximum=limits.max_yaw_rate_rad_s,
        )
    pos_tol = limits.position_tolerance_m if action.position_tolerance_m is None else action.position_tolerance_m
    if pos_tol > limits.position_tolerance_m:
        raise RobotError(
            "limit_exceeded",
            f"position_tolerance_m={pos_tol:g} would relax configured {limits.position_tolerance_m:g}",
            parameter="position_tolerance_m",
            value=pos_tol,
            maximum=limits.position_tolerance_m,
        )
    yaw_tol = limits.yaw_tolerance_rad if action.yaw_tolerance_rad is None else action.yaw_tolerance_rad
    if yaw_tol > limits.yaw_tolerance_rad:
        raise RobotError(
            "limit_exceeded",
            f"yaw_tolerance_rad={yaw_tol:g} would relax configured {limits.yaw_tolerance_rad:g}",
            parameter="yaw_tolerance_rad",
            value=yaw_tol,
            maximum=limits.yaw_tolerance_rad,
        )
    return action.model_copy(
        update={
            "speed_m_s": speed,
            "yaw_rate_rad_s": yaw_rate,
            "position_tolerance_m": pos_tol,
            "yaw_tolerance_rad": yaw_tol,
        }
    )


def _planned_duration(action: BaseMoveGoal, limits: BaseMoveLimits, _reading: Reading) -> float:
    dist = math.hypot(action.forward_m, action.left_m)
    speed = action.speed_m_s or max(limits.max_forward_m_s, limits.max_left_m_s)
    yaw_rate = action.yaw_rate_rad_s or limits.max_yaw_rate_rad_s
    t_trans = dist / max(speed, MIN_CRAWL_M_S) if dist > 0 else 0.0
    t_turn = abs(action.turn_rad) / max(yaw_rate, MIN_CRAWL_RAD_S) if action.turn_rad != 0 else 0.0
    return max(2.0, 2.5 * (t_trans + t_turn) + 2.0 * limits.brake_lead_s + 2.0)


def planar_move_command(
    pose: Pose,
    goal_xy: tuple[float, float],
    rem_yaw: float,
    *,
    measured_speed_m_s: float,
    measured_yaw_rate_rad_s: float,
    action: BaseMoveGoal,
    limits: BaseMoveLimits,
    translating: bool,
) -> tuple[BaseVelocityTarget, Literal["translate", "turn", "braking"]]:
    """Pure controller: (measured pose, goal, limits) -> (velocity setpoint, phase).

    Translates to within position tolerance first, then turns to within yaw tolerance.
    Starts braking early by `brake_lead_s * measured_speed` to avoid overshooting.
    """
    x, y, yaw = pose
    dx_w, dy_w = goal_xy[0] - x, goal_xy[1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    dx_b = dx_w * c + dy_w * s
    dy_b = -dx_w * s + dy_w * c
    dist = math.hypot(dx_b, dy_b)

    pos_tol = action.position_tolerance_m or limits.position_tolerance_m
    yaw_tol = action.yaw_tolerance_rad or limits.yaw_tolerance_rad
    taper_s = max(limits.brake_lead_s + 0.25, MIN_TAPER_S)

    if translating and dist > pos_tol:
        if measured_speed_m_s > 0.0 and dist <= measured_speed_m_s * limits.brake_lead_s:
            zero = BaseVelocityTarget(frame_id=action.frame_id, forward_m_s=0.0, left_m_s=0.0, yaw_rate_rad_s=0.0)
            return zero, "translate"
        ux, uy = dx_b / dist, dy_b / dist
        # Directional limit on the (max_forward, max_left) ellipse.
        ellip = math.hypot(
            ux / max(limits.max_forward_m_s, 1e-6),
            uy / max(limits.max_left_m_s, 1e-6) if limits.max_left_m_s > 0 else 0.0,
        )
        dir_cap = (1.0 / ellip) if ellip > 0 else limits.max_forward_m_s
        if limits.max_left_m_s == 0.0:
            uy = 0.0
            ux = math.copysign(1.0, dx_b) if dx_b != 0 else 0.0
            dir_cap = limits.max_forward_m_s
        v_cap = min(action.speed_m_s or dir_cap, dir_cap)
        v_cmd = min(v_cap, max(MIN_CRAWL_M_S, dist / taper_s))
        v_cmd = min(v_cmd, v_cap)
        return (
            BaseVelocityTarget(
                frame_id=action.frame_id,
                forward_m_s=ux * v_cmd,
                left_m_s=uy * v_cmd,
                yaw_rate_rad_s=0.0,
            ),
            "translate",
        )

    if abs(rem_yaw) > yaw_tol:
        if abs(measured_yaw_rate_rad_s) > 0.0 and abs(rem_yaw) <= abs(measured_yaw_rate_rad_s) * limits.brake_lead_s:
            zero = BaseVelocityTarget(frame_id=action.frame_id, forward_m_s=0.0, left_m_s=0.0, yaw_rate_rad_s=0.0)
            return zero, "turn"
        w_cap = min(action.yaw_rate_rad_s or limits.max_yaw_rate_rad_s, limits.max_yaw_rate_rad_s)
        w_cmd = min(w_cap, max(MIN_CRAWL_RAD_S, abs(rem_yaw) / taper_s))
        w_cmd = math.copysign(min(w_cmd, w_cap), rem_yaw)
        return (
            BaseVelocityTarget(frame_id=action.frame_id, forward_m_s=0.0, left_m_s=0.0, yaw_rate_rad_s=w_cmd),
            "turn",
        )

    return BaseVelocityTarget(frame_id=action.frame_id, forward_m_s=0.0, left_m_s=0.0, yaw_rate_rad_s=0.0), "braking"


class PlanarMoveJudge(MotionJudge):
    """Closed-loop controller state and completion verdict for base.planar_move/1."""

    def __init__(self, action: BaseMoveGoal, limits: BaseMoveLimits, start_time_s: float, start_pose: Pose):
        super().__init__()
        self.action = action
        self.limits = limits
        self.start_pose = start_pose
        x0, y0, yaw0 = start_pose
        c, s = math.cos(yaw0), math.sin(yaw0)
        self.goal_xy = (
            x0 + action.forward_m * c - action.left_m * s,
            y0 + action.forward_m * s + action.left_m * c,
        )
        self.last_pose = start_pose
        self.last_time_s = start_time_s
        self.turned = 0.0
        self.translating = math.hypot(action.forward_m, action.left_m) > (
            action.position_tolerance_m or limits.position_tolerance_m
        )
        self.phase: Literal["translate", "turn", "braking"] = "translate" if self.translating else "turn"
        self.command = BaseVelocityTarget(frame_id=action.frame_id, forward_m_s=0.0, left_m_s=0.0, yaw_rate_rad_s=0.0)
        self._best_dist = math.hypot(action.forward_m, action.left_m)
        self._best_yaw = abs(action.turn_rad)
        self._last_progress_s = start_time_s
        # Compute the initial velocity setpoint immediately so dispatch does not wait a tick.
        self.command, self.phase = planar_move_command(
            start_pose,
            self.goal_xy,
            action.turn_rad,
            measured_speed_m_s=0.0,
            measured_yaw_rate_rad_s=0.0,
            action=action,
            limits=limits,
            translating=self.translating,
        )

    def _measurements(self, pose: Pose, dist_err: float, yaw_err: float) -> dict[str, Any]:
        x0, y0, yaw0 = self.start_pose
        dx, dy = pose[0] - x0, pose[1] - y0
        c, s = math.cos(yaw0), math.sin(yaw0)
        return {
            "requested": {
                "forward_m": self.action.forward_m,
                "left_m": self.action.left_m,
                "turn_rad": self.action.turn_rad,
            },
            "achieved": {
                "forward_m": dx * c + dy * s,
                "left_m": -dx * s + dy * c,
                "turn_rad": self.turned,
            },
            "error": {"position_m": dist_err, "yaw_rad": yaw_err},
            "displacement": {"frame_id": "world", "x_m": dx, "y_m": dy, "yaw_rad": self.turned},
        }

    @measures
    def update(self, reading: Reading) -> ActivityStatus:
        pose = _base_pose(reading)
        dt = max(0.0, reading.time_s - self.last_time_s)
        d_yaw = _turn(self.last_pose[2], pose[2])
        self.turned += d_yaw
        step_dist = math.dist(self.last_pose[:2], pose[:2])
        meas_speed = step_dist / dt if dt > 1e-6 else 0.0
        meas_yaw_rate = d_yaw / dt if dt > 1e-6 else 0.0
        self.last_pose = pose
        self.last_time_s = reading.time_s

        dist_err = math.dist(pose[:2], self.goal_xy)
        rem_yaw = self.action.turn_rad - self.turned
        pos_tol = self.action.position_tolerance_m or self.limits.position_tolerance_m
        yaw_tol = self.action.yaw_tolerance_rad or self.limits.yaw_tolerance_rad
        info = self._measurements(pose, dist_err, rem_yaw)

        if reading.values.get("upright") is False:
            self.command = BaseVelocityTarget(
                frame_id=self.action.frame_id, forward_m_s=0.0, left_m_s=0.0, yaw_rate_rad_s=0.0
            )
            return ActivityStatus(
                "failed",
                info,
                error="not_upright",
                detail="the robot tilted past its safe upright limit during the move",
            )

        if self.translating and dist_err <= pos_tol and abs(rem_yaw) > yaw_tol:
            self.translating = False
            self._best_yaw = abs(rem_yaw)
            self._last_progress_s = reading.time_s
        elif not self.translating and abs(rem_yaw) <= yaw_tol and dist_err > pos_tol:
            # Momentum or turning drift carried the base outside pos_tol: re-enable translation so it corrects.
            self.translating = True
            self._best_dist = dist_err
            self._last_progress_s = reading.time_s

        self.command, self.phase = planar_move_command(
            pose,
            self.goal_xy,
            rem_yaw,
            measured_speed_m_s=meas_speed,
            measured_yaw_rate_rad_s=meas_yaw_rate,
            action=self.action,
            limits=self.limits,
            translating=self.translating,
        )

        if self.phase == "braking" and dist_err <= pos_tol and abs(rem_yaw) <= yaw_tol:
            if reading.still_for_s >= self.limits.settle_time_s:
                return ActivityStatus("done", info)
            return ActivityStatus("finishing", info)

        # Progress check: either distance or remaining turn must shrink within stall_timeout_s.
        if self.translating:
            if self._best_dist - dist_err >= self.limits.stall_min_progress_m:
                self._best_dist = dist_err
                self._last_progress_s = reading.time_s
        elif self._best_yaw - abs(rem_yaw) >= self.limits.stall_min_progress_rad:
            self._best_yaw = abs(rem_yaw)
            self._last_progress_s = reading.time_s

        if reading.time_s - self._last_progress_s >= self.limits.stall_timeout_s:
            self.command = BaseVelocityTarget(
                frame_id=self.action.frame_id, forward_m_s=0.0, left_m_s=0.0, yaw_rate_rad_s=0.0
            )
            return ActivityStatus(
                "failed",
                info,
                error="stalled",
                detail=(
                    f"no progress for {self.limits.stall_timeout_s:g} s "
                    f"(remaining {dist_err:.3f} m, {math.degrees(rem_yaw):.1f} deg); the base may be blocked"
                ),
            )

        return ActivityStatus("executing", info)


register(
    Profile(
        name="base.planar_move/1",
        action=BaseMoveGoal,
        limits=BaseMoveLimits,
        resolve=_resolve_move,
        planned_duration_s=_planned_duration,
        judge=lambda action, limits, reading: PlanarMoveJudge(action, limits, reading.time_s, _base_pose(reading)),
        measure=lambda judge, reading: judge.update(reading),
    )
)
