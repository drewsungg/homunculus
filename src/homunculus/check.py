"""Universal client-side qualification check (`homunculus check`) for any backend or embodiment."""

from __future__ import annotations

import time
from pathlib import Path

from .client import RobotClient, TargetStore
from .grasp import GripperGraspGoal
from .models import (
    GripperWidthGoal,
    JointTrajectoryGoal,
    Model,
    TrajectoryPoint,
)
from .runtime import Clock, SystemClock
from .smooth import JointSmoothGoal
from .trace import CapturedFrame, capture_frames, drain_ticks, resolve_cameras, write_trace_bundle


class CheckStep(Model):
    """One qualification measurement step run through RobotClient."""

    name: str
    passed: bool
    detail: str


class CheckReport(Model):
    """Result of qualifying any target (fake, mujoco, task, or real hardware) through RobotClient."""

    robot_id: str
    physics: str
    passed: bool
    steps: list[CheckStep]
    trace_dir: str | None = None


def check_robot(
    client: RobotClient,
    *,
    out_dir: Path | None = None,
    hold_s: float = 2.0,
    move_s: float = 1.5,
    move_rad: float = 0.15,
    clock: Clock | None = None,
) -> CheckReport:
    """Qualify any connected robot through RobotClient, optionally writing a trace-v1 bundle for diffing."""
    now_clock = clock or SystemClock()
    description = client.describe()
    profiles = {binding.profile: binding for binding in description.profiles}
    steps: list[CheckStep] = []
    start_seq = client.ticks(limit=0).latest_sequence if out_dir is not None else 0
    started_s = now_clock.now()
    captured: list[CapturedFrame] = []

    with client.session():
        arm_binding = profiles.get("joints.smooth/1") or profiles.get("joints.trajectory/1")
        if arm_binding is not None:
            rid = arm_binding.resources[0]
            limits = arm_binding.limits
            units = {joint.name: joint.unit for joint in limits.joints}
            start_pos = client.observe().samples[rid].values["positions"]
            if hold_s > 0:
                time.sleep(hold_s)
            held_pos = client.observe().samples[rid].values["positions"]
            worst = max(units, key=lambda j: abs(held_pos[j] - start_pos[j]))
            drift = abs(held_pos[worst] - start_pos[worst])
            steps.append(
                CheckStep(
                    name="holds its start pose",
                    passed=drift <= limits.goal_tolerance,
                    detail=(
                        f"{worst} moved {drift:.4f} {units[worst]} in {hold_s:g} s; {limits.goal_tolerance:g} allowed"
                    ),
                )
            )
            if steps[-1].passed:
                failed_joints: list[str] = []
                for joint in limits.joints:
                    cur = client.observe().samples[rid].values["positions"][joint.name]
                    step = min(move_rad, 0.2 * (joint.max_position - joint.min_position))
                    direction = 1.0 if cur < (joint.min_position + joint.max_position) / 2.0 else -1.0
                    for label, target in (("out", cur + direction * step), ("back", start_pos[joint.name])):
                        if arm_binding.profile == "joints.smooth/1":
                            action: JointSmoothGoal | JointTrajectoryGoal = JointSmoothGoal(
                                profile="joints.smooth/1",
                                target=arm_binding.target,
                                positions={joint.name: target},
                            )
                        else:
                            action = JointTrajectoryGoal(
                                profile="joints.trajectory/1",
                                target=arm_binding.target,
                                joints=[joint.name],
                                points=[TrajectoryPoint(time_s=move_s, positions=[target], velocities=[0.0])],
                            )
                        goal = client.submit_goal(action)
                        done = client.wait_goal(goal.goal_id, timeout_s=30.0)
                        if done.state != "succeeded":
                            reason = done.result.reason if done.result else done.state
                            failed_joints.append(f"{joint.name} ({label}: {done.state} {reason})")
                            break
                steps.append(
                    CheckStep(
                        name="each arm joint reaches a goal and returns",
                        passed=not failed_joints,
                        detail="; ".join(failed_joints)
                        or f"{len(limits.joints)} joints, each moved up to {move_rad:g} rad or m and back",
                    )
                )

        if "gripper.width/1" in profiles:
            g_binding = profiles["gripper.width/1"]
            g_limits = g_binding.limits
            mid = (g_limits.min_width_m + g_limits.max_width_m) / 2.0
            close_goal = client.wait_goal(
                client.submit_goal(
                    GripperWidthGoal(profile="gripper.width/1", target=g_binding.target, width_m=mid)
                ).goal_id
            )
            open_goal = client.wait_goal(
                client.submit_goal(
                    GripperWidthGoal(profile="gripper.width/1", target=g_binding.target, width_m=g_limits.max_width_m)
                ).goal_id
            )
            ok = close_goal.state == "succeeded" and open_goal.state == "succeeded"
            steps.append(
                CheckStep(
                    name="gripper closes and opens",
                    passed=ok,
                    detail=(
                        f"mid={close_goal.state}, open={open_goal.state} "
                        f"(range {g_limits.min_width_m:g}..{g_limits.max_width_m:g} m)"
                    ),
                )
            )
        elif "gripper.grasp/1" in profiles:
            g_binding = profiles["gripper.grasp/1"]
            grasp_goal = client.wait_goal(
                client.submit_goal(GripperGraspGoal(profile="gripper.grasp/1", target=g_binding.target)).goal_id
            )
            reason = grasp_goal.result.reason if grasp_goal.result else grasp_goal.state
            width = grasp_goal.result.measurements.get("width_m") if grasp_goal.result else None
            # Empty close is expected to report nothing_grasped (proving empty closure is detected).
            ok = grasp_goal.state == "succeeded" or reason == "nothing_grasped"
            steps.append(
                CheckStep(
                    name="gripper empty grasp check",
                    passed=ok,
                    detail=f"{grasp_goal.state} ({reason}, width_m={width})",
                )
            )

        cameras = resolve_cameras(description, ["all"])
        image_dir = TargetStore().home / "images"
        for cam in cameras:
            if out_dir is not None:
                frames = capture_frames(client, [cam], t0=started_s, clock=now_clock)
                captured.extend(frames)
                has_img = bool(frames)
                cal = frames[0].image.calibration if frames else "unknown"
                dims = f"{frames[0].image.width}x{frames[0].image.height}" if frames else "no image"
                saved_detail = f"recorded in {out_dir / 'frames'}"
            else:
                obs = client.observe([cam])
                saved = client.save_images(obs, image_dir)
                has_img = bool(saved)
                cal = obs.images[0].calibration if obs.images else "unknown"
                dims = f"{obs.images[0].width}x{obs.images[0].height}" if obs.images else "no image"
                saved_detail = f"saved {saved[0]}" if saved else "no frame returned"
            steps.append(
                CheckStep(
                    name=f"camera {cam} captures",
                    passed=has_img,
                    detail=f"{dims}, calibration={cal}, {saved_detail}" if has_img else "no frame returned",
                )
            )

    if out_dir is not None:
        drained = drain_ticks(client, start_seq)
        write_trace_bundle(
            out_dir,
            description,
            drained.ticks,
            captured,
            gap=drained.gap,
            cameras=cameras,
            extra={"check": [s.model_dump() for s in steps]},
        )

    return CheckReport(
        robot_id=description.robot_id,
        physics=description.backend.physics,
        passed=all(step.passed for step in steps),
        steps=steps,
        trace_dir=str(out_dir) if out_dir is not None else None,
    )
