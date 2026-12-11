"""The `homunculus` command: arguments, client calls, and terminal or JSON presentation.

Every robot command goes through RobotClient. Results print as readable text,
or as one JSON document with --json; errors and hints go to stderr.

Exit status: 0 success, 1 the robot operation did not succeed, 2 bad usage or
input, 3 the service refused the request, 4 no target or service to talk to,
130 interrupted, 141 the reader closed the output.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import itertools
import json
import math
import os
import secrets
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import Any, Literal, NoReturn

import httpx
from pydantic import BaseModel, TypeAdapter, ValidationError

from . import __version__, journal, rigs
from . import absorb as absorb_mod
from .check import check_robot
from .client import STOP_WITHOUT_SESSION, ClientError, RequestInterrupted, RobotClient, TargetStore, WaitTimeout
from .grasp import GripperGraspGoal
from .kinematics import compose_tf, project, quat_mul, resolve_transform, rotate_vec, unproject
from .models import (
    PROTOCOL,
    TERMINAL_GOAL_STATES,
    Action,
    BaseVelocityGoal,
    BaseVelocityTarget,
    Goal,
    GoalSpec,
    GoalSubmit,
    GripperWidthGoal,
    HandPostureGoal,
    ImageHandle,
    JointTrajectoryGoal,
    Observation,
    Operation,
    Pose,
    ProfileBinding,
    RobotDescription,
    RobotError,
    ServiceInfo,
    Session,
    StartConditions,
    Stream,
    StreamOpen,
    StreamSpec,
    StreamUpdate,
    ToolPoseGoal,
    TrajectoryPoint,
)
from .move import BaseMoveGoal
from .runtime import StartupError
from .smooth import JointSmoothGoal
from .trace import (
    TraceDiff,
    TraceSummary,
    diff_traces,
    record_goal,
    record_stream,
    resolve_cameras,
)

OK, FAILED, USAGE, REFUSED, NO_SERVICE, INTERRUPTED, OUTPUT_CLOSED = 0, 1, 2, 3, 4, 130, 141

HINTS = {
    "stale_context": "the robot restarted, was reset, or was recovered; run `homunculus session open` to continue",
    "session_invalid": "open a new session with `homunculus session open`",
    "session_conflict": (
        "if that session is yours, keep using it (`homunculus session renew` extends it, `homunculus session close` "
        "releases it); otherwise wait for it to close or expire"
    ),
    "journal_full": "restart the service: that retires this execution context, and its finished requests make room",
    "resource_faulted": "an operator must recover the robot: `homunculus manage recover`",
    "resource_busy": (
        "wait for the current activity, end it with `homunculus goal cancel` or `homunculus stream close`, "
        "or stop everything with `homunculus stop`"
    ),
    "stream_closed": "open a new stream with `homunculus stream open`",
    "target_expired": (
        "base the target on a newer observation: read one with `homunculus observe` and name it with --basis, "
        "or leave --basis out to use one read now"
    ),
    "basis_invalid": (
        "name an observation read in this context, and not before the one the previous target was based on; "
        "or leave --basis out to use one read now"
    ),
    "unauthenticated": (
        "the service did not accept this token; connect again with a current one: "
        "`homunculus connect URL --token TOKEN`, or `homunculus connect --home DIR` on the service's machine"
    ),
    "unknown_robot": "list this service's robots with `homunculus targets`",
}


# The command that shows the operation a request ID belongs to, by the kind of request.
INSPECT = {"goal": "goal inspect", "stream": "stream inspect", "management": "operation inspect"}
# The flag that sets each goal deadline.
DEADLINE_FLAGS = {"max_execution_s": "--max-execution", "max_wall_s": "--max-wall"}


class UsageError(Exception):
    """Input this command cannot use; reported with exit status 2."""


class WaitInterrupted(Exception):
    """Ctrl-C while a command waited for the robot; reported with exit status 130."""

    def __init__(self, waited_for: str, advice: str):
        super().__init__(waited_for)
        self.message = f"interrupted while waiting for {waited_for}"
        self.hint = f"only the wait ended: {advice}"


@contextmanager
def _waiting(waited_for: str, advice: str) -> Iterator[None]:
    """A wait for the robot. Ctrl-C ends the wait and nothing else, so the command says what goes on without it."""
    try:
        yield
    except KeyboardInterrupt:
        raise WaitInterrupted(waited_for, advice) from None


GOAL_GOES_ON = (
    "the goal goes on; see it with `homunculus goal inspect`, end it with `homunculus goal cancel` or `homunculus stop`"
)


# --------------------------------------------------------------------------
# Presentation
# --------------------------------------------------------------------------


def _emit(args: argparse.Namespace, document: Any, text: str) -> None:
    """Print one result: a JSON document for automation, or text for a person."""
    if args.json:
        payload = document.model_dump(mode="json") if isinstance(document, BaseModel) else document
        print(json.dumps(payload, indent=2))
    else:
        print(text)


def _width() -> int:
    """Columns to wrap text to: the terminal's, or 100 when the output is not a terminal."""
    return max(60, min(shutil.get_terminal_size((100, 24)).columns, 120))


def _columns(rows: list[tuple[str, ...]], indent: int = 2) -> str:
    """Rows as aligned columns. The last column wraps under itself instead of running past the terminal."""
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    lead = indent + sum(widths[:-1]) + 2 * (len(widths) - 1)
    room = max(30, _width() - lead)
    lines = []
    for row in rows:
        head = " " * indent + "".join(cell.ljust(width) + "  " for cell, width in zip(row[:-1], widths, strict=False))
        tail = textwrap.wrap(row[-1], room, break_on_hyphens=False) or [""]
        lines.append((head + tail[0]).rstrip())
        lines.extend(" " * lead + more for more in tail[1:])
    return "\n".join(lines)


def _flat(value: Any, nested: bool = False) -> str:
    if isinstance(value, Mapping):
        text = ", ".join(f"{key}={_flat(item, True)}" for key, item in value.items())
        return f"{{{text}}}" if nested else text or "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_flat(item, True) for item in value) + "]"
    return str(value)


def _limit_rows(binding: ProfileBinding) -> list[tuple[str, str]]:
    """What a binding accepts, one limit per row. A profile with no layout here, such as one a fork adds, shows
    every limit as its binding declares it."""
    limits = binding.limits
    if limits.profile == "base.planar_move/1":
        rows = [
            ("command", f"relative move of {limits.control_point!r} in {', '.join(limits.frames)}"),
            ("distance", f"up to {limits.max_distance_m:g} m, turn up to {math.degrees(limits.max_turn_rad):g} deg"),
            (
                "speed",
                f"forward {limits.max_forward_m_s:g}, left {limits.max_left_m_s:g} m/s, "
                f"yaw {limits.max_yaw_rate_rad_s:g} rad/s",
            ),
            (
                "reached",
                f"within {limits.position_tolerance_m:g} m and {math.degrees(limits.yaw_tolerance_rad):g} deg, "
                f"settled {limits.settle_time_s:g} s",
            ),
        ]
        if limits.brake_lead_s > 0:
            rows.append(("brake lead", f"{limits.brake_lead_s:g} s"))
        return rows
    if limits.profile == "base.planar_velocity/1":
        rows = [
            ("command", f"velocity of {limits.control_point!r} in {', '.join(limits.frames)}"),
            ("forward", f"up to {limits.max_forward_m_s:g} m/s"),
            ("left", f"up to {limits.max_left_m_s:g} m/s"),
            ("yaw", f"up to {limits.max_yaw_rate_rad_s:g} rad/s"),
        ]
        if limits.min_update_validity_wall_s is not None:
            validity = f"{limits.min_update_validity_wall_s:g} to {limits.max_update_validity_wall_s:g} s"
            rows.append(("stream", f"each target valid for {validity}"))
        rows.append(
            (
                "timed goal",
                f"{limits.transient_s:g} to {limits.max_goal_duration_s:g} s, faster than "
                f"{limits.max_tracking_error_m_s:g} m/s or {limits.max_tracking_error_rad_s:g} rad/s "
                "(slower or shorter travel cannot be verified)",
            )
        )
        return rows
    if limits.profile == "joints.trajectory/1":
        rows = [(j.name, f"{j.min_position:g} to {j.max_position:g} {j.unit}") for j in limits.joints]
        return [*rows, ("trajectory", f"up to {limits.max_points} waypoints and {limits.max_duration_s:g} s")]
    if limits.profile == "joints.smooth/1":
        rows = [
            (
                j.name,
                f"{j.min_position:g} to {j.max_position:g} {j.unit} "
                f"(max {j.max_velocity:g}/s, {j.max_acceleration:g}/s²)",
            )
            for j in limits.joints
        ]
        return [
            *rows,
            ("smooth", f"auto-timed C2 quintic, up to {limits.max_duration_s:g} s, goal tol {limits.goal_tolerance:g}"),
        ]
    if limits.profile == "hand.posture/1":
        return [("postures", ", ".join(sorted(limits.postures)))]
    if limits.profile == "gripper.width/1":
        return [
            ("width", f"{limits.min_width_m:g} to {limits.max_width_m:g} m"),
            ("completes on", ", ".join(limits.complete_on)),
        ]
    if limits.profile == "gripper.grasp/1":
        return [
            ("width", f"empty <= {limits.empty_width_m:g} m, max {limits.max_width_m:g} m"),
            ("settle", f"within {limits.still_tolerance_m:g} m for {limits.settle_time_s:g} s"),
        ]
    if limits.profile == "tool.pose.linear/1":
        low, high = limits.workspace_min_m, limits.workspace_max_m
        return [
            ("command", f"pose of {limits.control_point!r} in {', '.join(limits.frames)}, straight line"),
            ("workspace", ", ".join(f"{a} {lo:g} to {hi:g} m" for a, lo, hi in zip("xyz", low, high, strict=True))),
            (
                "speed",
                f"{limits.min_speed_m_s:g} to {limits.max_speed_m_s:g} m/s (default {limits.default_speed_m_s:g})",
            ),
            (
                "reached",
                f"within {limits.position_tolerance_m:g} m and {limits.orientation_tolerance_rad:g} rad by default; "
                f"a goal may allow up to {limits.max_position_tolerance_m:g} m and "
                f"{limits.max_orientation_tolerance_rad:g} rad",
            ),
        ]
    return [(name, _flat(value)) for name, value in limits.model_dump(exclude={"profile"}).items()]


def _description_text(d: RobotDescription) -> str:
    loop, limits = d.control_loop, d.limits
    session = f"held by {d.session.principal}, expires in {d.session.expires_in_s:.0f} s" if d.session.held else "free"
    timing = f"{loop.ticks} ticks, longest interval {loop.worst_interval_s:.3g} s"
    if loop.execution_lag_s is not None:
        timing += f", execution lag {loop.execution_lag_s:.3g} s"

    def cameras(kind: str) -> str:
        found = [
            s.id + (f" (live video, {s.video_fps:g} fps)" if s.video_fps else "") for s in d.sensors if s.kind == kind
        ]
        return ", ".join(found) or "none"

    physics = {"none": "no physics", "simulated": "simulated physics", "real": "a physical robot"}[d.backend.physics]
    lines = [
        f"{d.robot_id}  ({d.backend.kind} backend, {physics})",
        textwrap.fill(d.backend.notice, _width(), initial_indent="  ", subsequent_indent="  "),
        "",
        _columns(
            [
                ("context", d.context_id),
                ("world", f"{d.world_id}  (boot {d.boot_id})"),
                ("mode", f"{d.mode}, {d.clock_mode} clock, control period {loop.period_s:g} s"),
                ("timing", timing),
                ("session", session),
                ("frames", ", ".join(d.frames)),
                ("cameras", cameras("camera")),
                ("spectators", f"{cameras('spectator_camera')}  (for people; never in observations)"),
                ("management", ", ".join(d.management) or "none"),
            ]
        ),
    ]
    if d.backend.notes:
        lines += ["", "notes"]
        for note in d.backend.notes:
            lines.append(textwrap.fill(note, _width(), initial_indent="  - ", subsequent_indent="    "))
    lines += [
        "",
        "profiles",
    ]
    for binding in d.profiles:
        state = "" if binding.available else f"  UNAVAILABLE: {binding.unavailable_reason}"
        lines.append(f"  {binding.profile} on {binding.target!r} ({' and '.join(binding.modes)}){state}")
        rows = [*_limit_rows(binding), ("controller", binding.controller), ("assistance", binding.assistance)]
        lines.append(_columns(rows, indent=4))
    lines += ["", "resources"]
    rows = []
    for resource in d.resources:
        using = f"used by {resource.activity}" if resource.activity else "idle"
        if resource.queued:
            using += f" (queued: {', '.join(resource.queued)})"
        held = (
            f"holds {resource.retained.kind} {_flat(resource.retained.target)}"
            if resource.retained
            else "holds nothing"
        )
        rows.append((resource.id, resource.condition + (f" ({resource.fault})" if resource.fault else ""), using, held))
    lines.append(_columns(rows))
    together = "; ".join(" + ".join(group) for group in d.concurrent_groups) or "one resource at a time"
    lines += [
        "",
        "limits",
        _columns(
            [
                ("together", together),
                ("request", f"{limits.max_request_bytes} bytes"),
                (
                    "session",
                    f"{limits.default_session_lifetime_wall_s:g} s by default, "
                    f"{limits.max_session_lifetime_wall_s:g} s at most",
                ),
                (
                    "deadlines",
                    f"{limits.default_max_execution_s:g} s execution and {limits.default_max_wall_s:g} s wall "
                    f"by default, {limits.max_deadline_s:g} s at most",
                ),
                ("events", f"{limits.max_event_subscribers} readers at once"),
                (
                    "video",
                    f"{limits.max_video_viewers} viewers at once; "
                    f"a link must be opened within {limits.video_link_lifetime_s:g} s",
                ),
                ("unavailable", f"persistent stream channel: {d.persistent_channel.reason}"),
            ]
        ),
        "  (homunculus --json describe lists every limit)",
    ]
    return "\n".join(lines)


def _trace_summary_text(out_dir: Path, summary: TraceSummary, contact_sheet: Path | None) -> str:
    rows = [
        ("trace", str(out_dir)),
        ("robot", f"{summary.robot_id} ({summary.physics})"),
        ("ticks", f"{summary.tick_count} over {summary.duration_s:.2f} s" + (" (GAP)" if summary.tick_gap else "")),
        ("frames", str(summary.frame_count)),
    ]
    if contact_sheet is not None:
        rows.append(("contact sheet", str(contact_sheet)))
    for rid, joints in summary.joints.items():
        worst_peak = max(
            (s.peak_error_vs_ref for s in joints.values() if s.peak_error_vs_ref is not None), default=None
        )
        if worst_peak is not None:
            rows.append((f"{rid} tracking", f"peak error vs ref {worst_peak:.4g}"))
    return _columns(rows)


def _diff_text(diff: TraceDiff) -> str:
    header = (
        f"trace diff: {diff.robot_a} ({diff.physics_a}) vs {diff.robot_b} ({diff.physics_b})\n"
        f"  A: {diff.trace_a}  ({diff.tick_count_a} ticks, {diff.duration_a_s:.2f} s"
        f"{', GAP' if diff.gap_a else ''})\n"
        f"  B: {diff.trace_b}  ({diff.tick_count_b} ticks, {diff.duration_b_s:.2f} s"
        f"{', GAP' if diff.gap_b else ''})\n"
        f"  overlap: {diff.overlap_s:.2f} s"
    )
    rows: list[tuple[str, ...]] = [("RESOURCE", "JOINT", "RMSE", "PEAK", "BIAS", "FINAL")]
    for rid, joints in diff.joints.items():
        for jname, item in joints.items():
            rows.append(
                (
                    rid,
                    jname,
                    f"{item.rmse:.4f}",
                    f"{item.peak_delta:.4f}",
                    f"{item.mean_bias:+.4f}",
                    f"{item.final_delta:+.4f}",
                )
            )
    if len(rows) == 1:
        return header + "\n  no common resources or joints to compare"
    return header + "\n\n" + _columns(rows, indent=2)


def _observation_text(observation: Observation, saved: list[Path]) -> str:
    lines = [f"observation {observation.observation_id}  (sequence {observation.sequence}, {observation.context_id})"]
    for rid, sample in observation.samples.items():
        captured = int(sample.capture_time_ns) / 1e9
        validity = "valid" if sample.valid else "INVALID: do not treat as current"
        lines.append(
            f"  {rid}: {validity}, {sample.provenance}, captured at {captured:.3f} s ({sample.clock_id} clock)"
        )
        ordered = sorted(sample.values.items(), key=lambda item: item[0] not in ("positions", "velocities"))
        if ordered:
            lines.append(_columns([(key, _flat(value)) for key, value in ordered], indent=4))
    for image, path in zip(observation.images, saved, strict=True):
        if image.calibration == "uncalibrated" or image.camera_pose is None:
            taken = "uncalibrated (no intrinsics or camera pose)"
        else:
            pose = image.camera_pose
            taken = (
                f"[{image.calibration}] lens {_flat(image.focal_px)} px focal, centre {_flat(image.principal_px)} px; "
                f"camera at {_flat(pose.position_m)} m, orientation xyzw {_flat(pose.orientation_xyzw)} in "
                f"{pose.frame_id} (optical axes: x right, y down, z forward)"
            )
        lines += [
            f"  image {image.sensor} {image.kind} {image.width}x{image.height} {image.media_type}: {path}",
            textwrap.fill(taken, _width(), initial_indent="    ", subsequent_indent="    "),
        ]
    if observation.transforms:
        frames = ", ".join(dict.fromkeys(tf.child for tf in observation.transforms))
        lines.append(f"  transforms ({len(observation.transforms)} edges): {frames}")
    return "\n".join(lines)


def _session_text(session: Session) -> str:
    if session.state != "active":
        return f"session {session.session_id}: {session.state} ({session.reason})"
    return (
        f"session {session.session_id}: active for {session.principal} in {session.context_id}, "
        f"expires in {session.expires_in_s:.0f} s"
    )


def _goal_text(goal: Goal) -> str:
    action = goal.contract.action
    reason = f" ({goal.result.reason})" if goal.result and goal.result.reason != goal.state else ""
    rows = [("profile", f"{action.profile} on {action.target!r}; resources {', '.join(goal.contract.resources)}")]
    rows.append(("deadlines", f"{goal.contract.max_execution_s:g} s execution, {goal.contract.max_wall_s:g} s wall"))
    if goal.contract.after_goal_id:
        rows.append(("after", goal.contract.after_goal_id))
    if goal.contract.replace_goal_id:
        rows.append(("replaces", goal.contract.replace_goal_id))
    if goal.result:
        if goal.result.detail:
            rows.append(("detail", goal.result.detail))
        if goal.result.measurements:
            rows.append(("measured", _flat(goal.result.measurements)))
        if goal.result.completion_observation_id:
            rows.append(("evidence", f"observation {goal.result.completion_observation_id}"))
        if goal.result.stop_confirmed is not None:
            confirmed = "confirmed by measurement" if goal.result.stop_confirmed else "NOT CONFIRMED"
            rows.append(("stop", confirmed))
        if goal.retained:
            held = f"{goal.retained.kind} at {_flat(goal.retained.target)}"
        else:
            held = "unknown: the stop was not confirmed" if goal.result.stop_confirmed is False else "not recorded"
        rows.append(("left holding", held))
    return f"goal {goal.goal_id}: {goal.state}{reason}\n" + _columns(rows)


def _stream_text(stream: Stream) -> str:
    state = stream.state + (
        f" ({stream.closure}{': ' + stream.detail if stream.detail else ''})" if stream.closure else ""
    )
    applied = "none yet" if stream.applied_sequence is None else str(stream.applied_sequence)
    rows = [
        ("profile", f"{stream.profile} on {stream.target!r}"),
        ("sequence", f"accepted {stream.accepted_sequence}, applied {applied}"),
    ]
    if stream.state == "open":
        rows.append(("expires", f"in {stream.expires_in_s:.2f} s unless a newer target arrives"))
    return f"stream {stream.stream_id}: {state}\n" + _columns(rows)


def _operation_text(operation: Operation) -> str:
    reason = f" ({operation.reason}{': ' + operation.detail if operation.detail else ''})" if operation.reason else ""
    rows = [("resources", _flat(operation.resources) if operation.resources else "pending")]
    if operation.outcome:
        rows.append(("outcome", _flat(operation.outcome)))
    if operation.new_context_id:
        rows.append(("new context", f"{operation.new_context_id}; open a new session to continue"))
    return f"{operation.kind} {operation.operation_id}: {operation.state}{reason}\n" + _columns(rows)


# --------------------------------------------------------------------------
# Robot commands
# --------------------------------------------------------------------------


@contextmanager
def _robot(args: argparse.Namespace) -> Iterator[RobotClient]:
    """A client for the selected target. What it learns (session, last goal) is saved as soon as it learns it,
    so another command can act on a goal while this one still waits for it."""
    store = TargetStore()
    with RobotClient(store.get(args.target), on_change=store.save) as client:
        yield client


def _source(path: str) -> str:
    """What messages call an input file: its path, or standard input for `-`."""
    return "standard input" if path == "-" else path


def _read_json(path: str) -> Any:
    source = _source(path)
    try:
        # Bytes, which json.loads decodes itself: UTF-8, with or without a byte-order mark. Standard input is
        # read as file descriptor 0, because sys.stdin is None when the command starts with it closed.
        with open(0 if path == "-" else path, "rb", closefd=path != "-") as file:
            return json.loads(file.read())
    except OSError as error:
        raise UsageError(f"cannot read {source}: {error.strerror}") from None
    except UnicodeDecodeError:
        raise UsageError(f"{source} is not valid JSON: it is not UTF-8 text") from None
    except json.JSONDecodeError as error:
        raise UsageError(
            f"{source} is not valid JSON: {error.msg} at line {error.lineno}, column {error.colno}"
        ) from None


def _request_file(path: str, model: type[BaseModel], payload: str | None = None) -> dict[str, Any]:
    """The fields of a request file: a request as the service takes it, or only its `payload` part.

    A request may leave out what the CLI fills in: its ID, the recorded session and context, and for a
    stream the basis observation and the sequence number. What it does state is sent as written. A field
    that such a request does not have is refused here, since the service would never see it.
    """
    document, source = _read_json(path), _source(path)
    if not isinstance(document, dict):
        raise UsageError(f"{source} must hold a JSON object")
    request = {payload: document} if payload is not None and payload not in document else document
    unknown = sorted(request.keys() - model.model_fields.keys())
    if unknown:
        raise UsageError(f"{source}: unknown field {unknown[0]!r}; a request holds: {', '.join(model.model_fields)}")
    return request


def _parse(model: Any, document: Any, source: str) -> Any:
    try:
        return TypeAdapter(model).validate_python(document)
    except ValidationError as error:
        first = error.errors()[0]
        if first["type"] == "union_tag_invalid":
            known = first["ctx"]["expected_tags"]
            raise UsageError(f"{source}: unknown motion profile {first['ctx']['tag']!r}; known: {known}") from None
        problems = "; ".join(
            f"{'.'.join(str(part) for part in e['loc']) or 'document'}: {e['msg']}" for e in error.errors()[:4]
        )
        raise UsageError(f"{source} is not a valid request: {problems}") from None


def _binding(
    client: RobotClient,
    profile: str,
    on: str | None,
    mode: str,
    *,
    description: RobotDescription | None = None,
) -> ProfileBinding:
    """Find where this robot offers a profile, from its own description, before sending anything."""
    description = description or client.describe()
    offered = [b for b in description.profiles if b.profile == profile and mode in b.modes]
    if on is not None:
        offered = [b for b in offered if b.target == on]
    if len(offered) == 1:
        return offered[0]
    everything = ", ".join(f"{b.profile} on {b.target!r} ({'/'.join(b.modes)})" for b in description.profiles)
    if not offered:
        where = f" on {on!r}" if on else ""
        raise RobotError(
            "unsupported_profile",
            f"{description.robot_id} does not offer {profile} as a {mode}{where}; it offers: {everything}",
        )
    choices = ", ".join(b.target for b in offered)
    raise UsageError(f"{profile} is offered on several targets ({choices}); choose one with --on")


def _abs_path(raw: str) -> Path:
    return Path(os.path.abspath(Path(raw).expanduser()))


def _goal_exit_code(goal: Goal) -> int:
    return OK if goal.state in ("accepted", "executing", "finishing", "succeeded") else FAILED


def _rgb_image(obs: Observation, camera: str) -> ImageHandle:
    rgb = next((img for img in obs.images if img.sensor == camera and img.kind == "rgb"), None)
    if rgb is None:
        raise RobotError("unsupported_sensor", f"camera {camera!r} returned no rgb image")
    return rgb


def _calibrated_frame_tf(obs: Observation, target_frame: str, control_point: str, exec_frame: str) -> Pose:
    source_frame = control_point if target_frame == "tool" else target_frame
    tf, cal = resolve_transform(obs.transforms, source_frame, exec_frame)
    if cal == "uncalibrated":
        raise RobotError("uncalibrated_sensor", f"frame {target_frame!r} is uncalibrated")
    return tf


def describe(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        description = client.describe()
    _emit(args, description, _description_text(description))
    return OK


def _crop_rgb_images(
    observation: Observation, saved: list[Path], crop: tuple[int, int, int, int]
) -> list[Path | None]:
    from PIL import Image

    x, y, w, h = crop
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise UsageError("--crop requires X >= 0, Y >= 0, W > 0, H > 0")
    out: list[Path | None] = []
    for image, path in zip(observation.images, saved, strict=True):
        if image.kind != "rgb":
            out.append(None)
            continue
        with Image.open(path) as img:
            left = min(x, img.width)
            top = min(y, img.height)
            right = min(x + w, img.width)
            bottom = min(y + h, img.height)
            if right <= left or bottom <= top:
                raise UsageError(
                    f"--crop {x} {y} {w} {h} is outside {image.sensor} image bounds {img.width}x{img.height}"
                )
            crop_path = path.with_name(f"{path.stem}_crop.jpg")
            img.crop((left, top, right, bottom)).convert("RGB").save(crop_path, "JPEG", quality=92)
            out.append(crop_path)
    return out


def _observation_moved(previous: Observation, current: Observation) -> bool:
    """Return True if any valid base pose (>1 cm or >1 deg) or joint position (>0.01 rad) changed."""
    for rid, sample in current.samples.items():
        prior = previous.samples.get(rid)
        if not sample.valid or prior is None or not prior.valid:
            return True
        cur_pos = sample.values.get("positions")
        old_pos = prior.values.get("positions")
        if not isinstance(cur_pos, Mapping) or not isinstance(old_pos, Mapping):
            continue
        if "x_m" in cur_pos and "y_m" in cur_pos and "x_m" in old_pos and "y_m" in old_pos:
            dist = math.hypot(
                float(cur_pos["x_m"]) - float(old_pos["x_m"]),
                float(cur_pos["y_m"]) - float(old_pos["y_m"]),
            )
            if dist >= 0.01:
                return True
            if "yaw_rad" in cur_pos and "yaw_rad" in old_pos:
                dyaw = abs(math.remainder(float(cur_pos["yaw_rad"]) - float(old_pos["yaw_rad"]), 2.0 * math.pi))
                if dyaw >= math.radians(1.0):
                    return True
            continue
        for joint, val in cur_pos.items():
            if joint in old_pos and abs(float(val) - float(old_pos[joint])) >= 0.01:
                return True
    return False


def observe(args: argparse.Namespace) -> int:
    if args.count is not None and args.count < 1:
        raise UsageError("--count must be at least 1")
    if args.follow and args.every <= 0:
        raise UsageError("--every must be greater than 0")
    crop = tuple(args.crop) if args.crop is not None else None
    if crop is not None and not args.camera:
        raise UsageError("--crop requires --camera NAME (or --camera all)")
    directory = _abs_path(args.save) if args.save else TargetStore().home / "images"
    with _robot(args) as client:
        cameras = resolve_cameras(client.describe(), args.camera) if "all" in args.camera else list(args.camera)
        if not args.follow:
            observation = client.observe(cameras, args.after_sequence, args.wait)
            saved = client.save_images(observation, directory)
            crops = _crop_rgb_images(observation, saved, crop) if crop is not None else [None] * len(saved)
            document = observation.model_dump(mode="json")
            for image, path, crop_path in zip(document["images"], saved, crops, strict=True):
                image["file"] = str(path)
                if crop_path is not None:
                    image["crop_file"] = str(crop_path)
            text = _observation_text(observation, saved)
            crop_lines = [f"  crop: {p}" for p in crops if p is not None]
            if crop_lines:
                text += "\n" + "\n".join(crop_lines)
            _emit(args, document, text)
            return OK
        seen = 0
        previous: Observation | None = None
        while args.count is None or seen < args.count:
            started = time.monotonic()
            observation = client.observe(cameras)
            saved = client.save_images(observation, directory)
            crops = _crop_rgb_images(observation, saved, crop) if crop is not None else [None] * len(saved)
            unchanged = previous is not None and not _observation_moved(previous, observation)
            previous = observation
            document = observation.model_dump(mode="json")
            for image, path, crop_path in zip(document["images"], saved, crops, strict=True):
                image["file"] = str(path)
                if crop_path is not None:
                    image["crop_file"] = str(crop_path)
            if unchanged:
                document["unchanged"] = True
                print("warning: robot pose unchanged since previous capture", file=sys.stderr, flush=True)
            if args.json:
                print(json.dumps(document), flush=True)
            else:
                text = _observation_text(observation, saved)
                crop_lines = [f"  crop: {p}" for p in crops if p is not None]
                if crop_lines:
                    text += "\n" + "\n".join(crop_lines)
                print(text, flush=True)
            seen += 1
            if args.count is not None and seen >= args.count:
                break
            remaining = args.every - (time.monotonic() - started)
            if remaining > 0:
                time.sleep(remaining)
    return OK


@contextmanager
def _stop_on_signals(*sigs: signal.Signals) -> Iterator[threading.Event]:
    """Return an Event set by SIGTERM/SIGINT on the main thread, restoring previous handlers on exit."""
    stop = threading.Event()
    if threading.current_thread() is not threading.main_thread():
        yield stop
        return
    previous = [(sig, signal.getsignal(sig)) for sig in sigs]

    def _handle(_signum: int, _frame: Any) -> None:
        stop.set()

    for sig in sigs:
        signal.signal(sig, _handle)
    try:
        yield stop
    finally:
        for sig, old in previous:
            signal.signal(sig, old)


def record(args: argparse.Namespace) -> int:
    if args.every <= 0:
        raise UsageError("--every must be greater than 0")
    if args.max_frames is not None and args.max_frames < 1:
        raise UsageError("--max-frames must be at least 1")
    if args.duration is not None and args.duration <= 0:
        raise UsageError("--duration must be greater than 0")
    out_dir = _abs_path(args.out)
    with _robot(args) as client, _stop_on_signals(signal.SIGTERM, signal.SIGINT) as stop_event:
        cameras = resolve_cameras(client.describe(), args.camera) if args.camera else []
        if args.contact_sheet and not cameras:
            raise UsageError("--contact-sheet requires at least one --camera")
        recorded = record_stream(
            client,
            out_dir=out_dir,
            cameras=cameras,
            every_s=args.every,
            duration_s=args.duration,
            max_frames=args.max_frames,
            contact_sheet=args.contact_sheet,
            stop_event=stop_event,
        )
    document = {
        "out_dir": str(recorded.out_dir),
        "summary": recorded.summary.model_dump(mode="json"),
        "contact_sheet": str(recorded.contact_sheet) if recorded.contact_sheet else None,
    }
    _emit(args, document, _trace_summary_text(recorded.out_dir, recorded.summary, recorded.contact_sheet))
    return OK


def diff_cmd(args: argparse.Namespace) -> int:
    result = diff_traces(_abs_path(args.trace_a), _abs_path(args.trace_b))
    _emit(args, result, _diff_text(result))
    return OK


def video(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        link = client.video_link(args.camera)
    text = (
        f"camera {link.camera}, live at {link.fps:g} frames a second:\n  {link.url}\n"
        f"Open it in a browser within {link.expires_in_s:g} s. Anyone who has the link can watch, without a token."
    )
    _emit(args, link, text)
    return OK


def session_open(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        session = client.open_session(args.lifetime, args.takeover, args.request_id)
    _emit(args, session, _session_text(session))
    return OK


def session_renew(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        session = client.renew_session(args.lifetime)
    _emit(args, session, _session_text(session))
    return OK


def session_close(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        session = client.close_session()
    _emit(args, session, _session_text(session))
    return OK


def _submit(args: argparse.Namespace, client: RobotClient, action: Action, **settings: Any) -> int:
    """Shared tail of every goal command: check only, or submit and optionally wait/record the outcome."""
    settings.setdefault("max_execution_s", args.max_execution)
    settings.setdefault("max_wall_s", args.max_wall)
    settings.setdefault("after_goal_id", args.after_goal_id)
    settings.setdefault("replace_goal_id", args.replace_goal_id)
    if settings.get("after_goal_id") is not None and settings.get("replace_goal_id") is not None:
        raise UsageError("give at most one of --after / after_goal_id or --replace / replace_goal_id")
    wants_trace = bool(args.frames is not None or args.save is not None or args.contact_sheet or args.camera)
    if wants_trace:
        if args.dry_run:
            raise UsageError("--frames / --save / --camera / --contact-sheet cannot be combined with --dry-run")
        if not args.wait:
            raise UsageError("--frames / --save / --camera / --contact-sheet requires --wait")
        if args.frames is not None and args.frames < 1:
            raise UsageError("--frames must be at least 1")
    if args.dry_run:
        # The goal as it would be submitted, deadlines and start conditions included. A session is not needed.
        proposed = {name: settings[name] for name in GoalSpec.model_fields if name in settings}
        validation = client.validate(goal=GoalSpec(action=action, **proposed))
        text = f"valid: {action.profile} on {action.target!r} would use {', '.join(validation.resources)}"
        _emit(args, validation, text + "\n  nothing was reserved or sent to the robot")
        return OK
    with ExitStack() as stack:
        auto_session = not getattr(args, "no_session", False) and settings.get("session_id") is None
        if auto_session and not client.describe().session.held:
            if args.wait or wants_trace:
                stack.enter_context(client.session())
            else:
                client.open_session()
        if wants_trace:
            requested_cams = (
                list(args.camera) if args.camera else (["all"] if (args.frames or args.contact_sheet) else [])
            )
            resolved_cams = resolve_cameras(client.describe(), requested_cams) if requested_cams else []
            if (args.frames or args.contact_sheet) and not resolved_cams:
                raise UsageError("this robot has no cameras to capture frames from; omit --frames/--contact-sheet")
            out_dir = (
                _abs_path(args.save) if args.save else TargetStore().home / "traces" / f"trace-{secrets.token_hex(4)}"
            )
            with _waiting("recorded goal", GOAL_GOES_ON):
                recorded = record_goal(
                    client,
                    lambda: client.submit_goal(action, request_id=args.request_id, **settings),
                    out_dir=out_dir,
                    cameras=resolved_cams,
                    frames_n=args.frames,
                    timeout_s=args.timeout,
                    contact_sheet=args.contact_sheet,
                )
            goal = recorded.goal
            document = goal.model_dump(mode="json")
            document["trace"] = {
                "out_dir": str(recorded.out_dir),
                "summary": recorded.summary.model_dump(mode="json"),
                "contact_sheet": str(recorded.contact_sheet) if recorded.contact_sheet else None,
            }
            trace_note = "\n" + _trace_summary_text(recorded.out_dir, recorded.summary, recorded.contact_sheet)
            _emit(args, document, _goal_text(goal) + trace_note)
            return _goal_exit_code(goal)
        goal = client.submit_goal(action, request_id=args.request_id, **settings)
        if args.wait:
            with _waiting(f"goal {goal.goal_id}", GOAL_GOES_ON):
                goal = client.wait_goal(goal.goal_id, args.timeout)
        hint = "" if goal.state in TERMINAL_GOAL_STATES else "\n  follow it with: homunculus goal inspect --wait"
        _emit(args, goal, _goal_text(goal) + hint)
        return _goal_exit_code(goal)


def goal_submit(args: argparse.Namespace) -> int:
    request, source = _request_file(args.file, GoalSubmit, "action"), _source(args.file)  # or a bare action
    for field, flag, given in (
        ("request_id", "--request-id", args.request_id),
        ("max_execution_s", "--max-execution", args.max_execution),
        ("max_wall_s", "--max-wall", args.max_wall),
        ("after_goal_id", "--after", args.after_goal_id),
        ("replace_goal_id", "--replace", args.replace_goal_id),
    ):
        if field in request and given is not None:
            raise UsageError(f"{source} holds {field} and {flag} was given as well; give it once")
    action = _parse(Action, request.pop("action"), f"{source}: action")
    if request.get("start_conditions") is not None:
        request["start_conditions"] = _parse(
            StartConditions, request["start_conditions"], f"{source}: start_conditions"
        )
    args.request_id = request.pop("request_id", args.request_id)
    with _robot(args) as client:
        return _submit(args, client, action, **request)


def _parse_joint_assignment(assignment: str) -> tuple[str, float, bool]:
    """Parse JOINT=VALUE, JOINT+=DELTA, or JOINT-=DELTA into (name, value, is_relative)."""
    for op, sign in (("+=", 1.0), ("-=", -1.0), ("=", 1.0)):
        if op in assignment:
            name, _, raw = assignment.partition(op)
            try:
                value = float(raw)
            except ValueError:
                value = math.nan
            if name and math.isfinite(value):
                return name, sign * value, op != "="
            break
    raise UsageError(f"expected JOINT=POSITION (or JOINT+=DELTA), got {assignment!r} (for example: joint4=-2.2)")


def goal_joints(args: argparse.Namespace) -> int:
    if args.smooth and args.duration is not None:
        raise UsageError(
            "--smooth computes the shortest duration automatically; use --min-duration instead of --duration"
        )
    if args.duration is not None and (args.speed_scale is not None or args.min_duration is not None):
        raise UsageError("--speed-scale and --min-duration apply to smooth moves; omit --duration or pass --smooth")
    parsed = [_parse_joint_assignment(item) for item in args.joint]
    if len({name for name, _, _ in parsed}) != len(parsed):
        raise UsageError("name each joint at most once")
    with _robot(args) as client:
        description = client.describe()
        smooth_available = any(
            b.profile == "joints.smooth/1" and "goal" in b.modes and (args.on is None or b.target == args.on)
            for b in description.profiles
        )
        use_smooth = (
            args.smooth
            or args.speed_scale is not None
            or args.min_duration is not None
            or (args.duration is None and smooth_available)
        )
        profile_name = "joints.smooth/1" if use_smooth else "joints.trajectory/1"
        binding = _binding(client, profile_name, args.on, "goal", description=description)

        needs_current = args.relative or any(is_rel for _, _, is_rel in parsed)
        current: Mapping[str, float] = {}
        if needs_current:
            obs = client.observe()
            sample = obs.samples.get(binding.resources[0])
            if sample is None or not sample.valid:
                raise RobotError("start_condition_failed", f"no valid measurement for {binding.resources[0]!r}")
            current = sample.values["positions"]

        names: list[str] = []
        positions: list[float] = []
        for name, value, is_rel in parsed:
            if args.relative or is_rel:
                if name not in current:
                    raise UsageError(
                        f"unknown joint {name!r} for relative move; measured joints: {', '.join(sorted(current))}"
                    )
                value = current[name] + value
            names.append(name)
            positions.append(value)

        action: Action
        if use_smooth:
            action = JointSmoothGoal(
                profile="joints.smooth/1",
                target=binding.target,
                positions=dict(zip(names, positions, strict=True)),
                speed_scale=1.0 if args.speed_scale is None else args.speed_scale,
                min_duration_s=args.min_duration,
                path_tolerance=args.path_tolerance,
                goal_tolerance=args.goal_tolerance,
            )
        else:
            duration = 2.0 if args.duration is None else args.duration
            point = TrajectoryPoint(time_s=duration, positions=positions, velocities=[0.0] * len(positions))
            action = JointTrajectoryGoal(
                profile="joints.trajectory/1",
                target=binding.target,
                joints=names,
                points=[point],
                path_tolerance=args.path_tolerance,
                goal_tolerance=args.goal_tolerance,
            )
        return _submit(args, client, action)


def goal_gripper(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        binding = _binding(client, "gripper.width/1", args.on, "goal")
        action = GripperWidthGoal(profile="gripper.width/1", target=binding.target, width_m=args.width)
        return _submit(args, client, action)


def goal_grasp(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        binding = _binding(client, "gripper.grasp/1", args.on, "goal")
        action = GripperGraspGoal(
            profile="gripper.grasp/1",
            target=binding.target,
            min_width_m=args.min_width,
            max_width_m=args.max_width,
        )
        return _submit(args, client, action)


def goal_hand(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        binding = _binding(client, "hand.posture/1", args.on, "goal")
        action = HandPostureGoal(profile="hand.posture/1", target=binding.target, posture=args.posture)
        return _submit(args, client, action)


def goal_pose(args: argparse.Namespace) -> int:
    has_pos = args.position is not None and len(args.position) > 0
    if has_pos and args.delta is not None:
        raise UsageError("give either absolute X Y Z or --delta DX DY DZ, not both")
    if not has_pos and args.delta is None:
        raise UsageError("give absolute X Y Z (with --orientation) or --delta DX DY DZ")
    if has_pos and len(args.position) != 3:
        raise UsageError("position requires three numbers: X Y Z")
    if has_pos and args.orientation is None:
        raise UsageError("absolute pose requires --orientation QX QY QZ QW")
    with _robot(args) as client:
        binding = _binding(client, "tool.pose.linear/1", args.on, "goal")
        exec_frame = binding.limits.frames[0]
        target_frame = args.frame
        if args.delta is not None:
            obs = client.observe()
            sample = obs.samples.get(binding.resources[0])
            tool = sample.values.get("tool") if sample and sample.valid else None
            if not isinstance(tool, Mapping) or "position_m" not in tool or "orientation_xyzw" not in tool:
                raise RobotError("start_condition_failed", f"no live tool pose available on {binding.resources[0]!r}")
            cur_pos = list(tool["position_m"])
            cur_quat = list(tool["orientation_xyzw"])
            source_frame = binding.limits.control_point if target_frame == "tool" else target_frame
            if source_frame == exec_frame:
                delta_exec = list(args.delta)
                orientation = list(args.orientation) if args.orientation is not None else cur_quat
            else:
                tf = _calibrated_frame_tf(obs, target_frame, binding.limits.control_point, exec_frame)
                delta_exec = rotate_vec(tf.orientation_xyzw, args.delta)
                orientation = (
                    quat_mul(tf.orientation_xyzw, args.orientation) if args.orientation is not None else cur_quat
                )
            position = [c + d for c, d in zip(cur_pos, delta_exec, strict=True)]
            frame_id = exec_frame
        else:
            position = list(args.position)
            orientation = list(args.orientation)
            if target_frame in binding.limits.frames:
                frame_id = target_frame
            else:
                tf = _calibrated_frame_tf(client.observe(), target_frame, binding.limits.control_point, exec_frame)
                position, orientation = compose_tf(tf.position_m, tf.orientation_xyzw, position, orientation)
                frame_id = exec_frame
        action = ToolPoseGoal(
            profile="tool.pose.linear/1",
            target=binding.target,
            frame_id=frame_id,
            position_m=position,
            orientation_xyzw=orientation,
            speed_m_s=args.speed,
            position_tolerance_m=args.position_tolerance,
            orientation_tolerance_rad=args.orientation_tolerance,
        )
        return _submit(args, client, action)


def ground_pose(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        obs = client.observe()
    pose, calibration = resolve_transform(obs.transforms, args.frame, args.in_frame)
    document = {
        "frame": args.frame,
        "in_frame": args.in_frame,
        "calibration": calibration,
        "pose": pose.model_dump(mode="json"),
    }
    text = f"{args.frame} in {args.in_frame} ({calibration}):\n" + _columns(
        [
            ("position_m", _flat(pose.position_m)),
            ("orientation_xyzw", _flat(pose.orientation_xyzw)),
        ]
    )
    _emit(args, document, text)
    return OK


def ground_project(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        obs = client.observe([args.camera])
    rgb = _rgb_image(obs, args.camera)
    u, v, depth_m = project(args.point, rgb, transforms=obs.transforms, frame_id=args.frame)
    document = {
        "camera": args.camera,
        "calibration": rgb.calibration,
        "pixel_uv": [u, v],
        "depth_m": depth_m,
        "in_bounds": 0.0 <= u < rgb.width and 0.0 <= v < rgb.height,
    }
    text = f"projected {_flat(args.point)} ({args.frame}) into {args.camera} ({rgb.calibration}):\n" + _columns(
        [
            ("pixel_uv", f"[{u:.2f}, {v:.2f}] px (image {rgb.width}x{rgb.height})"),
            ("depth_m", f"{depth_m:.4f} m"),
        ]
    )
    _emit(args, document, text)
    return OK


def _sample_depth_m(depth_bytes: bytes, pixel_uv: list[float]) -> float:
    """Sample metric depth (metres) at pixel (u, v) from an aligned float32 .npy depth image."""
    import io

    import numpy as np

    arr = np.load(io.BytesIO(depth_bytes), allow_pickle=False)
    if arr.ndim != 2:
        raise RobotError("backend_error", f"expected 2D depth image, got shape {tuple(arr.shape)}")
    height, width = arr.shape
    u = round(pixel_uv[0])
    v = round(pixel_uv[1])
    if not (0 <= u < width and 0 <= v < height):
        raise UsageError(f"pixel [{pixel_uv[0]:g}, {pixel_uv[1]:g}] is outside depth image {width}x{height}")
    val = float(arr[v, u])
    if math.isfinite(val) and val > 0.0:
        return val
    # RealSense stereo depth can have single-pixel holes; fall back to median of valid 3x3 neighbors.
    patch = arr[max(0, v - 1) : min(height, v + 2), max(0, u - 1) : min(width, u + 2)]
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    if valid.size == 0:
        raise RobotError("backend_error", f"no valid depth reading at pixel [{u}, {v}]")
    return float(np.median(valid))


def ground_unproject(args: argparse.Namespace) -> int:
    if args.depth is not None and args.plane_z is not None:
        raise UsageError("give at most one of --depth M or --plane-z M")
    with _robot(args) as client:
        obs = client.observe([args.camera])
        rgb = _rgb_image(obs, args.camera)
        depth_m = args.depth
        depth_source = None
        if depth_m is None and args.plane_z is None:
            depth_img = next((img for img in obs.images if img.sensor == args.camera and img.kind == "depth"), None)
            if depth_img is None:
                raise UsageError("give exactly one of --depth M or --plane-z M (camera returned no depth image)")
            depth_m = _sample_depth_m(client.image(depth_img.handle), args.pixel)
            depth_source = "sensor_depth"
    point_m = unproject(
        args.pixel,
        rgb,
        depth_m=depth_m,
        plane_z=args.plane_z,
        transforms=obs.transforms,
        out_frame=args.in_frame,
    )
    out_frame = args.in_frame or rgb.camera_pose.frame_id  # type: ignore[union-attr]
    document: dict[str, Any] = {
        "camera": args.camera,
        "calibration": rgb.calibration,
        "frame_id": out_frame,
        "position_m": point_m,
    }
    rows = [("position_m", _flat(point_m))]
    if depth_source is not None and depth_m is not None:
        document["depth_m"] = depth_m
        document["depth_source"] = depth_source
        rows.insert(0, ("depth_m", f"{depth_m:.4f} m (sensor)"))
    text = (
        f"unprojected [{args.pixel[0]:g}, {args.pixel[1]:g}] px from {args.camera} "
        f"({rgb.calibration}) into {out_frame}:\n" + _columns(rows)
    )
    _emit(args, document, text)
    return OK


def ground_clearance(args: argparse.Namespace) -> int:
    import numpy as np

    from .clearance import compute_clearance

    if args.width <= 0.0:
        raise UsageError("--width must be greater than 0")
    if args.obstacle_height <= 0.0:
        raise UsageError("--obstacle-height must be greater than 0")
    with _robot(args) as client:
        obs = client.observe([args.camera])
        rgb = _rgb_image(obs, args.camera)
        depth_img = next((img for img in obs.images if img.sensor == args.camera and img.kind == "depth"), None)
        if depth_img is None:
            raise RobotError("unsupported_sensor", f"camera {args.camera!r} returned no depth image for clearance")
        depth_arr = np.load(io.BytesIO(client.image(depth_img.handle)), allow_pickle=False)
    report = compute_clearance(
        depth_arr,
        rgb,
        camera=args.camera,
        transforms=obs.transforms,
        frame_id=args.in_frame,
        corridor_width_m=args.width,
        obstacle_height_m=args.obstacle_height,
    )
    rows = [
        ("free_ahead_m", f"{report.free_ahead_m:.3f} m (recommended step {report.recommended_step_m:.3f} m)"),
        ("blind_zone_m", f"0 to {report.blind_zone_m:.3f} m (visible floor up to {report.visible_floor_max_m:.3f} m)"),
        ("floor_z_m", f"{report.floor_z_m:+.3f} m in {report.frame_id}"),
        (
            "sides",
            f"left {f'{report.nearest_left_m:.3f} m' if report.nearest_left_m is not None else 'clear'}, "
            f"right {f'{report.nearest_right_m:.3f} m' if report.nearest_right_m is not None else 'clear'}",
        ),
        ("points", f"{report.valid_points} valid, {report.obstacle_points} corridor obstacles"),
    ]
    text = (
        f"clearance from {args.camera} ({report.calibration}, width {report.corridor_width_m:g} m):\n"
        + _columns(rows)
    )
    _emit(args, report, text)
    return OK


@dataclasses.dataclass(frozen=True)
class _DoctorCheck:
    name: str
    status: Literal["OK", "WARN", "FAIL"]
    detail: str
    fix: str | None = None


def doctor_cmd(args: argparse.Namespace) -> int:
    checks: list[_DoctorCheck] = []
    which_path = shutil.which("homunculus") or sys.argv[0]
    checks.append(_DoctorCheck("cli", "OK", f"v{__version__} ({which_path})"))

    store = TargetStore()
    try:
        target = store.get(args.target)
    except ClientError as error:
        checks.append(_DoctorCheck("target", "FAIL", error.message, error.hint))
        return _emit_doctor(args, checks)
    checks.append(_DoctorCheck("target", "OK", f"{target.name} -> {target.url} (robot {target.robot_id})"))

    try:
        resp = httpx.get(
            f"{target.url}/v1",
            headers={"Authorization": f"Bearer {target.token}"},
            timeout=5.0,
            trust_env=False,
        )
        if not resp.is_success:
            checks.append(
                _DoctorCheck(
                    "service",
                    "FAIL",
                    f"HTTP {resp.status_code} from {target.url}/v1",
                    "re-connect with a valid token: `homunculus connect URL --token TOKEN`",
                )
            )
            return _emit_doctor(args, checks)
        info = ServiceInfo.model_validate(resp.json())
    except (httpx.HTTPError, ValueError) as error:
        checks.append(
            _DoctorCheck(
                "service",
                "FAIL",
                f"unreachable at {target.url}: {error}",
                "verify the service or SSH tunnel is running on that port",
            )
        )
        return _emit_doctor(args, checks)

    if info.version != __version__:
        checks.append(
            _DoctorCheck(
                "service",
                "WARN",
                f"service v{info.version} != CLI v{__version__} (boot {info.boot_id})",
                "upgrade CLI or restart service so versions match",
            )
        )
    else:
        checks.append(_DoctorCheck("service", "OK", f"v{info.version}, protocol {info.protocol} (boot {info.boot_id})"))

    with RobotClient(target, on_change=store.save) as client:
        try:
            desc = client.describe()
        except (ClientError, RobotError) as error:
            checks.append(_DoctorCheck("robot", "FAIL", str(error), getattr(error, "hint", None)))
            return _emit_doctor(args, checks)

        sess = (
            f"held by {desc.session.principal} ({desc.session.expires_in_s:.0f} s left)"
            if desc.session.held
            else "free"
        )
        checks.append(
            _DoctorCheck(
                "robot",
                "OK",
                f"{desc.robot_id} ({desc.backend.kind}, {desc.backend.physics}), session {sess}, "
                f"{desc.control_loop.ticks} ticks",
            )
        )

        try:
            obs = client.observe()
        except (ClientError, RobotError) as error:
            checks.append(_DoctorCheck("measurements", "FAIL", str(error), getattr(error, "hint", None)))
        else:
            invalid = [rid for rid, s in obs.samples.items() if not s.valid]
            if invalid:
                checks.append(
                    _DoctorCheck(
                        "measurements",
                        "FAIL",
                        f"invalid samples: {', '.join(invalid)}",
                        "check robot power, DDS/serial link, and sensor feed",
                    )
                )
            else:
                parts = []
                fix = None
                status: Literal["OK", "WARN", "FAIL"] = "OK"
                for rid, sample in obs.samples.items():
                    bits = [rid]
                    if "fsm_id" in sample.values and sample.values["fsm_id"] is not None:
                        bits.append(f"fsm={sample.values['fsm_id']}")
                    if sample.values.get("mode_ready") is False:
                        status = "WARN"
                        fix = str(sample.values.get("ready_hint") or "robot controller is not in a motion-ready mode")
                    if "settled" in sample.values:
                        bits.append("settled" if sample.values["settled"] else "moving")
                    if "age_s" in sample.values and isinstance(sample.values["age_s"], (int, float)):
                        bits.append(f"age={sample.values['age_s'] * 1000:.0f}ms")
                    parts.append(" ".join(bits))
                checks.append(_DoctorCheck("measurements", status, "; ".join(parts) or "valid", fix))

        cams = [s.id for s in desc.sensors if s.kind == "camera"]
        if cams:
            checks.append(_DoctorCheck("cameras", "OK", ", ".join(cams)))
        else:
            checks.append(_DoctorCheck("cameras", "WARN", "no robot cameras advertised", "verify camera driver/USB"))

    return _emit_doctor(args, checks)


def _emit_doctor(args: argparse.Namespace, checks: list[_DoctorCheck]) -> int:
    passed = all(c.status != "FAIL" for c in checks)
    document = {
        "passed": passed,
        "checks": [dataclasses.asdict(c) for c in checks],
    }
    rows = [(c.status, c.name, c.detail + (f"  [fix: {c.fix}]" if c.fix else "")) for c in checks]
    _emit(args, document, _columns(rows))
    return OK if passed else FAILED


def check_cmd(args: argparse.Namespace) -> int:
    out_dir = _abs_path(args.out) if args.out else None
    with _robot(args) as client:
        report = check_robot(client, out_dir=out_dir, hold_s=args.hold, move_s=args.move)
    text = (
        f"{report.robot_id} ({report.physics}): "
        + ("PASSED" if report.passed else "FAILED")
        + "\n"
        + _columns([("ok" if s.passed else "FAILED", s.name, s.detail) for s in report.steps])
        + (f"\ntrace: {report.trace_dir}" if report.trace_dir else "")
    )
    _emit(args, report, text)
    return OK if report.passed else FAILED


def goal_base(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        binding = _binding(client, "base.planar_velocity/1", args.on, "goal")
        action = BaseVelocityGoal(
            profile="base.planar_velocity/1",
            target=binding.target,
            forward_m_s=args.forward or 0.0,
            left_m_s=args.left or 0.0,
            yaw_rate_rad_s=args.yaw or 0.0,
            duration_s=args.duration,
        )
        return _submit(args, client, action)


def goal_move(args: argparse.Namespace) -> int:
    has_rel = args.forward is not None or args.left is not None
    if sum(bool(x) for x in (has_rel, args.to is not None, args.to_pixel is not None)) > 1:
        raise UsageError("give at most one of --forward/--left, --to X Y, or --to-pixel U V")
    if not has_rel and args.to is None and args.to_pixel is None and args.turn is None:
        raise UsageError("give a move target: --forward/--left/--turn, --to X Y, or --to-pixel U V")
    if args.stop_short is not None and args.stop_short < 0.0:
        raise UsageError("--stop-short must be >= 0")
    if args.depth is not None and args.plane_z is not None:
        raise UsageError("give at most one of --depth M or --plane-z M")
    if (args.depth is not None or args.plane_z is not None) and args.to_pixel is None:
        raise UsageError("--depth and --plane-z only apply with --to-pixel")

    with _robot(args) as client:
        description = client.describe()
        binding = _binding(client, "base.planar_move/1", args.on, "goal", description=description)
        turn_rad = math.radians(args.turn) if args.turn is not None else 0.0
        if args.to_pixel is not None:
            requested_cams = [c for c in args.camera if c != "all"]
            if len(requested_cams) == 1:
                cam_name = requested_cams[0]
            elif len(requested_cams) > 1:
                raise UsageError("--to-pixel takes one --camera NAME")
            else:
                robot_cams = [s.id for s in description.sensors if s.kind == "camera"]
                if len(robot_cams) != 1:
                    raise UsageError(
                        f"--to-pixel needs --camera NAME (robot cameras: {', '.join(robot_cams) or 'none'})"
                    )
                cam_name = robot_cams[0]
            # If the user passed --camera solely to pick the --to-pixel camera (not trace recording), clear it.
            if args.frames is None and args.save is None and not args.contact_sheet:
                args.camera = []
            obs = client.observe([cam_name])
            rgb = _rgb_image(obs, cam_name)
            depth_m = args.depth
            if depth_m is None and args.plane_z is None:
                depth_img = next((img for img in obs.images if img.sensor == cam_name and img.kind == "depth"), None)
                if depth_img is None:
                    raise UsageError(
                        "give --depth M or --plane-z M (camera returned no depth image for --to-pixel)"
                    )
                depth_m = _sample_depth_m(client.image(depth_img.handle), args.to_pixel)
            point_m = unproject(
                args.to_pixel,
                rgb,
                depth_m=depth_m,
                plane_z=args.plane_z,
                transforms=obs.transforms,
                out_frame="base_heading",
            )
            forward_m, left_m = float(point_m[0]), float(point_m[1])
        elif args.to is not None:
            x, y = float(args.to[0]), float(args.to[1])
            if args.frame == "base_heading":
                forward_m, left_m = x, y
            else:
                obs = client.observe()
                if obs.transforms:
                    tf, _ = resolve_transform(obs.transforms, args.frame, "base_heading")
                    pos, _ = compose_tf(tf.position_m, tf.orientation_xyzw, [x, y, 0.0], [0.0, 0.0, 0.0, 1.0])
                    forward_m, left_m = float(pos[0]), float(pos[1])
                elif args.frame == "world":
                    sample = obs.samples.get(binding.resources[0])
                    if sample is None or not sample.valid or "positions" not in sample.values:
                        raise RobotError("start_condition_failed", f"no valid base pose on {binding.resources[0]!r}")
                    pose = sample.values["positions"]
                    dx, dy = x - float(pose["x_m"]), y - float(pose["y_m"])
                    yaw = float(pose["yaw_rad"])
                    c, s = math.cos(yaw), math.sin(yaw)
                    forward_m, left_m = dx * c + dy * s, -dx * s + dy * c
                else:
                    raise RobotError(
                        "unsupported_parameter",
                        f"cannot resolve frame {args.frame!r} into 'base_heading': robot published no transforms",
                    )
        else:
            forward_m = args.forward or 0.0
            left_m = args.left or 0.0

        if args.stop_short:
            dist = math.hypot(forward_m, left_m)
            scale = max(0.0, dist - args.stop_short) / dist if dist > 0.0 else 0.0
            forward_m *= scale
            left_m *= scale

        action = BaseMoveGoal(
            profile="base.planar_move/1",
            target=binding.target,
            frame_id="base_heading",
            forward_m=forward_m,
            left_m=left_m,
            turn_rad=turn_rad,
            speed_m_s=args.speed,
            yaw_rate_rad_s=args.yaw_rate,
            position_tolerance_m=args.position_tolerance,
            yaw_tolerance_rad=math.radians(args.yaw_tolerance) if args.yaw_tolerance is not None else None,
        )
        return _submit(args, client, action)


def goal_inspect(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        goal = client.goal(args.goal_id)
        if args.wait:
            with _waiting(f"goal {goal.goal_id}", GOAL_GOES_ON):
                goal = client.wait_goal(goal.goal_id, args.timeout)
    _emit(args, goal, _goal_text(goal))
    return _goal_exit_code(goal)


def goal_cancel(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        goal = client.cancel_goal(args.goal_id)
        if goal.state == "stopping" and not args.no_wait:
            with _waiting(f"goal {goal.goal_id}", "the goal is being stopped; see it with `homunculus goal inspect`"):
                goal = client.wait_goal(goal.goal_id, args.timeout)
    _emit(args, goal, _goal_text(goal))
    return FAILED if goal.result and goal.result.stop_confirmed is False else OK


def _only_file(args: argparse.Namespace, *flags: str) -> None:
    """A file states the whole request. A flag given beside it would be ignored, so it is refused instead."""
    given = [flag for flag in flags if getattr(args, flag.lstrip("-")) is not None]
    if given:
        raise UsageError(f"--file holds the whole request; give it without {', '.join(given)}")


def _velocity(args: argparse.Namespace) -> BaseVelocityTarget:
    return BaseVelocityTarget(
        forward_m_s=args.forward or 0.0, left_m_s=args.left or 0.0, yaw_rate_rad_s=args.yaw or 0.0
    )


def stream_open(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        # What the request names beside the stream itself: its ID, session, context, and basis observation.
        named: dict[str, Any] = {"basis_observation_id": args.basis}
        if args.file:
            _only_file(args, "--forward", "--left", "--yaw", "--validity", "--on", "--basis")
            request = _request_file(args.file, StreamOpen)
            named = {name: request.pop(name) for name in list(request) if name not in StreamSpec.model_fields}
            spec = _parse(StreamSpec, request, _source(args.file))
        else:
            binding = _binding(client, "base.planar_velocity/1", args.on, "stream")
            spec = StreamSpec(
                profile=binding.profile,
                target=binding.target,
                update_validity_wall_s=1.0 if args.validity is None else args.validity,
                initial_target=_velocity(args),
            )
        if args.dry_run:
            validation = client.validate(stream=spec)
            _emit(args, validation, f"valid: a {spec.profile} stream on {spec.target!r}; nothing was opened")
            return OK
        stream = client.open_stream(
            spec.profile, spec.target, spec.initial_target, spec.update_validity_wall_s, **named
        )
    hint = f"\n  send the next target within {stream.expires_in_s:.2f} s: homunculus stream update --forward ..."
    _emit(args, stream, _stream_text(stream) + hint)
    return OK


def stream_update(args: argparse.Namespace) -> int:
    # What the update names beside its target: the session, context, sequence, and basis observation.
    named: dict[str, Any] = {"basis_observation_id": args.basis}
    setpoint = _velocity(args)
    if args.file:
        _only_file(args, "--forward", "--left", "--yaw", "--basis")
        named = _request_file(args.file, StreamUpdate, "target")  # or a bare target
        setpoint = _parse(BaseVelocityTarget, named.pop("target"), f"{_source(args.file)}: target")
    with _robot(args) as client:
        result = client.update_stream(setpoint, stream_id=args.stream_id, **named)
    note = "duplicate of an earlier update; expiry unchanged" if result.duplicate else "accepted"
    _emit(args, result, f"sequence {result.ack.sequence} {note}\n" + _stream_text(result.stream))
    return OK


def stream_inspect(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        stream = client.stream(args.stream_id)
    _emit(args, stream, _stream_text(stream))
    return OK


def stream_close(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        stream = client.close_stream(args.stream_id)
        with _waiting(f"stream {stream.stream_id}", "its stop goes on; see it with `homunculus stream inspect`"):
            deadline = time.monotonic() + args.timeout
            while stream.state == "stopping" and time.monotonic() < deadline:
                time.sleep(0.05)
                stream = client.stream(stream.stream_id)
    _emit(args, stream, _stream_text(stream))
    # A stream that had ended by itself is closed, as asked. What fails is a stop that was not confirmed.
    return OK if stream.state == "closed" and stream.closure != "failed" else FAILED


def _finish_operation(args: argparse.Namespace, client: RobotClient, operation: Operation) -> int:
    if not args.no_wait:
        advice = "the operation goes on; see it with `homunculus operation inspect`"
        with _waiting(f"operation {operation.operation_id}", advice):
            operation = client.wait_operation(operation.operation_id, args.timeout)
    _emit(args, operation, _operation_text(operation))
    return FAILED if operation.state == "failed" else OK


def stop(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        return _finish_operation(args, client, client.stop(as_operator=args.operator))


def manage(args: argparse.Namespace) -> int:
    parameters = _read_json(args.file) if args.file else {}
    if not isinstance(parameters, dict):
        raise UsageError(f"{_source(args.file)} must hold a JSON object of parameters")
    for assignment in args.param:
        key, separator, value = assignment.partition("=")
        if not separator:
            raise UsageError(f"expected KEY=VALUE, got {assignment!r}")
        try:
            parameters[key] = json.loads(value)
        except json.JSONDecodeError:
            parameters[key] = value
    with _robot(args) as client:
        return _finish_operation(args, client, client.manage(args.operation, parameters, args.request_id))


def operation_inspect(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        operation = client.operation(args.operation_id)
    _emit(args, operation, _operation_text(operation))
    return FAILED if operation.state == "failed" else OK


def events(args: argparse.Namespace) -> int:
    with _robot(args) as client:
        for event in client.events(args.after, args.follow):
            if args.json:
                print(event.model_dump_json(), flush=True)  # one JSON document per line
            else:
                print(
                    f"{event.sequence:>5}  {int(event.time_ns) / 1e9:12.3f}  {event.type:<22} {_flat(event.data)}",
                    flush=True,
                )
    return OK


# --------------------------------------------------------------------------
# Targets and local services
# --------------------------------------------------------------------------


def connect(args: argparse.Namespace) -> int:
    store = TargetStore()
    if args.home and (args.url or args.token or args.operator_token):
        raise UsageError(
            "--home reads the URL and the tokens from that directory; give it alone, or a URL with --token"
        )
    if args.home:
        added = store.connect_home(Path(args.home).expanduser().resolve())
    elif args.url and args.token:
        added = store.connect(args.url.rstrip("/"), args.token, args.operator_token)
    else:
        raise UsageError("give a service URL with --token, or --home DIR for a service on this machine")
    store.save()
    text = "\n".join(f"added target {t.name} ({t.robot_id} at {t.url})" for t in added)
    _emit(args, [t.name for t in added], text + f"\ndefault target: {store.default}")
    return OK


def list_rigs(args: argparse.Namespace) -> int:
    found = rigs.catalog()
    loaded = {name: (rigs.load(folder), source) for name, (folder, source) in sorted(found.items())}
    rows = [
        (name, source, rig.menagerie or "in the rig's folder", rig.description)
        for name, (rig, source) in loaded.items()
    ]
    text = (
        _columns([("RIG", "SOURCE", "ROBOT", ""), *rows], indent=0)
        + "\n\nA robot named in the ROBOT column is downloaded from MuJoCo Menagerie on first use.\n"
        "absorb an embodiment plugin:       homunculus absorb BODY\n"
        "check one and download its robot:  homunculus install RIG\n"
        "start one:                         homunculus demo start RIG\n"
        "a rig folder of your own is named by its path, such as ./my-arm"
    )
    _emit(
        args,
        {"rigs": [{**rig.model_dump(), "name": name, "source": source} for name, (rig, source) in loaded.items()]},
        text,
    )
    return OK


def absorb_cmd(args: argparse.Namespace) -> int:
    if not args.body:
        statuses = absorb_mod.list_bodies()
        rows = [
            (
                s.name,
                "absorbed" if s.absorbed else "available",
                ", ".join(s.backends) or "-",
                ", ".join(s.rigs) or "-",
                s.description,
            )
            for s in statuses
        ]
        text = (
            _columns([("BODY", "STATUS", "BACKENDS", "RIGS", ""), *rows], indent=0)
            + "\n\nabsorb a body:       homunculus absorb BODY [--sim]\n"
            "absorb local/git:    homunculus absorb ./my-arm\n"
            "remove a body:       homunculus shed BODY"
        )
        _emit(args, {"bodies": [dataclasses.asdict(s) for s in statuses]}, text)
        return OK
    result = absorb_mod.absorb(args.body, sim=args.sim, source=args.source)
    lines = [
        f"absorbed {result.name} ({result.package})",
        f"  source:   {result.source}" + (" (editable)" if result.editable else ""),
        f"  overlay:  {result.overlay}",
        f"  backends: {', '.join(result.backends) or 'none'}",
        f"  rigs:     {', '.join(result.rigs) or 'none'}",
    ]
    if result.commands:
        lines.append(f"  commands: {', '.join(result.commands)}")
    for rig_name, steps in result.sim_checks.items():
        lines.append(f"  sim check ({rig_name}):")
        lines.extend(
            f"    {'ok' if step['passed'] else 'FAILED'}  {step['name']}  {step['detail']}" for step in steps
        )
    if result.backends:
        lines.append(f"ready: homunculus service start --backend {result.backends[0]}")
    if result.rigs:
        lines.append(f"sim:   homunculus demo start {result.rigs[0]}")
    if result.commands:
        lines.append(f"ready: homunculus {result.commands[0]}")
    _emit(args, dataclasses.asdict(result), "\n".join(lines))
    all_passed = all(step["passed"] for steps in result.sim_checks.values() for step in steps)
    return OK if all_passed else FAILED


def shed_cmd(args: argparse.Namespace) -> int:
    result = absorb_mod.shed(args.body)
    text = f"shed {result.name} ({result.package}) from {result.overlay}"
    _emit(args, dataclasses.asdict(result), text)
    return OK


def studio_cmd(args: argparse.Namespace) -> int:
    runner = absorb_mod.load_command("studio")
    return runner(args.studio_args)


def install(args: argparse.Namespace) -> int:
    folder = rigs.find(args.rig)
    rig = rigs.load(folder)
    try:
        from .backends.mujoco import check  # MuJoCo loads only for the commands that need it
    except ImportError as error:
        raise StartupError(f"cannot check a rig: {error}\n{rigs.NEEDS_MUJOCO}") from None
    images = Path(os.path.abspath(Path(args.save).expanduser())) if args.save else TargetStore().home / "images"
    steps = check(folder, images)
    passed = all(step.passed for step in steps)
    text = (
        f"{folder.name}: {rig.description}\n"
        + _columns([("ok" if step.passed else "FAILED", step.name, step.detail) for step in steps])
        + (
            f"\nready: start it with `homunculus demo start {args.rig}`"
            if passed
            else "\nnot ready: a service that serves this rig has the fault that the failed step shows"
        )
    )
    document = {
        "rig": folder.name,
        "folder": str(folder),
        "passed": passed,
        "steps": [dataclasses.asdict(step) for step in steps],
    }
    _emit(args, document, text)
    return OK if passed else FAILED


def cameras_presets(args: argparse.Namespace) -> int:
    from .cameras import LENS_PRESETS

    rows = [
        (
            p.name,
            f"{p.native_width}x{p.native_height}",
            f"{p.native_fovx_deg:.1f} x {p.native_fovy_deg:.1f} deg",
            "rgb+depth" if p.default_depth else "rgb",
            p.description,
        )
        for p in LENS_PRESETS.values()
    ]
    doc = [
        {
            "name": p.name,
            "native_resolution": [p.native_width, p.native_height],
            "native_fovx_deg": p.native_fovx_deg,
            "native_fovy_deg": p.native_fovy_deg,
            "default_depth": p.default_depth,
            "depth_range_m": list(p.depth_range_m),
            "description": p.description,
        }
        for p in LENS_PRESETS.values()
    ]
    header = [("PRESET", "NATIVE", "FOV (H x V)", "MODALITY", "DESCRIPTION")]
    _emit(args, doc, _columns(header + rows, indent=0))
    return OK


def cameras_init(args: argparse.Namespace) -> int:
    from .cameras import CameraRig, CameraSpec, dumps_camera_rig_toml, save_camera_rig

    if args.rig is None:
        rig_doc = CameraRig(
            version=1,
            replace=bool(args.replace),
            cameras={
                "overhead": CameraSpec(
                    role="robot",
                    parent_frame="world",
                    pos_m=[0.65, -0.35, 0.58],
                    look_at_m=[0.28, 0.0, 0.05],
                    resolution=[640, 480],
                    preset="realsense_d435i_color",
                    depth=True,
                ),
            },
        )
        header = "Starter portable homunculus cameras.toml — edit poses/presets or tune live in `homunculus studio`"
    else:
        folder = rigs.find(args.rig)
        try:
            from .backends.mujoco import MujocoBackend
            from .studio_host import ManualClock
        except ImportError as error:
            raise StartupError(f"cannot inspect rig cameras: {error}\n{rigs.NEEDS_MUJOCO}") from None
        scene_path = Path(args.scene).expanduser().resolve() if args.scene else None
        with MujocoBackend(ManualClock(), folder, scene=scene_path, clock_mode="stepped") as backend:
            rig_doc = backend.studio_camera_rig(replace=bool(args.replace))
        header = (
            f"Portable camera config extracted from rig {folder.name!r} — "
            "pass with `--cameras` to MuJoCo, Studio, custom forks, or real backends"
        )

    if args.out is not None:
        saved = save_camera_rig(rig_doc, Path(args.out), header_comment=header)
        _emit(
            args,
            {"path": str(saved), "cameras": sorted(rig_doc.cameras), "replace": rig_doc.replace},
            f"wrote {len(rig_doc.cameras)} camera(s) to {saved}",
        )
    else:
        text = dumps_camera_rig_toml(rig_doc, header_comment=header)
        _emit(args, rig_doc.model_dump(exclude_none=True), text.rstrip("\n"))
    return OK


def cameras_inspect(args: argparse.Namespace) -> int:
    from .cameras import load_camera_rig, resolve_camera

    rig_doc, sha = load_camera_rig(Path(args.path))
    rows: list[tuple[str, ...]] = []
    entries: list[dict[str, Any]] = []
    for name, spec in rig_doc.cameras.items():
        if not spec.enabled:
            rows.append((name, "disabled", "-", "-", "-", "-", "-"))
            entries.append({"name": name, "enabled": False})
            continue
        if spec.pos_m is None:
            rows.append((name, spec.role, spec.parent_frame, "(partial override)", "-", "-", "-"))
            entries.append({"name": name, "enabled": True, "partial_override": True})
            continue
        res = resolve_camera(name, spec)
        intr = res.intrinsics
        modality = f"rgb+depth ({res.depth_range_m[0]:.2f}..{res.depth_range_m[1]:.1f}m)" if res.depth else "rgb"
        rows.append(
            (
                name,
                res.role,
                res.parent_frame,
                f"{intr.width}x{intr.height}",
                f"{intr.fovx_deg:.1f}x{intr.fovy_deg:.1f} (D {intr.fovd_deg:.1f})",
                f"f=({intr.fx:.1f},{intr.fy:.1f}) c=({intr.cx:.1f},{intr.cy:.1f})",
                modality,
            )
        )
        entries.append(
            {
                "name": name,
                "enabled": True,
                "role": res.role,
                "parent_frame": res.parent_frame,
                "position_m": res.position_m,
                "orientation_xyzw": res.orientation_xyzw,
                "resolution": [intr.width, intr.height],
                "focal_px": intr.focal_px,
                "principal_px": intr.principal_px,
                "fovx_deg": round(intr.fovx_deg, 2),
                "fovy_deg": round(intr.fovy_deg, 2),
                "fovd_deg": round(intr.fovd_deg, 2),
                "depth": res.depth,
                "depth_range_m": list(res.depth_range_m),
                "calibration": res.calibration,
            }
        )
    mode = "replace" if rig_doc.replace else "merge/override"
    header = [("CAMERA", "ROLE", "PARENT", "RES", "FOV DEG (HxV)", "INTRINSICS PX", "MODALITY")]
    text = f"mode: {mode}   sha256: {sha}\n" + (_columns(header + rows, indent=0) if rows else "(no cameras defined)")
    payload = {
        "path": str(Path(args.path).resolve()),
        "sha256": sha,
        "replace": rig_doc.replace,
        "cameras": entries,
    }
    _emit(args, payload, text)
    return OK


def cameras_overlay(args: argparse.Namespace) -> int:
    from .cameras import render_sim_over_real_overlay

    folder = rigs.find(args.rig)
    cameras_path = Path(args.cameras).expanduser().resolve() if args.cameras else None
    scene_path = Path(args.scene).expanduser().resolve() if args.scene else None

    if args.image is not None:
        img_path = Path(args.image).expanduser().resolve()
        if not img_path.is_file():
            raise StartupError(f"real image file not found: {img_path}")
        real_bytes = img_path.read_bytes()
        joints: dict[str, float] = {}
        if args.joints:
            raw_j = Path(args.joints).read_text(encoding="utf-8") if Path(args.joints).is_file() else args.joints
            try:
                parsed = json.loads(raw_j)
                if not isinstance(parsed, dict):
                    raise ValueError("expected JSON object of {joint_name: value}")
                joints = {str(k): float(v) for k, v in parsed.items()}
            except (json.JSONDecodeError, TypeError, ValueError) as error:
                raise UsageError(f"invalid --joints: {error}") from None
    else:
        store = TargetStore()
        with RobotClient(store.get(args.target), on_change=store.save) as client:
            obs = client.observe([args.camera])
            rgb = next((img for img in obs.images if img.sensor == args.camera and img.kind == "rgb"), None)
            if rgb is None:
                raise ClientError(f"target camera {args.camera!r} returned no RGB frame")
            _, real_bytes = client.image(rgb.handle)
            joints = {}
            for sample in obs.samples.values():
                pos_map = sample.values.get("positions")
                if isinstance(pos_map, dict):
                    for k, v in pos_map.items():
                        joints[str(k)] = float(v)

    overlay_bytes, meta = render_sim_over_real_overlay(
        real_bytes,
        folder,
        args.camera,
        joints,
        cameras_path=cameras_path,
        scene=scene_path,
        alpha=args.alpha,
    )
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(overlay_bytes)
    payload = {**meta, "out": str(out_path), "joint_count": len(joints)}
    _emit(
        args,
        payload,
        f"wrote sim-over-real overlay ({meta['width']}x{meta['height']}, {len(joints)} joints) to {out_path}",
    )
    return OK


def targets(args: argparse.Namespace) -> int:
    store = TargetStore()
    document = {
        "default": store.default,
        "targets": [
            {"name": t.name, "robot_id": t.robot_id, "url": t.url, "session_id": t.session_id}
            for t in store.targets.values()
        ],
    }
    rows = [
        ("*" if t.name == store.default else "", t.name, t.robot_id, t.url, "session open" if t.session_id else "")
        for t in store.targets.values()
    ]
    header = [("", "TARGET", "ROBOT", "SERVICE", "")]
    empty = "no targets; start the local demo with `homunculus demo start`"
    text = _columns(header + rows, indent=0) if rows else empty
    _emit(args, document, text)
    return OK


def use(args: argparse.Namespace) -> int:
    store = TargetStore()
    store.default = store.get(args.name).name
    store.save()
    _emit(args, {"default": store.default}, f"default target: {store.default}")
    return OK


def forget(args: argparse.Namespace) -> int:
    store = TargetStore()
    removed = store.forget([store.get(args.name).name])
    store.save()
    text = f"forgot target {removed[0]}; nothing was sent to its service"
    _emit(args, {"removed": removed, "default": store.default}, text + _no_default(store))
    return OK


def _no_default(store: TargetStore) -> str:
    """What a command adds when it removed the default target and others remain: none is chosen for the user."""
    if store.default is None and store.targets:
        return "\nno default target is selected now; choose one with `homunculus use NAME`"
    return ""


def _backend(args: argparse.Namespace) -> tuple[str, dict[str, str]]:
    """The backend that a `serve` or `demo start` command line names, and its options.

    RIG is short for the mujoco backend serving that rig. Without RIG or --backend, the backend is fake.
    """
    options = dict(args.backend_arg)
    if len(options) < len(args.backend_arg):
        raise UsageError("give each --backend-arg KEY once")
    if args.rig is None:
        return args.backend or "fake", options
    if args.backend not in (None, "mujoco") or "rig" in options:
        raise UsageError(
            f"{args.rig!r} names the rig for the mujoco backend to serve; "
            "give it without another --backend and without --backend-arg rig="
        )
    return "mujoco", {**options, "rig": args.rig}


def _serve_options(args: argparse.Namespace) -> list[str]:
    """The options `homunculus demo start` gives the `homunculus serve` it starts.

    That service runs in this directory, so the path of a rig folder means the same to it.
    """
    backend, backend_options = _backend(args)
    options = ["--backend", backend, "--port", str(args.port)]
    cameras_arg = getattr(args, "cameras", None)
    if cameras_arg is not None:
        options += ["--cameras", str(Path(os.path.abspath(Path(cameras_arg).expanduser())))]
    for key, value in backend_options.items():
        options += ["--backend-arg", f"{key}={value}"]
    return options


def serve(args: argparse.Namespace) -> int:
    from .server import HomeInUse  # the service stack loads only for this command
    from .server import serve as run_service

    backend, options = _backend(args)
    cameras_path = Path(os.path.abspath(Path(args.cameras).expanduser())) if getattr(args, "cameras", None) else None
    try:
        run_service(
            backend,
            options,
            Path(os.path.abspath(Path(args.home).expanduser())) if args.home else TargetStore().home / "service",
            cameras=cameras_path,
            host=args.host,
            port=args.port,
            log_level=args.log_level,
            demo_attempt=args.demo_attempt,
        )
    except HomeInUse as error:  # exit status NO_SERVICE, which `homunculus demo start` relies on
        raise ClientError(str(error), hint="stop it first, or give this service its own --home") from None
    except OSError as error:
        # Status 1, like any other failure to start. NO_SERVICE stays reserved for a home that is in use:
        # `homunculus demo start` reads that status as "these files belong to another service".
        raise StartupError(_file_problem(error)) from None
    return OK


def _file_problem(error: OSError) -> str:
    return f"cannot use {error.filename}: {error.strerror}" if error.filename else str(error)


def _service_record(home: Path) -> dict[str, Any]:
    """What the service running in `home` wrote about itself; empty when there is none."""
    try:
        return json.loads((home / "service.json").read_text())
    except OSError, ValueError:  # absent, or read while it is being written
        return {}


def _demo_service(home: Path) -> dict[str, Any] | None:
    """The demo's service record, only if that same service still answers."""
    record = _service_record(home)
    try:
        health = httpx.get(f"{record['url']}/healthz", timeout=2.0, trust_env=False).json()  # no proxy
    except KeyError, ValueError, httpx.TransportError:
        return None
    return record if health.get("boot_id") == record.get("boot_id") else None


def _demo(home: Path, label: str = "demo") -> tuple[dict[str, Any] | None, str | None]:
    """The service record if it answers; otherwise advice if a live process still holds its files.

    Only the journal's lock can tell that such a process exists. Which process it is cannot be proven from
    here, so the daemon commands neither signal it nor remove files from under it.
    """
    record = _demo_service(home)
    if record or not journal.held(home / "journal.sqlite"):
        return record, None
    pid = _service_record(home).get("pid")
    if pid is None:
        return None, "it has no service record, so it is probably starting or stopping: try again in a moment"
    advice = (
        f"its record names process {pid}: if that is the stuck service (`ps -p {pid}`), end it; "
        f"`homunculus {label} stop` then removes its files"
    )
    return None, advice


def _end(process: subprocess.Popen[bytes]) -> None:
    """End the service this command started, which is its child: told to stop, it removes its own record."""
    process.terminate()
    try:
        process.wait(timeout=15.0)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _terminate(pid: int, database: Path, label: str = "demo", patience_s: float = 15.0) -> None:
    """Ask a service another command started to shut down, and wait until it is gone; kill it only if it stays."""
    deadline = time.monotonic() + patience_s
    with suppress(ProcessLookupError):  # raised by the first signal sent after the process is gone
        os.kill(pid, signal.SIGTERM)
        while time.monotonic() < deadline:
            if not journal.held(database):
                return
            time.sleep(0.05)
        if journal.held(database):
            os.kill(pid, signal.SIGKILL)
    deadline = time.monotonic() + 2.0
    while journal.held(database):
        if time.monotonic() >= deadline:
            raise ClientError(f"process {pid} still holds the {label}'s journal")
        time.sleep(0.05)


def _daemon_start(args: argparse.Namespace, home: Path, label: str) -> int:
    store_home = TargetStore().home
    boot_id = "boot-" + secrets.token_hex(8)
    claim_file = home / "start.json"
    log_path = home / "server.log"
    command = [
        sys.executable,
        "-m",
        "homunculus.cli",
        "serve",
        "--home",
        str(home),
        "--demo-attempt",
        boot_id,
        *_serve_options(args),
    ]
    stopped = ClientError(
        f"the {label} service was stopped while it was starting", hint=f"start it again with `homunculus {label} start`"
    )
    deadline = time.monotonic() + args.startup_timeout
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with journal.lock_directory(home.parent):
        record, advice = _demo(home, label)
        if record or advice:
            raise ClientError(f"the {label} service is already starting or running", hint=advice)
        starting = journal.DemoStart.read(home)
        if starting is not None:
            try:
                os.kill(starting.pid, 0)
            except ProcessLookupError:
                pass
            else:
                raise ClientError(f"the {label} service is already starting")
        home.mkdir(parents=True, exist_ok=True)
        with open(log_path, "ab") as log_file:
            logged = log_file.tell()
            process = subprocess.Popen(
                command, stdout=log_file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True
            )
        claim = journal.DemoStart(boot_id, process.pid)
        try:
            claim_file.write_text(json.dumps(dataclasses.asdict(claim)), encoding="utf-8")
        except BaseException:
            _end(process)
            raise

    try:
        while (record := _service_record(home)).get("boot_id") != boot_id:
            if journal.DemoStart.read(home) != claim:
                raise stopped
            if process.poll() is not None or time.monotonic() > deadline:
                problem = "exited during startup" if process.poll() is not None else "did not start in time"
                output = log_path.read_bytes()[logged:].decode(errors="replace")[-2000:].strip()
                hint = None if output else "allow more time with --startup-timeout"
                raise ClientError(f"the {label} service {problem}" + (f":\n{output}" if output else ""), hint=hint)
            time.sleep(0.05)
        with journal.lock_directory(home.parent):
            if journal.DemoStart.read(home) != claim or process.poll() is not None:
                raise stopped
            store = TargetStore(store_home)
            store.forget_home(home)
            added = store.connect_home(home)
            store.default = added[-1].name
            if store_home == home.parent:
                store._save_locked()
            else:
                store.save()
            claim_file.unlink()
    except BaseException:
        _end(process)
        with journal.lock_directory(home.parent):
            if journal.DemoStart.read(home) == claim:
                if journal.held(home / "journal.sqlite"):
                    claim_file.unlink()
                else:
                    shutil.rmtree(home)
                    store = TargetStore(store_home)
                    store.forget_home(home)
                    if store_home == home.parent:
                        store._save_locked()
                    else:
                        store.save()
        raise
    names = ", ".join(t.name for t in added)
    text = (
        f"{label} service started ({record['backend']} backend) at {record['url']}, pid {record['pid']}\n"
        f"targets: {names}   (default: {store.default}; choose another with --target or `homunculus use`)\n"
        f"files: {home}\n\n"
        "try:\n"
        "  homunculus describe\n"
        "  homunculus session open\n"
        "  homunculus observe\n"
        "stop it and remove its files with:\n"
        f"  homunculus {label} stop"
    )
    _emit(args, {**record, "home": str(home), "targets": [t.name for t in added], "default": store.default}, text)
    return OK


def _daemon_stop(args: argparse.Namespace, home: Path, label: str) -> int:
    store_home = TargetStore().home
    with journal.lock_directory(home.parent):
        record, advice = _demo(home, label)
        if record:
            _terminate(record["pid"], home / "journal.sqlite", label)
        elif advice:
            raise ClientError(
                f"a service holds the {label}'s files ({home}) but does not answer; nothing was stopped or removed",
                hint=advice,
            )
        try:
            shutil.rmtree(home)
            existed = True
        except FileNotFoundError:
            existed = False
        store = TargetStore(store_home)
        removed = store.forget_home(home)
        if store_home == home.parent:
            store._save_locked()
        else:
            store.save()
    stopped = f"stopped the {label} service (pid {record['pid']})" if record else f"no {label} service was running"
    cleaned = (
        f"removed {home} and targets {', '.join(removed) or 'none'}" if existed or removed else "nothing to remove"
    )
    result = {"stopped": bool(record), "removed_targets": removed, "removed_home": existed, "default": store.default}
    _emit(args, result, f"{stopped}\n{cleaned}" + _no_default(store))
    return OK


def _daemon_status(args: argparse.Namespace, home: Path, label: str) -> int:
    store = TargetStore()
    record, advice = _demo(home, label)
    if record is None:
        text = (
            f"a service holds the {label}'s files but does not answer\n  {advice}"
            if advice
            else f"the {label} service is not running; start it with `homunculus {label} start`"
        )
        _emit(args, {"running": False, "home_in_use": advice is not None}, text)
        return FAILED
    names = [t.name for t in store.targets.values() if t.home == str(home)]
    saved = ", ".join(names) or (
        f"none saved; add them with `homunculus connect --home {home}`, or `homunculus {label} stop`"
    )
    service_line = f"{label} service running ({record['backend']} backend) at {record['url']}, pid {record['pid']}"
    _emit(args, {"running": True, **record, "targets": names}, f"{service_line}\ntargets: {saved}")
    return OK


def _service_home(args: argparse.Namespace) -> Path:
    return _abs_path(args.home) if args.home else TargetStore().home / "service"


def demo_start(args: argparse.Namespace) -> int:
    return _daemon_start(args, TargetStore().home / "demo", "demo")


def demo_stop(args: argparse.Namespace) -> int:
    return _daemon_stop(args, TargetStore().home / "demo", "demo")


def demo_status(args: argparse.Namespace) -> int:
    return _daemon_status(args, TargetStore().home / "demo", "demo")


def service_start(args: argparse.Namespace) -> int:
    return _daemon_start(args, _service_home(args), "service")


def service_stop(args: argparse.Namespace) -> int:
    return _daemon_stop(args, _service_home(args), "service")


def service_status(args: argparse.Namespace) -> int:
    return _daemon_status(args, _service_home(args), "service")


def version(args: argparse.Namespace) -> int:
    _emit(args, {"version": __version__, "protocol": PROTOCOL}, f"homunculus {__version__} (protocol {PROTOCOL})")
    return OK


# --------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------


def _port(text: str) -> int:
    if not text.isdecimal() or int(text) > 65535:
        raise argparse.ArgumentTypeError(f"{text!r} is not a port (0 to 65535; 0 takes any free port)")
    return int(text)


def _host(text: str) -> str:
    """Where `homunculus serve` listens. An empty name would mean every interface, and the service has no IPv6."""
    if not text or text != text.strip() or ":" in text:
        raise argparse.ArgumentTypeError(f"{text!r} is not an IPv4 address or a host name")
    return text


def _identifier(text: str) -> str:
    """An ID or target name as typed. An empty one, as from a shell variable that is not set, names nothing: it is
    refused here, before anything is sent, instead of reaching the service or standing for the last one."""
    if not text.strip():
        raise argparse.ArgumentTypeError("it is empty; if a shell variable should hold it, that variable is not set")
    return text


def _backend_arg(text: str) -> tuple[str, str]:
    key, equals, value = text.partition("=")
    if not key or not equals:
        raise argparse.ArgumentTypeError(f"{text!r} is not KEY=VALUE")
    return key, value


def _seconds(text: str) -> float:
    """A wait that this command applies itself: zero or more seconds, or inf for no limit."""
    try:
        value = float(text)
    except ValueError:
        value = float("nan")
    if not value >= 0:  # nan too: it compares false with every clock reading, so the wait would never end
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of seconds (0 or more)")
    return value


class _Parser(argparse.ArgumentParser):
    """Reports an unusable command line the way every other error is reported: as JSON under --json."""

    json_errors = False  # set by main() from the raw arguments, since parsing is the thing that failed

    def error(self, message: str) -> NoReturn:
        if self.json_errors:
            hint = f"see `{self.prog} --help`"
            self.exit(
                USAGE, json.dumps({"error": {"code": "usage", "message": message, "hint": hint, "details": {}}}) + "\n"
            )
        super().error(message)


def _parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "-t",
        "--target",
        type=_identifier,
        default=argparse.SUPPRESS,
        help="target to use (default: the one `homunculus use` chose, or $HOMUNCULUS_TARGET)",
    )
    shared.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="print the result as JSON")

    parser = _Parser(  # subcommand parsers are created from the same class
        prog="homunculus",
        usage="homunculus [-t TARGET] [--json] COMMAND ...",
        description="Discover a robot's capabilities, read observations, and request motion through one interface.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-t", "--target", type=_identifier, help="target to use, for example fake:arm")
    parser.add_argument("--json", action="store_true", default=False, help="print the result as JSON")
    parser.add_argument("--version", action="version", version=f"homunculus {__version__} (protocol {PROTOCOL})")
    # prog: subcommands are named `homunculus goal cancel`, not after the usage line above.
    commands = parser.add_subparsers(
        dest="command", metavar="COMMAND", required=True, help=argparse.SUPPRESS, prog="homunculus"
    )
    summaries: dict[str, str] = {}  # top-level commands, listed by section in the epilog below

    def command(group: Any, name: str, run: Any, summary: str) -> argparse.ArgumentParser:
        if group is commands:
            summaries[name] = summary
            leaf = group.add_parser(name, parents=[shared], description=summary)
        else:
            leaf = group.add_parser(name, parents=[shared], help=summary, description=summary)
        leaf.set_defaults(run=run)
        return leaf

    def group(name: str, summary: str) -> Any:
        summaries[name] = summary
        node = commands.add_parser(name, description=summary)
        return node.add_subparsers(dest=f"{name}_command", metavar="ACTION", required=True)

    def backend_options(leaf: argparse.ArgumentParser) -> None:
        leaf.add_argument(
            "rig",
            nargs="?",
            metavar="RIG",
            help="a robot body for the mujoco backend to serve: a name from `homunculus rigs`, such as so101, "
            "or the path of a rig folder, such as ./my-arm",
        )
        leaf.add_argument(
            "--backend",
            metavar="NAME",
            help="fake, mujoco, task, an installed homunculus.backends entry point, or MODULE:FUNCTION "
            "(default: mujoco with a RIG, otherwise fake)",
        )
        leaf.add_argument(
            "--backend-arg",
            type=_backend_arg,
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help="an option for the backend, such as robot_id=left for mujoco; repeat for more",
        )
        leaf.add_argument(
            "--cameras",
            metavar="PATH",
            help="portable cameras.toml / .json camera rig to merge/override (or replace) on the backend",
        )
        leaf.add_argument(
            "--port", type=_port, default=0, metavar="N", help="port to listen on (default: any free port)"
        )

    def waiting(leaf: argparse.ArgumentParser, default: float = 60.0) -> None:
        leaf.add_argument(
            "--timeout",
            type=_seconds,
            default=default,
            metavar="S",
            help=f"longest wait in seconds (default: {default:g})",
        )

    demo = group("demo", "Run a local demo service: start, stop, status.")
    leaf = command(demo, "start", demo_start, "Start a local service in the background and add its robots as targets.")
    backend_options(leaf)
    leaf.add_argument(
        "--startup-timeout",
        type=_seconds,
        default=180.0,
        metavar="S",
        help="longest wait for the service to start, in seconds (default: 180)",
    )
    command(demo, "stop", demo_stop, "Stop the demo service and remove its files and targets.")
    command(demo, "status", demo_status, "Say whether the demo service is running.")

    service = group("service", "Manage a background service for any backend: start, stop, status.")
    leaf = command(service, "start", service_start, "Start any backend in the background and save its targets.")
    backend_options(leaf)
    leaf.add_argument(
        "--home",
        metavar="DIR",
        help="directory for the journal, tokens, and service record (default: $HOMUNCULUS_HOME/service)",
    )
    leaf.add_argument(
        "--startup-timeout",
        type=_seconds,
        default=180.0,
        metavar="S",
        help="longest wait for the service to start, in seconds (default: 180)",
    )
    leaf = command(service, "stop", service_stop, "Stop the background service and remove its files and targets.")
    leaf.add_argument("--home", metavar="DIR", help="service home directory (default: $HOMUNCULUS_HOME/service)")
    leaf = command(service, "status", service_status, "Say whether the background service is running.")
    leaf.add_argument("--home", metavar="DIR", help="service home directory (default: $HOMUNCULUS_HOME/service)")

    leaf = command(commands, "serve", serve, "Run a service in the foreground until interrupted.")
    leaf.add_argument("--demo-attempt", help=argparse.SUPPRESS)
    backend_options(leaf)
    leaf.add_argument(
        "--home",
        metavar="DIR",
        help="directory for the journal, tokens, and service record (default: under $HOMUNCULUS_HOME)",
    )
    leaf.add_argument(
        "--host",
        type=_host,
        default="127.0.0.1",
        metavar="ADDRESS",
        help="IPv4 address or host name to listen on (default: 127.0.0.1)",
    )
    leaf.add_argument(
        "--log-level",
        default="warning",
        choices=("debug", "info", "warning", "error"),
        help="how much the service logs to standard error (default: warning)",
    )

    command(commands, "rigs", list_rigs, "List built-in demo rigs and absorbed embodiment rigs.")
    leaf = command(commands, "absorb", absorb_cmd, "List or install embodiment plugins (backends + rigs).")
    leaf.add_argument(
        "body",
        nargs="?",
        metavar="BODY",
        help="embodiment name (e.g. so-101, lite6), local plugin path, or git+ URL; omit to list catalog",
    )
    leaf.add_argument("--sim", action="store_true", help="also download MuJoCo Menagerie assets and verify the rig")
    leaf.add_argument("--source", metavar="SPEC", help="override package source (path, wheel, or git+ URL)")
    leaf = command(commands, "shed", shed_cmd, "Remove an absorbed embodiment plugin from the local overlay.")
    leaf.add_argument("body", metavar="BODY", help="embodiment name or distribution name to remove")
    leaf = commands.add_parser(
        "studio",
        add_help=False,
        description="Launch the interactive 3D Oracle Studio (install with `homunculus absorb studio`).",
    )
    summaries["studio"] = "Launch the interactive 3D Oracle Studio (install with `homunculus absorb studio`)."
    leaf.set_defaults(run=studio_cmd)
    leaf.add_argument("studio_args", nargs=argparse.REMAINDER, metavar="ARGS")
    leaf = command(commands, "install", install, "Download a rig's robot and check that the rig works here.")
    leaf.epilog = (
        "The check loads the rig, then asks it to hold its start pose, to move each arm joint to a goal and "
        "back, to close and open its gripper, and to take a picture with each of its cameras. It shows that "
        "the rig is wired correctly. It does not show that the arm is strong enough for a task or that a camera "
        "is aimed well: look at the pictures. Once a rig's robot is downloaded, starting it needs no network."
    )
    leaf.add_argument(
        "rig", metavar="RIG", help="a name from `homunculus rigs`, or the path of a rig folder, such as ./my-arm"
    )
    leaf.add_argument(
        "--save",
        metavar="DIR",
        help="save the cameras' pictures into DIR (default: $HOMUNCULUS_HOME/images, ~/.homunculus/images if unset)",
    )

    cams = group("cameras", "Portable camera configs, lens presets & sim-over-real overlay.")
    command(cams, "presets", cameras_presets, "List built-in real camera sensor/lens presets and native FOVs.")
    leaf = command(cams, "init", cameras_init, "Generate a portable cameras.toml from a rig or starter template.")
    leaf.add_argument(
        "rig",
        nargs="?",
        metavar="RIG",
        help="optional rig name or folder to extract cameras from (omit for a blank overhead starter template)",
    )
    leaf.add_argument("--scene", metavar="XML", help="optional task scene.xml to compose before extracting cameras")
    leaf.add_argument("--out", metavar="PATH", help="write TOML/JSON to PATH instead of stdout")
    leaf.add_argument(
        "--replace",
        action="store_true",
        help="mark the generated file with replace = true so it replaces all base rig/scene cameras",
    )
    leaf = command(cams, "inspect", cameras_inspect, "Validate a cameras.toml and print resolved FOVs & intrinsics.")
    leaf.add_argument("path", metavar="PATH", help="path to cameras.toml or cameras.json")
    leaf = command(
        cams, "overlay", cameras_overlay, "Blend MuJoCo robot edges onto a real camera photo to verify sim-real parity."
    )
    leaf.add_argument("rig", metavar="RIG", help="rig name or folder to render")
    leaf.add_argument("--camera", required=True, type=_identifier, metavar="NAME", help="camera name in rig/cameras")
    leaf.add_argument("--cameras", metavar="PATH", help="portable cameras.toml to apply before rendering")
    leaf.add_argument("--scene", metavar="XML", help="optional task scene.xml")
    leaf.add_argument("--image", metavar="PATH", help="real camera photo (omit to capture live from --target)")
    leaf.add_argument("--joints", metavar="JSON_OR_PATH", help="joint positions JSON or file (with --image)")
    leaf.add_argument("--alpha", type=float, default=0.45, help="sim blend weight 0..1 (default: 0.45)")
    leaf.add_argument("--out", required=True, metavar="PATH", help="output overlay JPEG path")

    leaf = command(commands, "connect", connect, "Add the robots of a running service as targets.")
    leaf.add_argument("url", nargs="?", metavar="URL", help="service URL, for example http://127.0.0.1:8000")
    leaf.add_argument("--token", help="client access token")
    leaf.add_argument("--operator-token", help="operator access token, for stop without a session and management")
    leaf.add_argument("--home", metavar="DIR", help="read the URL and tokens from a local service's home directory")
    command(commands, "targets", targets, "List known targets.")
    leaf = command(commands, "use", use, "Choose the default target.")
    leaf.add_argument("name", type=_identifier, metavar="NAME", help="a name from `homunculus targets`")
    leaf = command(commands, "forget", forget, "Remove a saved target.")
    leaf.add_argument("name", type=_identifier, metavar="NAME", help="a name from `homunculus targets`")

    command(commands, "describe", describe, "Show what the robot supports and its current state.")
    leaf = command(commands, "observe", observe, "Read the latest measurements (and camera images).")
    leaf.epilog = (
        "Values are in metres, radians, seconds, newtons, and newton-metres. A rotating joint is measured in "
        "radians and a sliding joint in metres; `homunculus describe` lists the unit of every joint that takes "
        "positions."
    )
    leaf.add_argument(
        "--camera",
        type=_identifier,
        action="append",
        default=[],
        metavar="NAME",
        help="also record this camera, or 'all' for every robot camera (repeatable)",
    )
    leaf.add_argument(
        "--save",
        metavar="DIR",
        help="save recorded images into DIR (default: $HOMUNCULUS_HOME/images, ~/.homunculus/images if unset)",
    )
    leaf.add_argument("--after-sequence", type=int, metavar="N", help="wait for measurements newer than observation N")
    leaf.add_argument(
        "--wait", type=_seconds, default=2.0, metavar="S", help="longest wait with --after-sequence (default: 2)"
    )
    leaf.add_argument("--follow", action="store_true", help="keep reading observations until interrupted or --count")
    leaf.add_argument("--every", type=_seconds, default=0.2, metavar="S", help="cadence with --follow (default: 0.2)")
    leaf.add_argument("--count", type=int, metavar="N", help="stop --follow after N observations")
    leaf.add_argument(
        "--crop",
        nargs=4,
        type=int,
        metavar=("X", "Y", "W", "H"),
        help="also save a zoomed JPEG cropped to pixel rectangle (X, Y, W, H)",
    )

    leaf = command(commands, "record", record, "Record control-rate telemetry and periodic camera frames (trace-v1).")
    leaf.add_argument("--out", required=True, metavar="DIR", help="output directory for the trace-v1 bundle")
    leaf.add_argument(
        "--camera",
        type=_identifier,
        action="append",
        default=[],
        metavar="NAME",
        help="camera to capture, or 'all' for every robot camera (repeatable)",
    )
    leaf.add_argument("--every", type=_seconds, default=0.2, metavar="S", help="camera capture interval (default: 0.2)")
    leaf.add_argument("--duration", type=_seconds, metavar="S", help="stop after this many seconds")
    leaf.add_argument("--max-frames", type=int, metavar="N", help="stop after capturing N camera frame sets")
    leaf.add_argument("--contact-sheet", action="store_true", help="render an annotated contact_sheet.jpg strip")

    leaf = command(commands, "diff", diff_cmd, "Compare two trace-v1 bundles (e.g., sim vs. real).")
    leaf.add_argument("trace_a", metavar="TRACE_A", help="baseline trace-v1 directory")
    leaf.add_argument("trace_b", metavar="TRACE_B", help="candidate trace-v1 directory")

    ground = group(
        "ground", "Query live kinematic frames and calibrated camera projection: pose, project, unproject, clearance."
    )
    leaf = command(ground, "pose", ground_pose, "Resolve a frame's live pose in another frame.")
    leaf.add_argument("frame", type=_identifier, metavar="FRAME", help="frame name from `homunculus describe`")
    leaf.add_argument(
        "--in", dest="in_frame", default="world", metavar="PARENT", help="reference frame (default: world)"
    )
    leaf = command(ground, "project", ground_project, "Project a 3D point into a calibrated camera's pixels.")
    leaf.add_argument("point", nargs=3, type=float, metavar=("X", "Y", "Z"), help="3D point in metres")
    leaf.add_argument("--camera", required=True, type=_identifier, metavar="NAME", help="camera sensor name")
    leaf.add_argument("--frame", default="world", metavar="FRAME", help="frame of X Y Z (default: world)")
    leaf = command(
        ground, "unproject", ground_unproject, "Unproject pixel (u, v) to a 3D point using depth or plane Z."
    )
    leaf.add_argument("pixel", nargs=2, type=float, metavar=("U", "V"), help="pixel column U and row V")
    leaf.add_argument("--camera", required=True, type=_identifier, metavar="NAME", help="camera sensor name")
    leaf.add_argument("--depth", type=float, metavar="M", help="depth along camera optical z axis in metres")
    leaf.add_argument("--plane-z", type=float, metavar="M", help="intersect ray with horizontal plane z=M")
    leaf.add_argument("--in", dest="in_frame", metavar="FRAME", help="output frame (default: camera pose frame)")
    leaf = command(
        ground,
        "clearance",
        ground_clearance,
        "Estimate walkable free space ahead and lateral obstacle clearance from a depth camera.",
    )
    leaf.add_argument("--camera", required=True, type=_identifier, metavar="NAME", help="depth camera sensor name")
    leaf.add_argument("--width", type=float, default=0.6, metavar="M", help="corridor width in metres (default: 0.6)")
    leaf.add_argument(
        "--obstacle-height",
        type=float,
        default=0.06,
        metavar="M",
        help="minimum height above floor that counts as an obstacle (default: 0.06)",
    )
    leaf.add_argument(
        "--in", dest="in_frame", default="base_heading", metavar="FRAME", help="output frame (default: base_heading)"
    )

    command(commands, "doctor", doctor_cmd, "Diagnose CLI, target, service reachability, measurements, and cameras.")

    leaf = command(commands, "check", check_cmd, "Qualify any connected robot and optionally write a trace-v1 bundle.")
    leaf.add_argument("--out", metavar="DIR", help="optional trace-v1 directory for sim-vs-real diffing")
    leaf.add_argument("--hold", type=_seconds, default=2.0, metavar="S", help="static hold check duration (default: 2)")
    leaf.add_argument(
        "--move", type=_seconds, default=1.5, metavar="S", help="per-joint trajectory duration (default: 1.5)"
    )
    leaf = command(commands, "video", video, "Print a link that plays a camera live in a browser.")
    leaf.add_argument(
        "camera", type=_identifier, metavar="CAMERA", help="a camera that `homunculus describe` lists with live video"
    )

    session = group("session", "Open, renew, or close the control session.")
    leaf = command(session, "open", session_open, "Acquire the control session. Nothing moves.")
    leaf.add_argument("--lifetime", type=float, metavar="S", help="lifetime in seconds (default: the service's)")
    leaf.add_argument(
        "--takeover",
        action="store_true",
        help="operator only: revoke the current holder first; the new session is the operator's",
    )
    leaf.add_argument(
        "--request-id",
        type=_identifier,
        metavar="ID",
        help="reuse an ID to learn the session of an unanswered attempt",
    )
    leaf = command(session, "renew", session_renew, "Extend the session. Goals and streams are not extended.")
    leaf.add_argument("--lifetime", type=float, metavar="S", help="new lifetime in seconds (default: the service's)")
    command(session, "close", session_close, "Release authority and stop what this session commanded.")

    def velocity_options(leaf: argparse.ArgumentParser) -> None:
        leaf.add_argument("--forward", type=float, metavar="M_S", help="forward speed in m/s (default: 0)")
        leaf.add_argument("--left", type=float, metavar="M_S", help="leftward speed in m/s (default: 0)")
        leaf.add_argument(
            "--yaw", type=float, metavar="RAD_S", help="turn rate in rad/s, positive to the left (default: 0)"
        )

    goal = group("goal", "Finite movements: joints, gripper, grasp, hand, pose, move, base, submit.")
    last_goal = "default: the last goal submitted to this target"

    def goal_options(leaf: argparse.ArgumentParser, on: bool = True) -> None:
        if on:
            leaf.add_argument(
                "--on",
                type=_identifier,
                metavar="NAME",
                help="which of the robot's targets to command, if several offer this",
            )
        leaf.add_argument("--wait", action="store_true", help="wait for the outcome; exit 1 unless it succeeded")
        waiting(leaf)
        leaf.add_argument(
            "--dry-run", action="store_true", help="check the request without reserving or moving anything"
        )
        leaf.add_argument(
            "--no-session",
            action="store_true",
            help="do not automatically open/close a session when the robot is free",
        )
        leaf.add_argument("--max-execution", type=float, metavar="S", help="execution-time deadline")
        leaf.add_argument("--max-wall", type=float, metavar="S", help="wall-time deadline")
        leaf.add_argument(
            "--request-id",
            type=_identifier,
            metavar="ID",
            help="reuse an ID to retry a request without running it twice",
        )
        relation = leaf.add_mutually_exclusive_group()
        relation.add_argument(
            "--after",
            dest="after_goal_id",
            type=_identifier,
            metavar="GOAL_ID",
            help="queue this goal to start once GOAL_ID succeeds",
        )
        relation.add_argument(
            "--replace",
            dest="replace_goal_id",
            type=_identifier,
            metavar="GOAL_ID",
            help="replace queued GOAL_ID or smoothly supersede active GOAL_ID mid-motion",
        )
        leaf.add_argument("--frames", type=int, metavar="N", help="record trace-v1 with N uniformly spaced frames")
        leaf.add_argument(
            "--camera",
            type=_identifier,
            action="append",
            default=[],
            metavar="NAME",
            help="camera to capture during --wait, or 'all' (repeatable)",
        )
        leaf.add_argument("--contact-sheet", action="store_true", help="write contact_sheet.jpg alongside the trace")
        leaf.add_argument("--save", metavar="DIR", help="output directory for the trace-v1 bundle")

    leaf = command(goal, "submit", goal_submit, "Submit a goal from a JSON file: an action, or a full request.")
    leaf.add_argument("--file", required=True, metavar="PATH", help="JSON file, or - for standard input")
    goal_options(leaf, on=False)
    leaf = command(
        goal,
        "joints",
        goal_joints,
        "Move named joints to positions (uses joints.smooth/1 when offered and --duration is omitted).",
    )
    leaf.add_argument(
        "joint",
        nargs="+",
        metavar="JOINT=POSITION",
        help="absolute JOINT=POS or relative JOINT+=DELTA / JOINT-=DELTA (radians or metres)",
    )
    leaf.add_argument("--duration", type=float, metavar="S", help="fixed trajectory duration (joints.trajectory/1)")
    leaf.add_argument("--smooth", action="store_true", help="require auto-timed C2 quintic motion (joints.smooth/1)")
    leaf.add_argument("--speed-scale", type=float, metavar="SCALE", help="smooth speed scale in (0, 1]")
    leaf.add_argument("--min-duration", type=float, metavar="S", help="minimum duration for smooth motion")
    leaf.add_argument("--relative", action="store_true", help="treat all joint values as deltas from current positions")
    leaf.add_argument("--goal-tolerance", type=float, metavar="TOL", help="tighten goal arrival tolerance")
    leaf.add_argument("--path-tolerance", type=float, metavar="TOL", help="tighten path tracking tolerance")
    goal_options(leaf)
    leaf = command(goal, "gripper", goal_gripper, "Move a parallel gripper to a width (gripper.width/1).")
    leaf.add_argument("width", type=float, metavar="WIDTH_M", help="gap between the fingers in metres")
    goal_options(leaf)
    leaf = command(goal, "grasp", goal_grasp, "Close a gripper until contact and keep squeezing (gripper.grasp/1).")
    leaf.add_argument("--min-width", type=float, metavar="M", help="minimum stopped gap proving an object is held")
    leaf.add_argument("--max-width", type=float, metavar="M", help="maximum stopped gap expected for the object")
    goal_options(leaf)
    leaf = command(goal, "hand", goal_hand, "Move a hand to a named posture (hand.posture/1).")
    leaf.add_argument("posture", metavar="POSTURE", help="a posture the robot advertises, for example fist")
    goal_options(leaf)
    leaf = command(
        goal, "pose", goal_pose, "Move a tool, such as a hand, in a straight line to a pose (tool.pose.linear/1)."
    )
    leaf.add_argument("position", nargs="*", type=float, metavar="X Y Z", help="absolute position in metres")
    leaf.add_argument(
        "--delta",
        nargs=3,
        type=float,
        metavar=("DX", "DY", "DZ"),
        help="relative displacement in --frame (world, base, tool, or a calibrated camera frame)",
    )
    leaf.add_argument(
        "--orientation",
        nargs=4,
        type=float,
        metavar=("QX", "QY", "QZ", "QW"),
        help="unit quaternion in x y z w order (optional with --delta: keeps current orientation)",
    )
    leaf.add_argument("--frame", default="world", help="frame of the pose or --delta (default: world)")
    leaf.add_argument("--speed", type=float, metavar="M_S", help="peak speed (default: the robot's)")
    leaf.add_argument("--position-tolerance", type=float, metavar="M", help="how close counts as reached")
    leaf.add_argument("--orientation-tolerance", type=float, metavar="RAD", help="how close counts as reached")
    goal_options(leaf)
    leaf = command(goal, "base", goal_base, "Travel at one velocity for a time, then stop (base.planar_velocity/1).")
    velocity_options(leaf)
    leaf.add_argument(
        "--duration",
        type=float,
        required=True,
        metavar="S",
        help="travel time in seconds; the goal then stops the base",
    )
    goal_options(leaf)
    leaf = command(
        goal,
        "move",
        goal_move,
        "Move the base by a relative distance/turn or toward a 3D point/pixel, then stop (base.planar_move/1).",
    )
    leaf.add_argument("--forward", type=float, metavar="M", help="distance forward in metres (negative = backward)")
    leaf.add_argument("--left", type=float, metavar="M", help="distance left in metres (negative = right)")
    leaf.add_argument("--turn", type=float, metavar="DEG", help="heading turn in degrees (positive = left)")
    leaf.add_argument("--to", nargs=2, type=float, metavar=("X", "Y"), help="target X Y point in --frame (metres)")
    leaf.add_argument("--frame", default="base_heading", help="frame of --to X Y (default: base_heading)")
    leaf.add_argument(
        "--to-pixel",
        nargs=2,
        type=float,
        metavar=("U", "V"),
        help="unproject pixel (U, V) from --camera (or the robot's sole camera) into base_heading and move there",
    )
    leaf.add_argument("--depth", type=float, metavar="M", help="explicit depth along optical z for --to-pixel")
    leaf.add_argument("--plane-z", type=float, metavar="M", help="intersect ray with z=M plane for --to-pixel")
    leaf.add_argument("--stop-short", type=float, metavar="M", help="stop M metres before the target point")
    leaf.add_argument("--speed", type=float, metavar="M_S", help="peak translation speed in m/s")
    leaf.add_argument("--yaw-rate", type=float, metavar="RAD_S", help="peak turn rate in rad/s")
    leaf.add_argument("--position-tolerance", type=float, metavar="M", help="tighten arrival position tolerance")
    leaf.add_argument("--yaw-tolerance", type=float, metavar="DEG", help="tighten arrival yaw tolerance (degrees)")
    goal_options(leaf)
    leaf = command(goal, "inspect", goal_inspect, "Show a goal's state and result (default: the last one submitted).")
    leaf.add_argument("goal_id", nargs="?", type=_identifier, metavar="GOAL_ID", help=last_goal)
    leaf.add_argument("--wait", action="store_true", help="wait until it finishes; exit 1 unless it succeeded")
    waiting(leaf)
    leaf = command(goal, "cancel", goal_cancel, "Stop one goal. Other activity continues.")
    leaf.add_argument("goal_id", nargs="?", type=_identifier, metavar="GOAL_ID", help=last_goal)
    leaf.add_argument("--no-wait", action="store_true", help="return before the stop is confirmed")
    waiting(leaf, 15.0)

    stream = group("stream", "Continuous velocity targets: open, update, close.")

    def setpoint_options(leaf: argparse.ArgumentParser, request: str) -> None:
        velocity_options(leaf)
        leaf.add_argument(
            "--basis",
            type=_identifier,
            metavar="OBSERVATION_ID",
            help=(
                "the observation this target was decided on: the target is valid for the stream's window "
                "from the time that observation was issued (default: an observation read now)"
            ),
        )
        leaf.add_argument(
            "--file", metavar="PATH", help=f"JSON file with {request}, in place of the flags, or - for standard input"
        )

    last_stream = "default: the last stream opened in the recorded session"
    leaf = command(stream, "open", stream_open, "Open a velocity stream with its first target.")
    setpoint_options(leaf, "a stream request")
    leaf.add_argument("--validity", type=float, metavar="S", help="how long each target stays valid (default: 1)")
    leaf.add_argument("--on", type=_identifier, metavar="NAME", help="which of the robot's targets to command")
    leaf.add_argument("--dry-run", action="store_true", help="check the request without opening anything")
    leaf = command(stream, "update", stream_update, "Replace the stream's target. Nothing stops in between.")
    leaf.add_argument("stream_id", nargs="?", type=_identifier, metavar="STREAM_ID", help=last_stream)
    setpoint_options(leaf, "a target or an update request")
    leaf = command(stream, "inspect", stream_inspect, "Show accepted and applied sequence, expiry, and state.")
    leaf.add_argument("stream_id", nargs="?", type=_identifier, metavar="STREAM_ID", help=last_stream)
    leaf = command(stream, "close", stream_close, "Close the stream, which stops the motion it commanded.")
    leaf.add_argument("stream_id", nargs="?", type=_identifier, metavar="STREAM_ID", help=last_stream)
    waiting(leaf, 15.0)

    leaf = command(commands, "stop", stop, "Stop everything this session commands.")
    leaf.add_argument("--operator", action="store_true", help="stop as operator: needs no session or current context")
    leaf.add_argument("--no-wait", action="store_true", help="return before stopping is confirmed")
    waiting(leaf, 30.0)
    leaf = command(commands, "manage", manage, "Run an operator operation, such as recover or world.reset.")
    leaf.add_argument("operation", metavar="OPERATION", help="see `homunculus describe` for this robot's operations")
    leaf.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="one parameter; VALUE is read as JSON when it parses, else as text (repeatable)",
    )
    leaf.add_argument("--file", metavar="PATH", help="JSON object of parameters")
    leaf.add_argument(
        "--request-id",
        type=_identifier,
        metavar="ID",
        help="reuse an ID to retry a request without running it twice",
    )
    leaf.add_argument("--no-wait", action="store_true", help="return before the operation finishes")
    waiting(leaf, 120.0)
    operation = group("operation", "Inspect a stop or management operation.")
    leaf = command(operation, "inspect", operation_inspect, "Show an operation's progress and outcome.")
    leaf.add_argument(
        "operation_id",
        nargs="?",
        type=_identifier,
        metavar="OPERATION_ID",
        help="default: the last stop or management operation on this target",
    )
    leaf = command(commands, "events", events, "Print numbered runtime events (--follow to keep reading).")
    leaf.add_argument("--after", type=int, default=0, metavar="N", help="only events numbered above N")
    leaf.add_argument("--follow", action="store_true", help="keep printing new events until interrupted")
    command(commands, "version", version, "Print the version.")

    sections = {
        "Get started": [
            "demo",
            "service",
            "absorb",
            "shed",
            "studio",
            "rigs",
            "cameras",
            "install",
            "check",
            "doctor",
            "targets",
            "use",
            "connect",
            "forget",
            "serve",
        ],
        "Read the robot": ["describe", "observe", "ground", "record", "diff", "video", "events"],
        "Move it": ["session", "goal", "stream"],
        "Stop and recover": ["stop", "manage", "operation"],
        "Other": ["version"],
    }
    listed = itertools.chain.from_iterable(sections.values())
    assert sorted(listed) == sorted(summaries), "every command is listed once"
    width = max(map(len, summaries)) + 2
    listing = [
        f"{title}:\n" + "\n".join(f"  {name.ljust(width)}{summaries[name]}" for name in names)
        for title, names in sections.items()
    ]
    parser.epilog = (
        "\n\n".join(listing)
        + "\n\nStart with `homunculus demo start`, then `homunculus describe`. Every command has --help."
    )
    return parser


def _hint(args: argparse.Namespace, error: RobotError) -> str | None:
    """What to do about a refusal. Three of them depend on more than the error's code."""
    if args.run is stop and error.code in ("session_invalid", "stale_context"):
        # Whoever typed a stop wants the robot stopped. A session that has ended, or that belongs to an
        # earlier context, stops nothing, so the advice is the operator's stop and not a new session.
        return STOP_WITHOUT_SESSION
    if error.code == "request_conflict":
        # Whoever repeats an ID wants to know what its request did; under a new ID it would run again.
        inspect = INSPECT.get(error.details.get("kind"))
        operation_id = error.details["operation_id"]
        shown = f"`homunculus {inspect} {operation_id}` shows what that request did; " if inspect else ""
        return f"{shown}a request that differs in any way (arguments, session, or the robot's context) needs a new ID"
    flag = DEADLINE_FLAGS.get(error.details.get("parameter"))
    if error.code == "limit_exceeded" and flag and "minimum" in error.details:
        # A movement that cannot fit its deadline. That deadline is often the default, which nobody typed.
        return f"allow more than {error.details['minimum']:g} s with {flag}, or ask for a shorter movement"
    return HINTS.get(error.code)


def main(argv: list[str] | None = None) -> int:
    absorb_mod.activate_plugins()
    arguments = sys.argv[1:] if argv is None else argv
    out = sys.stdout  # None when the command starts with standard output closed; print() then writes nothing
    if isinstance(out, io.TextIOWrapper):
        # A character the terminal's encoding cannot show is written escaped, as on standard error, not raised.
        out.reconfigure(errors="backslashreplace")
    _Parser.json_errors = "--json" in arguments
    if arguments and arguments[0] == "studio":
        args = argparse.Namespace(run=studio_cmd, studio_args=arguments[1:], json=False)
    else:
        args = _parser().parse_args(arguments)

    def fail(code: str, message: str, status: int, hint: str | None = None, details: Any = None) -> int:
        if args.json:
            print(
                json.dumps({"error": {"code": code, "message": message, "hint": hint, "details": details or {}}}),
                file=sys.stderr,
            )
        else:
            shown = f"{message} [{code}]" if status == REFUSED else message
            print(f"error: {shown}" + (f"\n  hint: {hint}" if hint else ""), file=sys.stderr)
        return status

    try:
        status = args.run(args)
        if out is not None:
            out.flush()  # a reader that went away is noticed here, not as noise when the interpreter exits
        return status
    except UsageError as error:
        return fail("usage", str(error), USAGE)
    except ValidationError as error:
        first = error.errors()[0]
        return fail("usage", f"{'.'.join(str(p) for p in first['loc'])}: {first['msg']}", USAGE)
    except RobotError as error:
        return fail(error.code, error.message, REFUSED, _hint(args, error), error.details)
    except WaitTimeout as error:
        return fail("wait_timeout", error.message, FAILED, error.hint)
    except (WaitInterrupted, RequestInterrupted) as error:
        # The robot or the service goes on without this command, so the command says what it leaves behind.
        return fail("interrupted", error.message, INTERRUPTED, error.hint)
    except ClientError as error:
        return fail("client", error.message, NO_SERVICE, error.hint)
    except StartupError as error:  # `homunculus serve`: the service or its backend says why it cannot start
        return fail("startup", str(error), FAILED)
    except BrokenPipeError:
        # The reader of the output went away, as in `homunculus events --follow | head`. Standard output is pointed
        # elsewhere so that nothing more is written to the closed pipe, and the command ends as shell tools do.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return OUTPUT_CLOSED
    except OSError as error:  # a file or directory this command needs, such as $HOMUNCULUS_HOME or --save
        return fail("client", _file_problem(error), NO_SERVICE)
    except KeyboardInterrupt:
        return INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
