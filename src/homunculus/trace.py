"""Client-side trace-v1 capture, contact sheets, and sim-vs-real trace diffing.

The server keeps only a bounded in-memory ring of control-loop ticks (GET /ticks).
Everything else — screenshot cadence, uniform N-frame subsampling, atomic bundle writing,
contact-sheet rendering, and trace comparison — lives here on the client side.
"""

from __future__ import annotations

import bisect
import contextlib
import io
import json
import math
import os
import secrets
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from pydantic import Field, ValidationError

from .client import IMAGE_SUFFIX, ClientError, RobotClient, WaitTimeout
from .models import (
    TERMINAL_GOAL_STATES,
    BaseVelocityGoal,
    CameraImage,
    Goal,
    JointTrajectoryGoal,
    Model,
    RobotDescription,
    Tick,
)
from .runtime import Clock, SystemClock

TRACE_FORMAT = "trace-v1"


class FrameRecord(Model):
    """One line of frames.jsonl: a captured image linked to its tick sequence and file."""

    frame_index: int
    sensor: str
    tick_sequence: int
    t_s: float
    file: str
    camera_image: CameraImage


class JointStats(Model):
    """Tracking and hardware telemetry metrics for one joint over a recorded trace."""

    samples: int
    rmse_vs_ref: float | None = None
    peak_error_vs_ref: float | None = None
    final_error_vs_ref: float | None = None
    peak_load_pct: float | None = None
    min_voltage_v: float | None = None
    temp_delta_c: float | None = None


class TraceSummary(Model):
    """summary.json for a trace-v1 bundle."""

    format: str = TRACE_FORMAT
    robot_id: str
    physics: str
    duration_s: float
    tick_count: int
    tick_gap: bool
    frame_count: int
    goal_id: str | None = None
    goal_state: str | None = None
    goal_reason: str | None = None
    joints: dict[str, dict[str, JointStats]] = Field(default_factory=dict)


class JointDiff(Model):
    """Paired trajectory delta for one joint between trace A (baseline) and trace B (candidate)."""

    samples: int
    rmse: float
    peak_delta: float
    mean_bias: float
    final_delta: float
    peak_tracking_error_a: float | None = None
    peak_tracking_error_b: float | None = None


class TraceDiff(Model):
    """Embodiment-agnostic comparison between two trace-v1 bundles."""

    trace_a: str
    trace_b: str
    robot_a: str
    robot_b: str
    physics_a: str
    physics_b: str
    duration_a_s: float
    duration_b_s: float
    overlap_s: float
    tick_count_a: int
    tick_count_b: int
    gap_a: bool
    gap_b: bool
    joints: dict[str, dict[str, JointDiff]]


@dataclass(frozen=True)
class CapturedFrame:
    """One camera capture held in memory before final N-frame selection."""

    sensor: str
    tick_sequence: int
    t_s: float
    image: CameraImage
    data: bytes


@dataclass(frozen=True)
class TickDrain:
    """Result of paging through `/ticks` above a cursor."""

    ticks: list[Tick]
    gap: bool
    latest_sequence: int


def _write_atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_atomic_json(path: Path, document: Any) -> None:
    _write_atomic_bytes(path, (json.dumps(document, indent=2) + "\n").encode("utf-8"))


def subsample_indices(total: int, target: int) -> list[int]:
    """Select `target` uniformly spaced indices from `range(total)`, preserving first and last."""
    if total <= 0 or target <= 0:
        return []
    if total <= target:
        return list(range(total))
    if target == 1:
        return [total - 1]
    return [round(i * (total - 1) / (target - 1)) for i in range(target)]


def resolve_cameras(description: RobotDescription, requested: Sequence[str]) -> list[str]:
    """Expand 'all' to the robot's own camera sensors, preserving order and deduplicating."""
    own = [sensor.id for sensor in description.sensors if sensor.kind == "camera"]
    resolved: list[str] = []
    for name in requested:
        items = own if name == "all" else [name]
        for item in items:
            if item not in resolved:
                resolved.append(item)
    return resolved


def drain_ticks(client: RobotClient, after: int, *, page_size: int = 2000) -> TickDrain:
    """Fetch all retained ticks strictly above `after`, paging cleanly across batches."""
    collected: list[Tick] = []
    cursor = after
    gap = False
    while True:
        batch = client.ticks(after=cursor, limit=page_size)
        gap = gap or batch.gap
        if not batch.ticks:
            return TickDrain(collected, gap, max(cursor, batch.latest_sequence))
        collected.extend(batch.ticks)
        cursor = batch.ticks[-1].sequence
        if cursor >= batch.latest_sequence or len(batch.ticks) < page_size:
            return TickDrain(collected, gap, max(cursor, batch.latest_sequence))


def summarize_ticks(
    description: RobotDescription,
    ticks: Sequence[Tick],
    *,
    gap: bool,
    frame_count: int,
    goal: Goal | None = None,
) -> TraceSummary:
    """Compute per-resource, per-joint tracking and hardware metrics from recorded ticks."""
    duration = _tick_times(ticks)[-1] if len(ticks) >= 2 else 0.0
    by_resource: dict[str, dict[str, JointStats]] = {}

    for resource in description.resources:
        rid = resource.id
        joint_stats: dict[str, JointStats] = {}
        for jname in resource.joints:
            errors: list[float] = []
            loads: list[float] = []
            volts: list[float] = []
            temps: list[float] = []
            sample_count = 0
            for tick in ticks:
                sample = tick.samples.get(rid)
                if sample is None or not sample.valid:
                    continue
                positions = sample.values.get("positions")
                if not isinstance(positions, Mapping) or jname not in positions:
                    continue
                sample_count += 1
                ref_map = tick.holding.get(rid)
                if isinstance(ref_map, Mapping) and jname in ref_map:
                    errors.append(abs(float(positions[jname]) - float(ref_map[jname])))
                load_map = sample.values.get("loads_pct")
                if isinstance(load_map, Mapping) and jname in load_map:
                    loads.append(abs(float(load_map[jname])))
                volt_map = sample.values.get("voltages_v")
                if isinstance(volt_map, Mapping) and jname in volt_map:
                    volts.append(float(volt_map[jname]))
                temp_map = sample.values.get("temperatures_c")
                if isinstance(temp_map, Mapping) and jname in temp_map:
                    temps.append(float(temp_map[jname]))
            if sample_count == 0:
                continue
            joint_stats[jname] = JointStats(
                samples=sample_count,
                rmse_vs_ref=math.sqrt(sum(e * e for e in errors) / len(errors)) if errors else None,
                peak_error_vs_ref=max(errors) if errors else None,
                final_error_vs_ref=errors[-1] if errors else None,
                peak_load_pct=max(loads) if loads else None,
                min_voltage_v=min(volts) if volts else None,
                temp_delta_c=(temps[-1] - temps[0]) if len(temps) >= 2 else None,
            )
        if joint_stats:
            by_resource[rid] = joint_stats

    return TraceSummary(
        robot_id=description.robot_id,
        physics=description.backend.physics,
        duration_s=duration,
        tick_count=len(ticks),
        tick_gap=gap,
        frame_count=frame_count,
        goal_id=goal.goal_id if goal else None,
        goal_state=goal.state if goal else None,
        goal_reason=goal.result.reason if goal and goal.result else None,
        joints=by_resource,
    )


def render_contact_sheet(
    frames: Sequence[tuple[Path, str]],
    out_path: Path,
    *,
    max_tiles: int = 24,
    max_cols: int = 6,
) -> Path:
    """Render an annotated strip/grid JPEG for VLM/human inspection (auto-subsamples long recordings)."""
    if not frames:
        raise ClientError("cannot render a contact sheet without captured frames")
    try:
        from PIL import Image, ImageDraw
    except ImportError as error:
        raise ClientError(
            f"--contact-sheet requires Pillow: {error}",
            hint="install the `mujoco` extra or `pillow` to render contact sheets",
        ) from None

    selected = (
        [frames[i] for i in subsample_indices(len(frames), max_tiles)] if len(frames) > max_tiles else list(frames)
    )
    with contextlib.ExitStack() as stack:
        opened: list[tuple[Any, str]] = []
        for path, label in selected:
            raw = stack.enter_context(Image.open(path))
            rgb = raw.convert("RGB")
            stack.callback(rgb.close)
            opened.append((rgb, label))
        tile_h = min(360, max(img.height for img, _ in opened))
        banner_h = 26
        resized: list[tuple[Any, str]] = []
        for img, label in opened:
            tile_w = max(1, round(img.width * tile_h / img.height))
            tile = img.resize((tile_w, tile_h))
            stack.callback(tile.close)
            resized.append((tile, label))
        cols = min(len(resized), max(1, max_cols))
        rows = math.ceil(len(resized) / cols)
        cell_w = max(img.width for img, _ in resized)
        cell_h = tile_h + banner_h
        sheet = Image.new("RGB", (cell_w * cols, cell_h * rows), color=(24, 24, 28))
        stack.callback(sheet.close)
        draw = ImageDraw.Draw(sheet)
        for idx, (img, label) in enumerate(resized):
            row, col = divmod(idx, cols)
            x, y = col * cell_w, row * cell_h
            sheet.paste(img, (x, y + banner_h))
            draw.text((x + 6, y + 6), label, fill=(240, 240, 240))
            if col > 0:
                draw.line([(x, y), (x, y + cell_h)], fill=(80, 80, 90), width=1)
            if row > 0:
                draw.line([(x, y), (x + cell_w, y)], fill=(80, 80, 90), width=1)
        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=90)
        _write_atomic_bytes(out_path, buf.getvalue())
    return out_path


class TraceWriter:
    """Atomic writer for a trace-v1 directory, owned by a `with` block."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        nonce = f"{os.getpid()}.{secrets.token_hex(4)}"
        self._ticks_tmp = out_dir / f".ticks.jsonl.{nonce}.tmp"
        self._frames_tmp = out_dir / f".frames.jsonl.{nonce}.tmp"
        self._sheet_inputs: list[tuple[Path, str]] = []
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "frames").mkdir(exist_ok=True)
        with contextlib.ExitStack() as stack:
            self._ticks_file: io.TextIOWrapper = stack.enter_context(self._ticks_tmp.open("w", encoding="utf-8"))
            self._frames_file: io.TextIOWrapper = stack.enter_context(self._frames_tmp.open("w", encoding="utf-8"))
            self._stack = stack.pop_all()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._stack.close()
        if exc_type is None:
            os.replace(self._ticks_tmp, self.out_dir / "ticks.jsonl")
            os.replace(self._frames_tmp, self.out_dir / "frames.jsonl")
        else:
            self._ticks_tmp.unlink(missing_ok=True)
            self._frames_tmp.unlink(missing_ok=True)

    def write_meta(
        self,
        description: RobotDescription,
        *,
        goal: Goal | None = None,
        cameras: Sequence[str] = (),
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "format": TRACE_FORMAT,
            "robot": description.model_dump(mode="json"),
            "cameras": list(cameras),
        }
        if goal is not None:
            payload["goal"] = goal.model_dump(mode="json")
        if extra:
            payload.update(extra)
        _write_atomic_json(self.out_dir / "meta.json", payload)

    def write_summary(self, summary: TraceSummary) -> None:
        _write_atomic_json(self.out_dir / "summary.json", summary.model_dump(mode="json"))

    def append_ticks(self, ticks: Sequence[Tick]) -> None:
        for tick in ticks:
            self._ticks_file.write(tick.model_dump_json() + "\n")

    def add_frame(self, frame: CapturedFrame, index: int) -> FrameRecord:
        suffix = IMAGE_SUFFIX.get(frame.image.media_type, ".bin")
        rel = f"frames/{frame.sensor}-{index:03d}{suffix}"
        dest = self.out_dir / rel
        _write_atomic_bytes(dest, frame.data)
        record = FrameRecord(
            frame_index=index,
            sensor=frame.sensor,
            tick_sequence=frame.tick_sequence,
            t_s=frame.t_s,
            file=rel,
            camera_image=frame.image,
        )
        self._frames_file.write(record.model_dump_json() + "\n")
        if frame.image.kind == "rgb":
            self._sheet_inputs.append((dest, f"{frame.sensor} #{index} t={frame.t_s:.2f}s"))
        return record

    def add_frames(self, frames: Sequence[CapturedFrame]) -> list[FrameRecord]:
        per_sensor: dict[str, int] = {}
        records: list[FrameRecord] = []
        for frame in frames:
            idx = per_sensor.get(frame.sensor, 0)
            per_sensor[frame.sensor] = idx + 1
            records.append(self.add_frame(frame, idx))
        return records

    def write_contact_sheet(self) -> Path:
        return render_contact_sheet(self._sheet_inputs, self.out_dir / "contact_sheet.jpg")


def _planned_duration_s(goal: Goal) -> float | None:
    action = goal.contract.action
    if isinstance(action, JointTrajectoryGoal) and action.points:
        return float(action.points[-1].time_s)
    if isinstance(action, BaseVelocityGoal):
        return float(action.duration_s)
    return None


def capture_frames(
    client: RobotClient,
    cameras: Sequence[str],
    *,
    t0: float,
    clock: Clock,
) -> list[CapturedFrame]:
    """Capture one observation across `cameras`, tagged with current tick sequence and stripped CameraImage."""
    obs = client.observe(cameras)
    tick_seq = client.ticks(limit=0).latest_sequence
    t_s = max(0.0, clock.now() - t0)
    cam_fields = set(CameraImage.model_fields)
    return [
        CapturedFrame(
            sensor=handle.sensor,
            tick_sequence=tick_seq,
            t_s=t_s,
            image=CameraImage.model_validate(handle.model_dump(include=cam_fields)),
            data=client.image(handle.handle),
        )
        for handle in obs.images
    ]


def write_trace_bundle(
    out_dir: Path,
    description: RobotDescription,
    ticks: Sequence[Tick],
    frames: Sequence[CapturedFrame],
    *,
    gap: bool,
    cameras: Sequence[str] = (),
    goal: Goal | None = None,
    extra: Mapping[str, Any] | None = None,
    contact_sheet: bool = False,
) -> tuple[TraceSummary, Path | None]:
    """Atomically write meta.json, ticks.jsonl, frames/, frames.jsonl, summary.json, and optional contact sheet."""
    summary = summarize_ticks(description, ticks, gap=gap, frame_count=len(frames), goal=goal)
    sheet_path: Path | None = None
    with TraceWriter(out_dir) as writer:
        writer.write_meta(description, goal=goal, cameras=cameras, extra=extra)
        writer.append_ticks(ticks)
        writer.add_frames(frames)
        writer.write_summary(summary)
        if contact_sheet:
            sheet_path = writer.write_contact_sheet()
    return summary, sheet_path


@dataclass(frozen=True)
class RecordedGoal:
    goal: Goal
    out_dir: Path
    summary: TraceSummary
    contact_sheet: Path | None = None


def record_goal(
    client: RobotClient,
    submit: Callable[[], Goal],
    *,
    out_dir: Path,
    cameras: Sequence[str] = (),
    frames_n: int | None = None,
    timeout_s: float = 60.0,
    contact_sheet: bool = False,
    clock: Clock | None = None,
) -> RecordedGoal:
    """Run a goal while capturing full-rate ticks and up to N uniformly spaced camera frame sets."""
    now_clock = clock or SystemClock()
    description = client.describe()
    cam_list = resolve_cameras(description, cameras)
    start_seq = client.ticks(limit=0).latest_sequence
    event_cursor = max((event.sequence for event in client.events(after=0, follow=False)), default=0)
    t0 = now_clock.now()
    deadline = t0 + timeout_s

    captured_sets: list[list[CapturedFrame]] = []
    if cam_list:
        captured_sets.append(capture_frames(client, cam_list, t0=t0, clock=now_clock))

    goal = submit()
    planned = _planned_duration_s(goal)
    target_sets = frames_n if frames_n is not None else (2 if cam_list else 0)
    if cam_list and target_sets > 2:
        if planned is not None and planned > 0:
            interval_s = max(0.02, planned / (target_sets - 1))
        else:
            interval_s = max(0.05, min(0.5, timeout_s / max(target_sets, 1)))
    else:
        interval_s = None

    next_capture = t0 + interval_s if interval_s is not None else None
    with client.watch_goal(goal.goal_id, after=event_cursor) as done:
        while True:
            now = now_clock.now()
            remaining = deadline - now
            if remaining <= 0:
                raise WaitTimeout(
                    f"goal {goal.goal_id} is still {goal.state} after {timeout_s:g} s",
                    hint="only the wait ended; see `homunculus goal inspect`, or end it with `homunculus goal cancel`",
                )
            wait_for = min(remaining, max(0.0, next_capture - now)) if next_capture is not None else remaining
            if done.wait(timeout=wait_for):
                break
            goal = client.goal(goal.goal_id)
            if goal.state in TERMINAL_GOAL_STATES:
                break
            if cam_list and interval_s is not None and next_capture is not None:
                captured_sets.append(capture_frames(client, cam_list, t0=t0, clock=now_clock))
                next_capture = max(next_capture + interval_s, now_clock.now())

    if goal.state not in TERMINAL_GOAL_STATES:
        goal = client.goal(goal.goal_id)
    if goal.state not in TERMINAL_GOAL_STATES:
        goal = client.wait_goal(goal.goal_id, max(0.1, deadline - now_clock.now()))

    if cam_list and target_sets >= 1:
        captured_sets.append(capture_frames(client, cam_list, t0=t0, clock=now_clock))

    drained = drain_ticks(client, start_seq)
    selected_indices = subsample_indices(len(captured_sets), target_sets) if target_sets > 0 else []
    flat_frames = [frame for i in selected_indices for frame in captured_sets[i]]
    summary, sheet_path = write_trace_bundle(
        out_dir,
        description,
        drained.ticks,
        flat_frames,
        gap=drained.gap,
        cameras=cam_list,
        goal=goal,
        contact_sheet=contact_sheet,
    )
    return RecordedGoal(goal=goal, out_dir=out_dir, summary=summary, contact_sheet=sheet_path)


@dataclass(frozen=True)
class RecordedStream:
    out_dir: Path
    summary: TraceSummary
    contact_sheet: Path | None = None


def record_stream(
    client: RobotClient,
    *,
    out_dir: Path,
    cameras: Sequence[str] = (),
    every_s: float = 0.2,
    duration_s: float | None = None,
    max_frames: int | None = None,
    contact_sheet: bool = False,
    stop_event: threading.Event | None = None,
    clock: Clock | None = None,
) -> RecordedStream:
    """Continuously record full-rate ticks and periodic camera frames into a trace-v1 bundle."""
    now_clock = clock or SystemClock()
    stop = stop_event or threading.Event()
    description = client.describe()
    cam_list = resolve_cameras(description, cameras)
    cursor = client.ticks(limit=0).latest_sequence
    t0 = now_clock.now()
    end_at = t0 + duration_s if duration_s is not None else None

    all_ticks: list[Tick] = []
    gap = False
    captured_sets: list[list[CapturedFrame]] = []

    next_tick_drain = t0 + 1.0
    next_capture = t0
    try:
        while not stop.is_set():
            now = now_clock.now()
            if end_at is not None and now >= end_at:
                break
            if cam_list and now >= next_capture and (max_frames is None or len(captured_sets) < max_frames):
                captured_sets.append(capture_frames(client, cam_list, t0=t0, clock=now_clock))
                next_capture = now + every_s
                if max_frames is not None and len(captured_sets) >= max_frames and end_at is None:
                    break
            if now >= next_tick_drain:
                batch = drain_ticks(client, cursor)
                all_ticks.extend(batch.ticks)
                gap = gap or batch.gap
                cursor = batch.latest_sequence
                next_tick_drain = now + 1.0

            now = now_clock.now()
            waits = [max(0.0, next_tick_drain - now)]
            if cam_list and (max_frames is None or len(captured_sets) < max_frames):
                waits.append(max(0.0, next_capture - now))
            if end_at is not None:
                waits.append(max(0.0, end_at - now))
            wait_s = min(waits)
            if wait_s <= 0:
                if end_at is not None and now >= end_at:
                    break
                continue
            if stop.wait(timeout=wait_s):
                break
    except KeyboardInterrupt:
        # Ctrl-C ends recording cleanly so the captured trace is still flushed atomically to disk.
        pass

    final = drain_ticks(client, cursor)
    all_ticks.extend(final.ticks)
    gap = gap or final.gap

    flat_frames = [frame for frame_set in captured_sets for frame in frame_set]
    summary, sheet_path = write_trace_bundle(
        out_dir,
        description,
        all_ticks,
        flat_frames,
        gap=gap,
        cameras=cam_list,
        extra={"every_s": every_s, "duration_s": duration_s},
        contact_sheet=contact_sheet,
    )
    return RecordedStream(out_dir=out_dir, summary=summary, contact_sheet=sheet_path)


def _tick_times(ticks: Sequence[Tick]) -> list[float]:
    if not ticks:
        return []
    exec_t = [t.execution_time_s - ticks[0].execution_time_s for t in ticks]
    if exec_t[-1] > 0:
        return exec_t
    t0_ns = int(ticks[0].host_time_ns)
    return [(int(t.host_time_ns) - t0_ns) / 1e9 for t in ticks]


def _interp(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    hi = bisect.bisect_right(xs, x)
    if hi >= len(xs):
        return ys[-1]
    lo = hi - 1
    span = xs[hi] - xs[lo]
    if span <= 0:
        return ys[hi]
    return ys[lo] + (x - xs[lo]) / span * (ys[hi] - ys[lo])


@dataclass(frozen=True)
class _LoadedTrace:
    description: RobotDescription
    ticks: list[Tick]
    gap: bool


@dataclass(frozen=True)
class _JointSeries:
    times: list[float]
    values: list[float]
    peak_error: float | None


def _load_trace(path: Path) -> _LoadedTrace:
    meta_path = path / "meta.json"
    ticks_path = path / "ticks.jsonl"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ClientError(f"{path} is not a trace directory: missing meta.json") from None
    except ValueError as error:
        raise ClientError(f"{meta_path} is not valid JSON: {error}") from None
    try:
        description = RobotDescription.model_validate(meta["robot"])
    except (KeyError, ValidationError) as error:
        raise ClientError(f"{meta_path} does not hold a valid trace-v1 robot description: {error}") from None
    gap = False
    summary_path = path / "summary.json"
    if summary_path.is_file():
        with contextlib.suppress(ValueError, OSError):
            gap = bool(json.loads(summary_path.read_text(encoding="utf-8")).get("tick_gap", False))
    try:
        raw_lines = ticks_path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        raise ClientError(f"{path} is not a trace directory: missing ticks.jsonl") from None
    ticks: list[Tick] = []
    for lineno, line in enumerate(raw_lines, start=1):
        if not line.strip():
            continue
        try:
            ticks.append(Tick.model_validate_json(line))
        except ValidationError as error:
            raise ClientError(f"{ticks_path}:{lineno}: invalid tick record: {error}") from None
    return _LoadedTrace(description, ticks, gap)


def _joint_series(ticks: Sequence[Tick], times: Sequence[float], rid: str, jname: str) -> _JointSeries:
    ts: list[float] = []
    qs: list[float] = []
    peak_err: float | None = None
    for tick, t in zip(ticks, times, strict=True):
        sample = tick.samples.get(rid)
        if sample is None or not sample.valid:
            continue
        pos = sample.values.get("positions")
        if not isinstance(pos, Mapping) or jname not in pos:
            continue
        q = float(pos[jname])
        ts.append(t)
        qs.append(q)
        ref = tick.holding.get(rid)
        if isinstance(ref, Mapping) and jname in ref:
            err = abs(q - float(ref[jname]))
            peak_err = err if peak_err is None else max(peak_err, err)
    return _JointSeries(ts, qs, peak_err)


def diff_traces(trace_a: Path, trace_b: Path) -> TraceDiff:
    """Compare two trace-v1 bundles over their common resources, joints, and elapsed time window."""
    loaded_a = _load_trace(trace_a)
    loaded_b = _load_trace(trace_b)
    times_a = _tick_times(loaded_a.ticks)
    times_b = _tick_times(loaded_b.ticks)
    dur_a = times_a[-1] if len(times_a) >= 2 else 0.0
    dur_b = times_b[-1] if len(times_b) >= 2 else 0.0
    overlap = min(dur_a, dur_b)

    res_a = {r.id: r.joints for r in loaded_a.description.resources}
    res_b = {r.id: r.joints for r in loaded_b.description.resources}
    joints_diff: dict[str, dict[str, JointDiff]] = {}

    for rid in res_a:
        if rid not in res_b:
            continue
        common_joints = [j for j in res_a[rid] if j in res_b[rid]]
        per_joint: dict[str, JointDiff] = {}
        for jname in common_joints:
            series_a = _joint_series(loaded_a.ticks, times_a, rid, jname)
            series_b = _joint_series(loaded_b.ticks, times_b, rid, jname)
            if not series_a.times or not series_b.times:
                continue
            deltas = [
                _interp(series_b.times, series_b.values, t) - q
                for t, q in zip(series_a.times, series_a.values, strict=True)
                if t <= overlap + 1e-9
            ]
            if not deltas:
                continue
            rmse = math.sqrt(sum(d * d for d in deltas) / len(deltas))
            per_joint[jname] = JointDiff(
                samples=len(deltas),
                rmse=rmse,
                peak_delta=max(abs(d) for d in deltas),
                mean_bias=sum(deltas) / len(deltas),
                final_delta=series_b.values[-1] - series_a.values[-1],
                peak_tracking_error_a=series_a.peak_error,
                peak_tracking_error_b=series_b.peak_error,
            )
        if per_joint:
            joints_diff[rid] = per_joint

    return TraceDiff(
        trace_a=str(trace_a),
        trace_b=str(trace_b),
        robot_a=loaded_a.description.robot_id,
        robot_b=loaded_b.description.robot_id,
        physics_a=loaded_a.description.backend.physics,
        physics_b=loaded_b.description.backend.physics,
        duration_a_s=dur_a,
        duration_b_s=dur_b,
        overlap_s=overlap,
        tick_count_a=len(loaded_a.ticks),
        tick_count_b=len(loaded_b.ticks),
        gap_a=loaded_a.gap,
        gap_b=loaded_b.gap,
        joints=joints_diff,
    )
