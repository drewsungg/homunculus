"""Tests for Tick retention, GET /ticks, trace-v1 capture, contact sheets, and trace diffing."""

from __future__ import annotations

import io
import itertools
import json
import math
from collections.abc import Iterator
from pathlib import Path

import pytest
from conftest import CLIENT, OPERATOR, ManualClock, serving
from PIL import Image

from homunculus.backends.fake import FakeBackend
from homunculus.cli import main as cli_main
from homunculus.client import RobotClient, TargetStore
from homunculus.journal import Journal
from homunculus.models import (
    CameraImage,
    FrameTransform,
    Pose,
    SensorInfo,
    ServiceLimits,
    Tick,
)
from homunculus.runtime import BackendFacts, Clock, Feedback, Frame, Runtime, SystemClock
from homunculus.server import Service
from homunculus.trace import (
    TraceWriter,
    diff_traces,
    drain_ticks,
    render_contact_sheet,
    subsample_indices,
)


class CameraArm(FakeBackend):
    """Fake arm with a tiny synthetic JPEG camera for fast trace and contact-sheet tests."""

    def __init__(self, clock: Clock) -> None:
        super().__init__("arm", clock)
        self._frame_counter = itertools.count(1)

    def describe(self) -> BackendFacts:
        facts = super().describe()
        facts.sensors = [
            *facts.sensors,
            SensorInfo(id="wrist_cam", kind="camera", provenance="fake", description="synthetic rgb", video_fps=30.0),
        ]
        return facts

    def advance(self) -> Feedback:
        fb = super().advance()
        fb.transforms = [
            FrameTransform(
                parent="world",
                child="arm_base",
                position_m=[0.0, 0.0, 0.0],
                orientation_xyzw=[0.0, 0.0, 0.0, 1.0],
                calibration="sim_exact",
            )
        ]
        return fb

    def capture(self, sensor: str) -> list[Frame]:
        idx = next(self._frame_counter)
        buf = io.BytesIO()
        color = ((idx * 47) % 255, (idx * 89) % 255, (idx * 131) % 255)
        with Image.new("RGB", (64, 48), color=color) as img:
            img.save(buf, format="JPEG", quality=85)
        image = CameraImage(
            kind="rgb",
            media_type="image/jpeg",
            width=64,
            height=48,
            clock_id="fake_execution",
            clock_epoch=self._world_id(),
            capture_time_ns=str(round(self._time * 1e9)),
            focal_px=[50.0, 50.0],
            principal_px=[32.0, 24.0],
            camera_pose=Pose(frame_id="world", position_m=[0.0, 0.0, 0.5], orientation_xyzw=[0.0, 0.0, 0.0, 1.0]),
        )
        return [Frame(image=image, data=buf.getvalue())]


@pytest.fixture
def live_camera_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    home = tmp_path / "home"
    monkeypatch.setenv("HOMUNCULUS_HOME", str(home))
    with (
        Journal(tmp_path / "journal.sqlite", "boot-trace-2") as journal,
        CameraArm(SystemClock()) as backend,
    ):
        runtime = Runtime("cam-arm", backend, journal, boot_id="boot-trace-2")
        service = Service(
            {"cam-arm": runtime},
            {"client-token": CLIENT, "operator-token": OPERATOR},
            "boot-trace-2",
            ServiceLimits(),
        )
        with serving(service) as url:
            store = TargetStore()
            store.connect(url, "client-token", "operator-token")
            store.save()
            yield url


def test_tick_ring_retention_pagination_and_gap_detection(tmp_path: Path) -> None:
    clock = ManualClock()
    limits = ServiceLimits(tick_retention=5)
    with (
        Journal(tmp_path / "journal.sqlite", "boot-ring") as journal,
        CameraArm(clock) as backend,
    ):
        runtime = Runtime("cam-arm", backend, journal, boot_id="boot-ring", clock=clock, limits=limits)
        assert runtime.ticks(after=0, limit=10).ticks == []
        assert runtime.ticks(after=0, limit=0).latest_sequence == 0

        for _ in range(8):
            clock.t += 0.02
            runtime.tick()

        # Latest cursor probe does not claim a gap and returns O(1) empty list.
        head = runtime.ticks(after=0, limit=0)
        assert head.ticks == []
        assert head.gap is False
        assert head.latest_sequence == 8

        # Retained window is sequences 4..8, so cursor 0 or 2 reports gap=True.
        wrapped = runtime.ticks(after=1, limit=10)
        assert wrapped.gap is True
        assert [t.sequence for t in wrapped.ticks] == [4, 5, 6, 7, 8]
        assert wrapped.ticks[0].transforms[0].child == "arm_base"

        # Reading from cursor 3 (just before oldest=4) has no gap.
        exact = runtime.ticks(after=3, limit=2)
        assert exact.gap is False
        assert [t.sequence for t in exact.ticks] == [4, 5]

        # Reading with a cursor ahead of latest_sequence (earlier boot) reports gap=True and resets.
        stale = runtime.ticks(after=99, limit=10)
        assert stale.gap is True
        assert [t.sequence for t in stale.ticks] == [4, 5, 6, 7, 8]


@pytest.mark.parametrize(
    ("total", "target", "expected"),
    [
        (10, 5, [0, 2, 4, 7, 9]),
        (5, 5, [0, 1, 2, 3, 4]),
        (3, 5, [0, 1, 2]),
        (5, 2, [0, 4]),
        (5, 1, [4]),
        (0, 5, []),
    ],
)
def test_subsample_indices_preserves_endpoints(total: int, target: int, expected: list[int]) -> None:
    got = subsample_indices(total, target)
    assert got == expected
    if total >= 2 and target >= 2:
        assert got[0] == 0 and got[-1] == total - 1


def test_trace_writer_is_atomic_and_cleans_up_on_error(tmp_path: Path) -> None:
    bad_dir = tmp_path / "aborted"
    with pytest.raises(RuntimeError, match="boom"), TraceWriter(bad_dir):
        raise RuntimeError("boom")
    assert not (bad_dir / "ticks.jsonl").exists()
    assert not (bad_dir / "frames.jsonl").exists()
    assert list(bad_dir.glob(".*.tmp")) == []


def test_goal_record_captures_exact_frames_ticks_and_contact_sheet(
    live_camera_service: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli_main(["session", "open"]) == 0
    capsys.readouterr()

    # 1. Fixed-duration joint trajectory with --frames 4 and --contact-sheet
    traj_dir = tmp_path / "traj_trace"
    rc = cli_main(
        [
            "--json",
            "goal",
            "joints",
            "joint1=0.2",
            "--duration",
            "0.5",
            "--wait",
            "--frames",
            "4",
            "--camera",
            "all",
            "--contact-sheet",
            "--save",
            str(traj_dir),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["state"] == "succeeded"
    assert payload["trace"]["summary"]["tick_count"] > 10
    assert payload["trace"]["summary"]["frame_count"] == 4
    assert (traj_dir / "meta.json").is_file()
    assert (traj_dir / "summary.json").is_file()
    assert (traj_dir / "ticks.jsonl").is_file()
    assert (traj_dir / "contact_sheet.jpg").is_file()
    frame_lines = (traj_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(frame_lines) == 4
    frame_records = [json.loads(line) for line in frame_lines]
    tick_seqs = [
        Tick.model_validate_json(line).sequence
        for line in (traj_dir / "ticks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert frame_records[0]["tick_sequence"] <= tick_seqs[0]
    assert frame_records[0]["tick_sequence"] <= frame_records[-1]["tick_sequence"] <= tick_seqs[-1]

    # 2. Variable-duration gripper goal with --frames 3
    grip_dir = tmp_path / "grip_trace"
    rc = cli_main(
        [
            "--json",
            "goal",
            "gripper",
            "0.02",
            "--wait",
            "--frames",
            "3",
            "--camera",
            "wrist_cam",
            "--save",
            str(grip_dir),
        ]
    )
    assert rc == 0
    grip_payload = json.loads(capsys.readouterr().out)
    assert grip_payload["state"] == "succeeded"
    assert grip_payload["trace"]["summary"]["frame_count"] == 3
    assert len((grip_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()) == 3

    # Verify RobotClient.ticks + drain_ticks pagination works over HTTP.
    with RobotClient(TargetStore().get()) as client:
        drained = drain_ticks(client, 0, page_size=5)
        assert not drained.gap
        assert len(drained.ticks) == drained.latest_sequence > 20
        assert [t.sequence for t in drained.ticks] == list(range(1, drained.latest_sequence + 1))


def test_record_and_observe_follow_cli(
    live_camera_service: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rec_dir = tmp_path / "rec"
    rc = cli_main(
        [
            "--json",
            "record",
            "--camera",
            "all",
            "--every",
            "0.04",
            "--max-frames",
            "3",
            "--contact-sheet",
            "--out",
            str(rec_dir),
        ]
    )
    assert rc == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["summary"]["frame_count"] == 3
    assert (rec_dir / "contact_sheet.jpg").is_file()

    snap_dir = tmp_path / "snaps"
    rc = cli_main(
        [
            "--json",
            "observe",
            "--follow",
            "--every",
            "0.02",
            "--count",
            "3",
            "--camera",
            "wrist_cam",
            "--save",
            str(snap_dir),
        ]
    )
    assert rc == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 3
    assert len(list(snap_dir.glob("*.jpg"))) == 3


def test_diff_traces_computes_exact_rmse_and_bias(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clock = ManualClock()
    with (
        Journal(tmp_path / "j.sqlite", "boot-diff") as journal,
        CameraArm(clock) as backend,
    ):
        runtime = Runtime("cam-arm", backend, journal, boot_id="boot-diff", clock=clock)
        desc = runtime.describe()
        clock.t += 0.02
        runtime.tick()
        base_tick = runtime.ticks(after=0, limit=10).ticks[0]

    def build_trace(directory: Path, offset_joint1: float) -> None:
        ticks: list[Tick] = []
        for idx in range(11):
            t_s = idx * 0.1
            sample = base_tick.samples["arm"].model_copy(deep=True)
            sample.values["positions"]["joint1"] = 0.5 * t_s + offset_joint1
            ticks.append(
                Tick(
                    sequence=idx + 1,
                    context_id=base_tick.context_id,
                    execution_time_s=t_s,
                    host_time_ns=str(round(t_s * 1e9)),
                    samples={"arm": sample},
                    holding={"arm": {"joint1": 0.5 * t_s}},
                )
            )
        with TraceWriter(directory) as writer:
            writer.write_meta(desc)
            writer.append_ticks(ticks)

    dir_a = tmp_path / "trace_a"
    dir_b = tmp_path / "trace_b"
    build_trace(dir_a, 0.0)
    build_trace(dir_b, 0.05)

    diff = diff_traces(dir_a, dir_b)
    j1 = diff.joints["arm"]["joint1"]
    assert math.isclose(j1.rmse, 0.05, abs_tol=1e-9)
    assert math.isclose(j1.peak_delta, 0.05, abs_tol=1e-9)
    assert math.isclose(j1.mean_bias, 0.05, abs_tol=1e-9)
    assert math.isclose(j1.final_delta, 0.05, abs_tol=1e-9)
    assert math.isclose(j1.peak_tracking_error_a or 0.0, 0.0, abs_tol=1e-9)
    assert math.isclose(j1.peak_tracking_error_b or 0.0, 0.05, abs_tol=1e-9)

    assert cli_main(["--json", "diff", str(dir_a), str(dir_b)]) == 0
    cli_diff = json.loads(capsys.readouterr().out)
    assert math.isclose(cli_diff["joints"]["arm"]["joint1"]["rmse"], 0.05, abs_tol=1e-9)


def test_render_contact_sheet_subsamples_and_wraps_long_recordings(tmp_path: Path) -> None:
    """Long multi-minute recordings auto-subsample to <=24 tiles in a grid instead of blowing JPEG width limits."""
    frames: list[tuple[Path, str]] = []
    for i in range(40):
        p = tmp_path / f"f{i:03d}.jpg"
        with Image.new("RGB", (64, 48), color=(i * 6 % 255, 80, 120)) as img:
            img.save(p, format="JPEG")
        frames.append((p, f"#{i}"))
    out = render_contact_sheet(frames, tmp_path / "sheet.jpg", max_tiles=12, max_cols=4)
    assert out.is_file()
    with Image.open(out) as sheet:
        # 12 tiles in 4 columns x 3 rows: width = 4 * 64 = 256, height = 3 * (48 + 26) = 222
        assert sheet.size == (256, 222)
