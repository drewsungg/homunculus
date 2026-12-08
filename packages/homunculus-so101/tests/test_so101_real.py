"""Tests for refactored SO101RealBackend (Slice 4) and paired MuJoCo so101 vs. so101-real diff."""

from __future__ import annotations

import io
import math
import struct
import threading
from collections.abc import Sequence
from pathlib import Path

import pytest
from conftest import CLIENT, OPERATOR, ManualClock, serving
from homunculus_so101 import backend as so101_real
from homunculus_so101.backend import (
    _ALL_SERVOS,
    _RAD_PER_TICK,
    _REG_GOAL_POSITION,
    _REG_PRESENT_POSITION,
    _REG_TORQUE_ENABLE,
    _REG_TORQUE_LIMIT,
    SO101RealBackend,
    _rad_to_ticks,
    _ticks_to_rad,
)
from PIL import Image

from homunculus import rigs
from homunculus.backends._camera import CameraSet
from homunculus.backends.mujoco import MujocoBackend
from homunculus.cameras import CameraRig, CameraSpec, camera_rig_from_calibration, load_camera_rig, save_camera_rig
from homunculus.cli import main as cli_main
from homunculus.client import TargetStore
from homunculus.grasp import GripperGraspGoal
from homunculus.journal import Journal
from homunculus.models import (
    CameraCalibration,
    GoalSubmit,
    ManagementRequest,
    RobotCalibration,
    ServiceLimits,
    SessionOpen,
    ToolPoseGoal,
)
from homunculus.runtime import Clock, Runtime, StartupError, SystemClock
from homunculus.server import Service
from homunculus.smooth import JointSmoothGoal
from homunculus.trace import diff_traces


def _encode_sign_mag(value: int, sign_bit: int) -> int:
    mag = min((1 << sign_bit) - 1, abs(value))
    return mag | ((1 << sign_bit) if value < 0 else 0)


class FakeSTS3215Bus:
    """In-memory STS3215 register model with optional droop, object contact, and missing-servo faults."""

    def __init__(
        self,
        *,
        port: str = "/dev/cu.usbmodemFAKE",
        initial_rad: dict[str, float] | None = None,
        droop_rad: dict[str, float] | None = None,
        gripper_object_rad: float | None = None,
        missing_ids: set[int] | None = None,
    ) -> None:
        self.port = port
        self.missing_ids = set(missing_ids or ())
        self.droop_rad = dict(droop_rad or {})
        self.gripper_object_rad = gripper_object_rad
        self.torque_enabled: dict[int, bool] = {s.id: False for s in _ALL_SERVOS}
        self.torque_limit: dict[int, int] = {s.id: 500 for s in _ALL_SERVOS}
        self.goal_rad: dict[int, float] = {}
        self.pos_rad: dict[int, float] = {}
        self.vel_rad_s: dict[int, float] = {s.id: 0.0 for s in _ALL_SERVOS}
        self._id_to_name = {s.id: s.name for s in _ALL_SERVOS}
        init = initial_rad or {
            "shoulder_pan": 0.0,
            "shoulder_lift": -1.309,
            "elbow_flex": 0.845,
            "wrist_flex": 1.244,
            "wrist_roll": -1.58,
            "gripper": 1.2,
        }
        for s in _ALL_SERVOS:
            q = init.get(s.name, 0.0)
            self.pos_rad[s.id] = q
            self.goal_rad[s.id] = q
        self.disable_torque_calls = 0
        self.goal_writes = 0
        self.fail_disable_torque = False
        self.fail_reads = False

    def ping(self, servo_id: int, timeout_s: float = 0.025) -> bool:
        return servo_id not in self.missing_ids

    def read_regs(self, servo_id: int, addr: int, count: int, timeout_s: float = 0.02) -> bytes | None:
        if self.fail_reads or servo_id in self.missing_ids or addr != _REG_PRESENT_POSITION or count != 8:
            return None
        pos_ticks = _rad_to_ticks(self.pos_rad[servo_id])
        spd_ticks = round(self.vel_rad_s[servo_id] / _RAD_PER_TICK)
        self.vel_rad_s[servo_id] = 0.0
        err = self.goal_rad[servo_id] - self.pos_rad[servo_id]
        load_tenth_pct = round(max(-1000.0, min(1000.0, err * 300.0))) if self.torque_enabled[servo_id] else 0
        return struct.pack(
            "<HHHBB",
            pos_ticks,
            _encode_sign_mag(spd_ticks, 15),
            _encode_sign_mag(load_tenth_pct, 10),
            124,  # 12.4 V
            28,  # 28 C
        )

    def sync_write(self, addr: int, items: Sequence[tuple[int, bytes]]) -> None:
        if addr == _REG_TORQUE_ENABLE:
            if self.fail_disable_torque and any(not bool(data[0]) for _, data in items):
                raise OSError("simulated USB unplug during shutdown")
            for sid, data in items:
                enabled = bool(data[0])
                if not enabled:
                    self.disable_torque_calls += 1
                self.torque_enabled[sid] = enabled
        elif addr == _REG_TORQUE_LIMIT:
            for sid, data in items:
                (self.torque_limit[sid],) = struct.unpack("<H", data)
        elif addr == _REG_GOAL_POSITION:
            self.goal_writes += 1
            for sid, data in items:
                (ticks,) = struct.unpack("<H", data)
                target = _ticks_to_rad(ticks)
                self.goal_rad[sid] = target
                if self.torque_enabled[sid]:
                    name = self._id_to_name[sid]
                    eff = target + self.droop_rad.get(name, 0.0)
                    if sid == 6 and self.gripper_object_rad is not None:
                        eff = max(eff, self.gripper_object_rad)
                    prev = self.pos_rad[sid]
                    self.pos_rad[sid] = eff
                    self.vel_rad_s[sid] = (eff - prev) / 0.02


class FakeCamera:
    def __init__(self, clock: Clock, device: str = "USB2.0_CAM1") -> None:
        self.device = device
        self.width = 64
        self.height = 48
        self._clock = clock
        buf = io.BytesIO()
        with Image.new("RGB", (64, 48), color=(40, 120, 200)) as img:
            img.save(buf, format="JPEG")
        self._jpeg = buf.getvalue()

    def latest(self, timeout_s: float = 3.0) -> tuple[bytes, float]:
        return self._jpeg, self._clock.now()


def test_missing_servo_fails_startup_cleanly() -> None:
    clock = ManualClock()
    bus = FakeSTS3215Bus(missing_ids={4})
    with pytest.raises(StartupError, match=r"4 \(wrist_flex\)"):
        SO101RealBackend(clock, bus=bus)


def test_runtime_owns_verdict_droop_fails_early_and_gripper_keeps_preload(tmp_path: Path) -> None:
    clock = ManualClock()
    # Gripper holds an object at 0.30 rad; elbow_flex droops by +0.12 rad (> 0.08 rad goal_tolerance).
    bus = FakeSTS3215Bus(droop_rad={"elbow_flex": 0.12}, gripper_object_rad=0.30)
    uncal_rig = CameraRig(cameras={"wrist_cam": CameraSpec(role="robot", calibration="uncalibrated")})
    with (
        Journal(tmp_path / "j.sqlite", "boot-real") as journal,
        SO101RealBackend(clock, bus=bus) as backend,
        CameraSet(
            camera_layers=[uncal_rig],
            clock=clock,
            clock_id="so101_host",
            world_id="w0",
            started_host=clock.now(),
            injected_sources={"wrist_cam": FakeCamera(clock)},
        ) as cam_set,
    ):
        assert backend.reports_goal_samples is False
        runtime = Runtime("so101-real", backend, journal, boot_id="boot-real", clock=clock, cameras=cam_set)
        ctx = runtime.describe().context_id
        ses = runtime.open_session(CLIENT, SessionOpen(request_id="s1", context_id=ctx)).session_id

        # Uncalibrated camera honestly reports calibration="uncalibrated" with None intrinsics/pose.
        obs = runtime.observe(["wrist_cam"])
        assert obs.images[0].calibration == "uncalibrated"
        assert obs.images[0].focal_px is None and obs.images[0].camera_pose is None
        assert any(tf.child == "gripperframe" and tf.calibration == "nominal" for tf in obs.transforms)
        assert not any(tf.child == "wrist_cam" for tf in obs.transforms)

        # 1. Grasp object on gripper resource: succeeds and keeps squeezing preload!
        grasp = runtime.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="g-grasp",
                session_id=ses,
                context_id=ctx,
                action=GripperGraspGoal(
                    profile="gripper.grasp/1", target="gripper", min_width_m=0.01, max_width_m=0.05
                ),
            ),
        )
        for _ in range(120):
            clock.t += 0.02
            runtime.tick()
            journal.flush()
            if runtime.goal(grasp.goal_id).state in ("succeeded", "failed", "cancelled"):
                break
        done_grasp = runtime.goal(grasp.goal_id)
        assert done_grasp.state == "succeeded"
        assert done_grasp.result is not None
        assert 0.01 < done_grasp.result.measurements["width_m"] < 0.05
        # Crucial regression check: gripper goal_rad stays BELOW object_rad (squeezing preload preserved!).
        assert bus.goal_rad[6] < 0.0 < bus.pos_rad[6]

        # 2. Move arm with elbow_flex drooping 0.12 rad -> fails EARLY with settled_outside_tolerance (not 30s!)
        #    AND failing/stopping the arm NEVER releases the gripper's clamping preload!
        t_start = clock.t
        arm_goal = runtime.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="g-arm",
                session_id=ses,
                context_id=ctx,
                action=JointSmoothGoal(profile="joints.smooth/1", target="arm", positions={"elbow_flex": 0.4}),
            ),
        )
        for _ in range(300):
            clock.t += 0.02
            runtime.tick()
            journal.flush()
            if runtime.goal(arm_goal.goal_id).state in ("succeeded", "failed", "cancelled"):
                break
        elapsed = clock.t - t_start
        done_arm = runtime.goal(arm_goal.goal_id)
        assert done_arm.state == "failed"
        assert done_arm.result is not None
        assert done_arm.result.reason == "settled_outside_tolerance"
        assert math.isclose(done_arm.result.measurements["final_error"]["elbow_flex"], 0.12, abs_tol=0.01)
        assert elapsed < 6.0  # failed in ~duration + 2.0 s, NOT 30 s!
        # Gripper STILL holding its squeezing preload!
        assert bus.goal_rad[6] < 0.0

        # 3. Live torque.off / torque.on keeps context and session intact.
        op = runtime.manage(OPERATOR, ManagementRequest(request_id="m1", context_id=ctx, operation="torque.off"))
        clock.t += 0.02
        runtime.tick()
        assert runtime.operation(op.operation_id).state == "succeeded"
        assert runtime.operation(op.operation_id).new_context_id is None
        assert runtime.describe().context_id == ctx
        assert runtime.describe().session.held is True
        assert all(not enabled for enabled in bus.torque_enabled.values())

    # ExitStack teardown leaves torque disabled cleanly.
    assert bus.disable_torque_calls >= 6


def test_calibrated_so101_real_publishes_camera_pose_and_calibration_sha(tmp_path: Path) -> None:
    clock = ManualClock()
    cal = RobotCalibration(
        joint_min_override={"shoulder_lift": -1.98},
        cameras={
            "wrist_cam": CameraCalibration(
                parent_frame="wrist",
                focal_px=[510.0, 510.0],
                principal_px=[32.0, 24.0],
                position_m=[0.0, 0.02, 0.03],
                orientation_xyzw=[0.0, 0.0, 0.0, 1.0],
                reprojection_error_px=0.5,
            )
        },
    )
    cal_path = tmp_path / "so101-real.json"
    cal_path.write_text(cal.model_dump_json(), encoding="utf-8")

    bus = FakeSTS3215Bus()
    with (
        Journal(tmp_path / "j.sqlite", "boot-cal") as journal,
        SO101RealBackend(clock, bus=bus, calibration_path=cal_path) as backend,
        CameraSet(
            camera_layers=[camera_rig_from_calibration(cal)],
            clock=clock,
            clock_id="so101_host",
            world_id="w0",
            started_host=clock.now(),
            injected_sources={"wrist_cam": FakeCamera(clock)},
        ) as cam_set,
    ):
        runtime = Runtime("so101-real", backend, journal, boot_id="boot-cal", clock=clock, cameras=cam_set)
        desc = runtime.describe()
        assert "calibration_sha256" in desc.revisions
        obs = runtime.observe(["wrist_cam"])
        img = obs.images[0]
        assert img.calibration == "calibrated"
        assert img.focal_px == [510.0, 510.0]
        assert img.camera_pose is not None and img.camera_pose.frame_id == "world"
        assert any(tf.child == "wrist_cam" and tf.calibration == "calibrated" for tf in obs.transforms)


def test_paired_sim_vs_real_identical_cli_trajectory_and_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run one identical homunculus CLI goal on MuJoCo so101 and so101-real, then diff the trace-v1 bundles."""
    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path / "home"))
    bus = FakeSTS3215Bus(droop_rad={"elbow_flex": 0.035})
    with (
        Journal(tmp_path / "sim.sqlite", "boot-sim") as sim_journal,
        Journal(tmp_path / "real.sqlite", "boot-real") as real_journal,
        MujocoBackend(SystemClock(), rigs.find("so101"), smooth=True) as sim_backend,
        SO101RealBackend(SystemClock(), bus=bus) as real_backend,
    ):
        sim_rt = Runtime("so101", sim_backend, sim_journal, boot_id="boot-sim")
        real_rt = Runtime("so101-real", real_backend, real_journal, boot_id="boot-real")
        service = Service(
            {"so101": sim_rt, "so101-real": real_rt},
            {"client-token": CLIENT, "operator-token": OPERATOR},
            "boot-pair",
            ServiceLimits(),
        )
        with serving(service) as url:
            store = TargetStore()
            store.connect(url, "client-token", "operator-token")
            store.save()

            sim_trace = tmp_path / "trace_sim"
            real_trace = tmp_path / "trace_real"
            for target_name, out_dir in (("so101", sim_trace), ("so101-real", real_trace)):
                assert cli_main(["-t", target_name, "session", "open"]) == 0
                rc = cli_main(
                    [
                        "-t",
                        target_name,
                        "--json",
                        "goal",
                        "joints",
                        "shoulder_pan=0.3",
                        "elbow_flex=0.5",
                        "--duration",
                        "0.8",
                        "--wait",
                        "--save",
                        str(out_dir),
                    ]
                )
                assert rc == 0
                capsys.readouterr()

            # Compare sim vs real traces via `homunculus diff`!
            scorecard = diff_traces(sim_trace, real_trace)
            assert scorecard.physics_a == "simulated"
            assert scorecard.physics_b == "real"
            assert "arm" in scorecard.joints
            assert scorecard.joints["arm"]["elbow_flex"].final_delta == pytest.approx(0.035, abs=0.025)
            assert scorecard.joints["arm"]["shoulder_pan"].rmse < 0.05

            assert cli_main(["diff", str(sim_trace), str(real_trace)]) == 0
            text = capsys.readouterr().out
            assert "so101 (simulated) vs so101-real (real)" in text
            assert "elbow_flex" in text


def test_so101_real_tool_pose_delta_and_idle_serial_silence(tmp_path: Path) -> None:
    """tool.pose.linear/1 moves gripperframe via 5-DOF IK, preserves gripper preload, and stops writing once settled."""
    clock = ManualClock()
    bus = FakeSTS3215Bus(gripper_object_rad=0.45)
    with (
        Journal(tmp_path / "j.sqlite", "boot-pose") as journal,
        SO101RealBackend(clock, bus=bus) as backend,
    ):
        runtime = Runtime("so101-real", backend, journal, boot_id="boot-pose", clock=clock)
        ctx = runtime.describe().context_id
        ses = runtime.open_session(CLIENT, SessionOpen(request_id="s1", context_id=ctx)).session_id

        # Grasp first so servo 6 holds squeeze preload.
        grasp = runtime.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="g-grasp",
                session_id=ses,
                context_id=ctx,
                action=GripperGraspGoal(profile="gripper.grasp/1", target="gripper"),
            ),
        )
        for _ in range(150):
            clock.t += 0.02
            runtime.tick()
            journal.flush()
            if runtime.goal(grasp.goal_id).state in ("succeeded", "failed"):
                break
        assert runtime.goal(grasp.goal_id).state == "succeeded"
        squeeze_ref = bus.goal_rad[6]
        assert squeeze_ref < 0.0

        # Read starting gripperframe tool pose and command an in-plane +3 cm Z lift.
        obs0 = runtime.observe()
        tool0 = obs0.samples["arm"].values["tool"]
        target_pos = [tool0["position_m"][0], tool0["position_m"][1], tool0["position_m"][2] + 0.03]
        pose_goal = runtime.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="g-pose",
                session_id=ses,
                context_id=ctx,
                action=ToolPoseGoal(
                    profile="tool.pose.linear/1",
                    target="arm",
                    frame_id="world",
                    position_m=target_pos,
                    orientation_xyzw=tool0["orientation_xyzw"],
                    speed_m_s=0.10,
                    position_tolerance_m=0.015,
                    orientation_tolerance_rad=0.35,
                ),
            ),
        )
        for _ in range(250):
            clock.t += 0.02
            runtime.tick()
            journal.flush()
            if runtime.goal(pose_goal.goal_id).state in ("succeeded", "failed"):
                break
        done_pose = runtime.goal(pose_goal.goal_id)
        assert done_pose.state == "succeeded"
        assert math.dist(runtime.observe().samples["arm"].values["tool"]["position_m"], target_pos) < 0.015
        # Gripper preload was NEVER altered during the arm IK move.
        assert bus.goal_rad[6] == pytest.approx(squeeze_ref, abs=1e-6)

        # Once settled, idle ticks must NOT keep writing Goal_Position over serial.
        writes_after_done = bus.goal_writes
        for _ in range(10):
            clock.t += 0.02
            runtime.tick()
        assert bus.goal_writes == writes_after_done


def test_so101_real_teardown_survives_torque_off_oserror(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """ExitStack teardown catches OSError on torque-off cleanly without crashing shutdown."""
    clock = ManualClock()
    bus = FakeSTS3215Bus()
    with (
        caplog.at_level("WARNING"),
        SO101RealBackend(clock, bus=bus) as backend,
    ):
        backend.manage("torque.on", {})
        assert bus.torque_enabled[1] is True
        bus.fail_disable_torque = True
    assert "failed to disable SO-101 torque during shutdown" in caplog.text


def test_so101_real_refuses_out_of_range_safety_args() -> None:
    """robots() rejects out-of-range torque_limit and max_speed_ticks instead of silently clamping."""
    with pytest.raises(StartupError, match="torque_limit=50 is out of range"):
        so101_real.robots(port="/dev/cu.usbmodemFAKE", torque_limit="50")
    with pytest.raises(StartupError, match="max_speed_ticks=9999 is out of range"):
        so101_real.robots(port="/dev/cu.usbmodemFAKE", max_speed_ticks="9999")
    with pytest.raises(StartupError, match="must be an integer"):
        so101_real.robots(port="/dev/cu.usbmodemFAKE", torque_limit="fast")


def test_so101_real_failed_read_suppresses_open_loop_writes_and_capture_is_thread_safe(tmp_path: Path) -> None:
    """Failed bus reads never write Goal_Position open-loop, and concurrent observe()+tick() never race."""
    clock = ManualClock()
    cal = RobotCalibration(
        cameras={
            "wrist_cam": CameraCalibration(
                parent_frame="wrist",
                focal_px=[510.0, 510.0],
                principal_px=[32.0, 24.0],
                position_m=[0.0, 0.02, 0.03],
                orientation_xyzw=[0.0, 0.0, 0.0, 1.0],
            )
        }
    )

    bus = FakeSTS3215Bus()
    with (
        Journal(tmp_path / "j.sqlite", "boot-safe") as journal,
        SO101RealBackend(clock, bus=bus) as backend,
        CameraSet(
            camera_layers=[camera_rig_from_calibration(cal)],
            clock=clock,
            clock_id="so101_host",
            world_id="w0",
            started_host=clock.now(),
            injected_sources={"wrist_cam": FakeCamera(clock)},
        ) as cam_set,
    ):
        runtime = Runtime("so101-real", backend, journal, boot_id="boot-safe", clock=clock, cameras=cam_set)
        ctx = runtime.describe().context_id
        ses = runtime.open_session(CLIENT, SessionOpen(request_id="s1", context_id=ctx)).session_id

        goal = runtime.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="g-move",
                session_id=ses,
                context_id=ctx,
                action=JointSmoothGoal(profile="joints.smooth/1", target="arm", positions={"shoulder_pan": 0.4}),
            ),
        )
        for _ in range(5):
            clock.t += 0.02
            runtime.tick()
            journal.flush()
            if runtime.goal(goal.goal_id).state == "executing":
                break
        assert runtime.goal(goal.goal_id).state == "executing"
        writes_before_fault = bus.goal_writes
        bus.fail_reads = True
        clock.t += 0.02
        fb = backend.advance()
        assert fb.samples["arm"].valid is False
        assert bus.goal_writes == writes_before_fault

        # Restore reads and hammer observe(["wrist_cam"]) from a worker thread while tick() runs on the main thread.
        bus.fail_reads = False
        errors: list[BaseException] = []
        stop = threading.Event()

        def capture_worker() -> None:
            try:
                while not stop.is_set():
                    obs = runtime.observe(["wrist_cam"])
                    assert obs.images[0].camera_pose is not None
                    assert obs.images[0].camera_pose.frame_id == "world"
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=capture_worker)
        thread.start()
        try:
            for _ in range(40):
                clock.t += 0.02
                runtime.tick()
        finally:
            stop.set()
            thread.join(timeout=5.0)
        assert not errors
        assert runtime.goal(goal.goal_id) is not None
        assert backend.describe().stop_requires_session is False


def test_so101_plugin_rig_passes_check_and_has_smooth_enabled_by_default(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    from homunculus.backends.mujoco import check

    rig_folder = Path(so101_real.__file__).parent / "rigs" / "so101"
    rig = rigs.load(rig_folder)
    assert rig.smooth is True
    steps = check(rig_folder, tmp_path / "images")
    assert all(step.passed for step in steps), steps


def test_runtime_attaches_portable_cameras_toml_to_so101_real(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path / "home"))
    clock = SystemClock()
    bus = FakeSTS3215Bus()
    cam_file = save_camera_rig(
        CameraRig(
            replace=True,
            cameras={
                "overhead": CameraSpec(
                    role="robot",
                    parent_frame="world",
                    pos_m=[0.55, -0.25, 0.50],
                    look_at_m=[0.20, 0.0, 0.05],
                    resolution=[640, 480],
                    preset="logitech_c920",
                    calibration="calibrated",
                ),
                "wrist_cam": CameraSpec(
                    role="robot",
                    parent_frame="gripper",
                    pos_m=[0.0, 0.03, 0.02],
                    orientation_xyzw=[0.0, 0.0, 0.0, 1.0],
                    resolution=[640, 480],
                    focal_px=[500.0, 500.0],
                    principal_px=[320.0, 240.0],
                    calibration="calibrated",
                ),
            },
        ),
        tmp_path / "cameras.toml",
    )
    loaded_rig, sha = load_camera_rig(cam_file)
    with (
        Journal(tmp_path / "real.sqlite", "boot-so101-cams") as journal,
        SO101RealBackend(clock, bus=bus) as backend,
        CameraSet(
            camera_layers=[loaded_rig],
            clock=clock,
            clock_id="so101_host",
            world_id="w0",
            started_host=clock.now(),
            injected_sources={"overhead": FakeCamera(clock), "wrist_cam": FakeCamera(clock)},
            cameras_sha=sha,
        ) as cam_set,
    ):
        runtime = Runtime("so101-real", backend, journal, boot_id="boot-so101-cams", clock=clock, cameras=cam_set)
        runtime.tick()
        desc = runtime.describe()
        assert {"overhead", "wrist_cam"} <= {s.id for s in desc.sensors if s.kind == "camera"}
        assert {"world", "overhead", "wrist_cam"} <= set(desc.frames)
        assert desc.revisions["cameras_sha256"] == sha
        obs = runtime.observe(["overhead", "wrist_cam"])
        imgs = {img.sensor: img for img in obs.images}
        assert set(imgs) == {"overhead", "wrist_cam"}
        assert imgs["overhead"].camera_pose is not None
        assert imgs["overhead"].camera_pose.position_m == pytest.approx([0.55, -0.25, 0.50], abs=1e-4)
        assert imgs["wrist_cam"].camera_pose is not None
        assert imgs["wrist_cam"].camera_pose.frame_id == "world"

