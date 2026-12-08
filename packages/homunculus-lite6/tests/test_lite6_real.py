"""Tests for Lite6RealBackend against an in-memory XArmAPI that plans its own moves, like the real controller."""

from __future__ import annotations

import io
import math
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import CLIENT, OPERATOR, ManualClock, serving
from homunculus_lite6 import backend as lite6_real
from homunculus_lite6.backend import (
    _CUBIC_K,
    JOINT_RANGES,
    JOINTS,
    Lite6RealBackend,
    rpy_to_xyzw,
    xyzw_to_rpy,
)
from PIL import Image

from homunculus import rigs
from homunculus.backends._camera import CameraSet, FFmpegCamera, ffmpeg_camera_command
from homunculus.cameras import CameraRig, CameraSpec, camera_rig_from_calibration
from homunculus.cli import main as cli_main
from homunculus.client import TargetStore
from homunculus.journal import Journal
from homunculus.models import (
    Authority,
    CameraCalibration,
    GoalSubmit,
    JointTrajectoryGoal,
    ManagementRequest,
    RobotCalibration,
    RobotError,
    ServiceLimits,
    SessionOpen,
    ToolPoseDelta,
    ToolPoseGoal,
    TrajectoryPoint,
)
from homunculus.profiles import Trapezoid
from homunculus.runtime import Clock, Runtime, StartupError, SystemClock
from homunculus.server import BUILT_IN, Service
from homunculus.smooth import MODE0_SMOOTH_SHAPE, JointSmoothGoal

# Read-only calls. Everything else the fake records as a write to the controller.
_READS = {"get_version", "get_state", "get_err_warn_code", "get_servo_angle", "get_position", "get_inverse_kinematics"}


class FakeXArm:
    """A Lite 6 controller: mode/state machine, error and warning codes, and mode-0 moves it times itself as a
    synchronized trapezoid of the commanded speed and acceleration. `droop` offsets where joints come to rest."""

    device_type = 9
    axis = 6

    def __init__(self, clock: Clock, *, angles: list[float] | None = None) -> None:
        self.clock = clock
        self.mode = 0
        self.state = 4  # stopped, as the real arm reported at boot
        self.error_code = 0
        self.warn_code = 0
        self.motion_enabled = False
        self.angles = list(angles or [0.0, 0.3, 0.6, 0.0, 0.3, 0.0])
        self.pose = [201.5, 0.0, 140.5, math.pi, 0.0, 0.0]  # mm and rad
        self.droop = [0.0] * 6
        self.fail_reads = False
        self.unreachable = False
        self.writes: list[tuple[str, dict[str, Any]]] = []
        self.disconnected = False
        self._move: tuple[str, list[float], list[float], float, float, float] | None = None

    # The controller's own planner: a synchronized trapezoid along the straight line from start to target.
    def _update(self) -> None:
        if self._move is None:
            return
        kind, start, target, speed, acc, t0 = self._move
        if kind == "line":
            distance = math.dist(start[:3], target[:3])
        else:
            distance = max(abs(b - a) for a, b in zip(start, target, strict=True))
        t = self.clock.now() - t0
        if distance <= 0:
            s, done = 1.0, True
        else:
            ta = min(speed / acc, math.sqrt(distance / acc))
            v = acc * ta
            total = 2 * ta + (distance - acc * ta * ta) / v
            if t >= total:
                s, done = 1.0, True
            elif t < ta:
                s, done = 0.5 * acc * t * t / distance, False
            elif t < total - ta:
                s, done = (0.5 * acc * ta * ta + v * (t - ta)) / distance, False
            else:
                r = total - t
                s, done = (distance - 0.5 * acc * r * r) / distance, False
        mixed = [a + s * (b - a) for a, b in zip(start, target, strict=True)]
        if kind == "joint":
            self.angles = [q + s * d for q, d in zip(mixed, self.droop, strict=True)]
        else:
            self.pose = mixed
        if done:
            self._move = None
            self.state = 2

    def _write(self, name: str, **kwargs: Any) -> None:
        self.writes.append((name, kwargs))

    def write_names(self) -> list[str]:
        return [name for name, _ in self.writes]

    def get_version(self) -> tuple[int, str]:
        return 0, "6,9,LI1006,DL1000,v2.5.100"

    def get_state(self) -> tuple[int, int]:
        self._update()
        return 0, self.state

    def get_err_warn_code(self) -> tuple[int, list[int]]:
        return 0, [self.error_code, self.warn_code]

    def get_servo_angle(self, servo_id: int | None = None, is_radian: bool | None = None) -> tuple[int, list[float]]:
        assert is_radian is True
        if self.fail_reads:
            return 3, [0.0] * 7
        self._update()
        return 0, [*self.angles, 0.0]

    def get_position(self, is_radian: bool | None = None) -> tuple[int, list[float]]:
        assert is_radian is True
        self._update()
        return 0, list(self.pose)

    def get_inverse_kinematics(
        self, pose: list[float], input_is_radian: bool | None = None, return_is_radian: bool | None = None
    ) -> tuple[int, list[float]]:
        assert input_is_radian is True and return_is_radian is True
        return (1, []) if self.unreachable else (0, [*self.angles, 0.0])

    def _ready_for_moves(self) -> bool:
        return self.motion_enabled and self.mode == 0 and self.state in (1, 2) and not self.error_code

    def motion_enable(self, enable: bool = True) -> int:
        self._write("motion_enable", enable=enable)
        self.motion_enabled = enable
        return 0

    def set_mode(self, mode: int = 0) -> int:
        self._write("set_mode", mode=mode)
        self.mode = mode
        return 0

    def set_state(self, state: int = 0) -> int:
        self._write("set_state", state=state)
        self._update()
        if state == 4:
            self._move = None
            self.state = 4
        elif state == 0 and self.motion_enabled and not self.error_code:
            self.state = 2
        return 0

    def set_servo_angle(self, **kwargs: Any) -> int:
        self._write("set_servo_angle", **kwargs)
        assert kwargs["is_radian"] is True and kwargs["wait"] is False
        if not self._ready_for_moves():
            return 9
        self._move = (
            "joint",
            list(self.angles),
            list(kwargs["angle"]),
            kwargs["speed"],
            kwargs["mvacc"],
            self.clock.now(),
        )
        self.state = 1
        return 0

    def set_position(self, **kwargs: Any) -> int:
        self._write("set_position", **kwargs)
        assert kwargs["is_radian"] is True and kwargs["wait"] is False
        if not self._ready_for_moves():
            return 9
        target = [kwargs[k] for k in ("x", "y", "z", "roll", "pitch", "yaw")]
        self._move = ("line", list(self.pose), target, kwargs["speed"], kwargs["mvacc"], self.clock.now())
        self.state = 1
        return 0

    def clean_error(self) -> int:
        self._write("clean_error")
        self.error_code = 0
        return 0

    def clean_warn(self) -> int:
        self._write("clean_warn")
        self.warn_code = 0
        return 0

    def open_lite6_gripper(self, sync: bool = True) -> int:
        self._write("open_lite6_gripper", sync=sync)
        return 0

    def close_lite6_gripper(self, sync: bool = True) -> int:
        self._write("close_lite6_gripper", sync=sync)
        return 0

    def stop_lite6_gripper(self, sync: bool = True) -> int:
        self._write("stop_lite6_gripper", sync=sync)
        return 0

    @property
    def connected(self) -> bool:
        return not self.disconnected

    def connect(self) -> None:
        self.disconnected = False

    def disconnect(self) -> None:
        self.disconnected = True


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


def _run(runtime: Runtime, clock: ManualClock, journal: Journal, done: Callable[[], bool], steps: int = 400) -> None:
    for _ in range(steps):
        clock.t += 0.05
        runtime.tick()
        journal.flush()
        if done():
            return


def _finished(runtime: Runtime, goal_id: str) -> Callable[[], bool]:
    return lambda: runtime.goal(goal_id).state in ("succeeded", "failed", "cancelled")


def test_startup_describe_observe_and_shutdown_never_write_to_the_controller(tmp_path: Path) -> None:
    clock = ManualClock()
    arm = FakeXArm(clock)
    uncal_rig = CameraRig(cameras={"wrist_cam": CameraSpec(role="robot", calibration="uncalibrated")})
    with (
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Lite6RealBackend(clock, arm) as backend,
        CameraSet(
            camera_layers=[uncal_rig],
            clock=clock,
            clock_id="lite6_host",
            world_id="w0",
            started_host=clock.now(),
            injected_sources={"wrist_cam": FakeCamera(clock)},
        ) as cam_set,
    ):
        assert backend.reports_goal_samples is False
        with Runtime("lite6-real", backend, journal, boot_id="boot", clock=clock, cameras=cam_set) as runtime:
            description = runtime.describe()
            assert {b.profile for b in description.profiles} == {
                "joints.smooth/1",
                "joints.trajectory/1",
                "tool.pose.linear/1",
            }
            assert description.backend.physics == "real"
            assert "v2.5.100" in description.backend.notice
            ctx = description.context_id
            ses = runtime.open_session(CLIENT, SessionOpen(request_id="s1", context_id=ctx)).session_id
            for _ in range(5):
                clock.t += 0.05
                runtime.tick()
            obs = runtime.observe(["wrist_cam"])
            arm_sample = obs.samples["arm"]
            assert arm_sample.valid
            assert arm_sample.values["positions"] == dict(zip(JOINTS, arm.angles, strict=True))
            assert arm_sample.values["motion_enabled"] is False
            assert arm_sample.values["controller_state"] == 4
            tool = arm_sample.values["tool"]
            assert tool["position_m"] == pytest.approx([0.2015, 0.0, 0.1405])
            assert tool["orientation_xyzw"] == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-9)
            # The Gripper Lite has no feedback: its state is only ever what was commanded.
            assert arm_sample.values["gripper_lite"] == {"commanded": "unknown", "measured": False}
            assert obs.images[0].calibration == "uncalibrated"
            assert obs.images[0].focal_px is None and obs.images[0].camera_pose is None
            assert any(tf.child == "tcp" and tf.calibration == "nominal" for tf in obs.transforms)
            runtime.close_session(CLIENT, ses)
            for _ in range(5):
                clock.t += 0.05
                runtime.tick()
    assert arm.writes == []
    assert arm.motion_enabled is False


def test_first_goal_enables_then_succeeds_from_measured_angles(tmp_path: Path) -> None:
    clock = ManualClock()
    arm = FakeXArm(clock)
    with (
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Lite6RealBackend(clock, arm) as backend,
    ):
        runtime = Runtime("lite6-real", backend, journal, boot_id="boot", clock=clock)
        ctx = runtime.describe().context_id
        ses = runtime.open_session(CLIENT, SessionOpen(request_id="s1", context_id=ctx)).session_id
        goal = runtime.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="g1",
                session_id=ses,
                context_id=ctx,
                action=JointSmoothGoal(
                    profile="joints.smooth/1", target="arm", positions={"joint1": 0.6, "joint2": 0.5}
                ),
            ),
        )
        _run(runtime, clock, journal, _finished(runtime, goal.goal_id))
        done = runtime.goal(goal.goal_id)
        assert done.state == "succeeded", done.result
        assert arm.angles[0] == pytest.approx(0.6) and arm.angles[1] == pytest.approx(0.5)
        names = arm.write_names()
        assert names[:4] == ["motion_enable", "set_mode", "set_state", "set_servo_angle"]
        assert arm.writes[1][1] == {"mode": 0} and arm.writes[2][1] == {"state": 0}
        move = arm.writes[3][1]
        assert move["angle"][2:] == pytest.approx([0.6, 0.0, 0.3, 0.0])  # untouched joints hold where they were
        assert 0 < move["speed"] <= 0.5 and 0 < move["mvacc"] <= 1.5

        # The second goal runs on the enabled arm without enabling it again.
        goal2 = runtime.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="g2",
                session_id=ses,
                context_id=ctx,
                action=JointTrajectoryGoal(
                    profile="joints.trajectory/1",
                    target="arm",
                    joints=["joint3"],
                    points=[TrajectoryPoint(time_s=1.5, positions=[0.9], velocities=[0.0])],
                ),
            ),
        )
        _run(runtime, clock, journal, _finished(runtime, goal2.goal_id))
        assert runtime.goal(goal2.goal_id).state == "succeeded"
        assert arm.write_names().count("motion_enable") == 1
        assert arm.angles[2] == pytest.approx(0.9)


def test_goal_fails_when_measured_angles_settle_off_target(tmp_path: Path) -> None:
    """The controller says it finished; the measured joint did not get there, so the goal fails."""
    clock = ManualClock()
    arm = FakeXArm(clock)
    arm.droop[2] = 0.05
    with (
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Lite6RealBackend(clock, arm) as backend,
    ):
        runtime = Runtime("lite6-real", backend, journal, boot_id="boot", clock=clock)
        ctx = runtime.describe().context_id
        ses = runtime.open_session(CLIENT, SessionOpen(request_id="s1", context_id=ctx)).session_id
        goal = runtime.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="g1",
                session_id=ses,
                context_id=ctx,
                action=JointSmoothGoal(profile="joints.smooth/1", target="arm", positions={"joint3": 1.0}),
            ),
        )
        _run(runtime, clock, journal, _finished(runtime, goal.goal_id))
        done = runtime.goal(goal.goal_id)
        assert done.state == "failed"
        assert done.result is not None and done.result.reason == "settled_outside_tolerance"
        assert done.result.measurements["final_error"]["joint3"] == pytest.approx(0.05, abs=0.005)


def test_controller_error_fails_closed_until_recover(tmp_path: Path) -> None:
    clock = ManualClock()
    arm = FakeXArm(clock)
    with (
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Lite6RealBackend(clock, arm) as backend,
    ):
        runtime = Runtime("lite6-real", backend, journal, boot_id="boot", clock=clock)
        ctx = runtime.describe().context_id
        ses = runtime.open_session(CLIENT, SessionOpen(request_id="s1", context_id=ctx)).session_id
        goal = runtime.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="g1",
                session_id=ses,
                context_id=ctx,
                action=JointSmoothGoal(profile="joints.smooth/1", target="arm", positions={"joint1": 1.0}),
            ),
        )
        _run(runtime, clock, journal, lambda: runtime.goal(goal.goal_id).state == "executing", steps=10)
        arm.error_code = 31  # e.g. a collision the controller detected
        _run(runtime, clock, journal, _finished(runtime, goal.goal_id), steps=60)
        done = runtime.goal(goal.goal_id)
        # Nothing measured during a fault counts, not even the standstill that would confirm the stop.
        assert done.state == "failed" and done.result is not None and done.result.reason == "stop_unconfirmed"
        assert done.result.measurements["cause"] == "feedback_lost"
        assert runtime.describe().resources[0].condition == "faulted"
        sample = runtime.observe().samples["arm"]
        assert sample.valid is False
        assert sample.values["error_code"] == 31 and "fault" in sample.values
        # The goal's end stopped the controller, which now holds the arm.
        assert ("set_state", {"state": 4}) in arm.writes
        with pytest.raises(Exception, match="faulted"):
            runtime.submit_goal(
                CLIENT,
                GoalSubmit(
                    request_id="g2",
                    session_id=ses,
                    context_id=ctx,
                    action=JointSmoothGoal(profile="joints.smooth/1", target="arm", positions={"joint1": 0.0}),
                ),
            )
        # The backend refuses on its own as well, whatever the runtime decides.
        with pytest.raises(Exception, match="error 31"):
            backend.manage("motion.enable", {})

        op = runtime.manage(OPERATOR, ManagementRequest(request_id="m1", context_id=ctx, operation="recover"))
        _run(runtime, clock, journal, lambda: runtime.operation(op.operation_id).state != "running", steps=40)
        assert runtime.operation(op.operation_id).state == "succeeded"
        assert "clean_error" in arm.write_names() and arm.error_code == 0
        assert runtime.observe().samples["arm"].valid is True


def test_stop_sends_set_state_4_and_holds_where_the_arm_is(tmp_path: Path) -> None:
    clock = ManualClock()
    arm = FakeXArm(clock)
    with (
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Lite6RealBackend(clock, arm) as backend,
    ):
        runtime = Runtime("lite6-real", backend, journal, boot_id="boot", clock=clock)
        ctx = runtime.describe().context_id
        ses = runtime.open_session(CLIENT, SessionOpen(request_id="s1", context_id=ctx)).session_id
        goal = runtime.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="g1",
                session_id=ses,
                context_id=ctx,
                action=JointSmoothGoal(profile="joints.smooth/1", target="arm", positions={"joint1": 1.5}),
            ),
        )
        _run(runtime, clock, journal, lambda: arm.angles[0] > 0.3)
        op = runtime.stop(OPERATOR, Authority())
        _run(runtime, clock, journal, lambda: runtime.operation(op.operation_id).state != "running", steps=60)
        assert runtime.operation(op.operation_id).state == "succeeded"
        assert runtime.goal(goal.goal_id).state == "cancelled"
        assert arm.writes[-1] == ("set_state", {"state": 4})
        held = arm.angles[0]
        assert 0.3 < held < 1.5
        for _ in range(10):
            clock.t += 0.05
            runtime.tick()
        assert arm.angles[0] == held
        assert all(name != "motion_enable" or kwargs["enable"] for name, kwargs in arm.writes)


def test_tool_pose_goal_uses_the_controllers_straight_line_move(tmp_path: Path) -> None:
    clock = ManualClock()
    arm = FakeXArm(clock)
    with (
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Lite6RealBackend(clock, arm) as backend,
    ):
        runtime = Runtime("lite6-real", backend, journal, boot_id="boot", clock=clock)
        ctx = runtime.describe().context_id
        ses = runtime.open_session(CLIENT, SessionOpen(request_id="s1", context_id=ctx)).session_id
        for _ in range(3):
            clock.t += 0.05
            runtime.tick()
        tool = runtime.observe().samples["arm"].values["tool"]
        target = [tool["position_m"][0] + 0.03, tool["position_m"][1], tool["position_m"][2] + 0.02]
        goal = runtime.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="g1",
                session_id=ses,
                context_id=ctx,
                action=ToolPoseGoal(
                    profile="tool.pose.linear/1",
                    target="arm",
                    frame_id="world",
                    position_m=target,
                    orientation_xyzw=tool["orientation_xyzw"],
                ),
            ),
        )
        _run(runtime, clock, journal, _finished(runtime, goal.goal_id))
        assert runtime.goal(goal.goal_id).state == "succeeded", runtime.goal(goal.goal_id).result
        name, move = arm.writes[-1]
        assert name == "set_position"
        assert [move["x"], move["y"], move["z"]] == pytest.approx([231.5, 0.0, 160.5])
        assert move["roll"] == pytest.approx(math.pi) and move["pitch"] == pytest.approx(0.0, abs=1e-9)
        assert 5.0 <= move["speed"] <= 100.0 and move["mvacc"] <= 500.0

        arm.unreachable = True
        refused = runtime.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="g2",
                session_id=ses,
                context_id=ctx,
                action=ToolPoseGoal(
                    profile="tool.pose.linear/1",
                    target="arm",
                    frame_id="world",
                    position_m=tool["position_m"],
                    orientation_xyzw=tool["orientation_xyzw"],
                ),
            ),
        )
        _run(runtime, clock, journal, _finished(runtime, refused.goal_id), steps=60)
        result = runtime.goal(refused.goal_id).result
        assert runtime.goal(refused.goal_id).state == "failed" and result is not None
        assert "inverse kinematics" in (result.detail or "")


def test_gripper_lite_reports_commanded_state_only(tmp_path: Path) -> None:
    clock = ManualClock()
    arm = FakeXArm(clock)
    with Lite6RealBackend(clock, arm) as backend:
        assert {op.name for op in backend.describe().management} >= {"gripper.open", "gripper.close", "gripper.stop"}
        assert backend.manage("gripper.close", {}) == {"gripper_commanded": "closed", "measured": False}
        clock.t += 0.05
        assert backend.advance().samples["arm"].values["gripper_lite"] == {"commanded": "closed", "measured": False}
        assert arm.write_names() == ["close_lite6_gripper"]
    with Lite6RealBackend(clock, FakeXArm(clock), gripper=False) as backend:
        assert not any(op.name.startswith("gripper.") for op in backend.describe().management)
        clock.t += 0.05
        assert "gripper_lite" not in backend.advance().samples["arm"].values
        with pytest.raises(Exception, match="no management operation"):
            backend.manage("gripper.open", {})


def test_gripper_pulse_and_stop_both_drop_tool_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = ManualClock()
    arm = FakeXArm(clock)
    with (
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Lite6RealBackend(clock, arm, gripper_pulse_s=0.9) as backend,
        Runtime("lite6-real", backend, journal, boot_id="boot", clock=clock) as runtime,
    ):
        backend.manage("gripper.close", {})
        clock.t += 0.89
        assert backend.advance().samples["arm"].values["gripper_lite"]["commanded"] == "closed"
        clock.t += 0.02
        assert backend.advance().samples["arm"].values["gripper_lite"]["commanded"] == "stopped"
        assert arm.writes[-1] == ("stop_lite6_gripper", {"sync": False})

        ctx = runtime.describe().context_id
        backend.manage("gripper.close", {})
        pending = runtime.manage(
            OPERATOR, ManagementRequest(request_id="open", context_id=ctx, operation="gripper.open")
        )
        stop = runtime.stop(CLIENT, Authority(context_id="stale", session_id="old-session"))
        _run(runtime, clock, journal, lambda: runtime.operation(stop.operation_id).state != "running")
        assert runtime.operation(stop.operation_id).state == "succeeded"
        assert runtime.operation(pending.operation_id).reason == "stopped"
        assert "open_lite6_gripper" not in arm.write_names()
        assert arm.writes[-1] == ("stop_lite6_gripper", {"sync": False})

        backend.manage("motion.enable", {})
        backend.manage("gripper.close", {})
        with monkeypatch.context() as patch:
            patch.setattr(arm, "set_state", lambda **_: 1)
            with pytest.raises(RobotError, match=r"refused set_state\(4\)") as error:
                backend.stop(["arm"])
            assert error.value.details == {"sdk_code": 1}
            assert arm.writes[-1] == ("stop_lite6_gripper", {"sync": False})


def test_boot_fault_and_motor_power_loss_recover_before_enabling(tmp_path: Path) -> None:
    clock = ManualClock()
    arm = FakeXArm(clock)
    arm.error_code = 2
    with (
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Lite6RealBackend(clock, arm) as backend,
        Runtime("lite6-real", backend, journal, boot_id="boot", clock=clock) as runtime,
    ):
        def manage(name: str, ident: str):
            ctx = runtime.describe().context_id
            op = runtime.manage(OPERATOR, ManagementRequest(request_id=ident, context_id=ctx, operation=name))
            _run(runtime, clock, journal, lambda: runtime.operation(op.operation_id).state != "running")
            return runtime.operation(op.operation_id)

        assert not runtime.observe().samples["arm"].valid
        assert manage("recover", "boot-fault").outcome == {"recovered": ["arm"]}
        assert manage("motion.enable", "enable-first").state == "succeeded"
        arm.state, arm.error_code, arm.motion_enabled = 4, 2, False
        runtime.tick()
        assert manage("recover", "second-fault").outcome == {"recovered": ["arm"]}
        assert manage("motion.enable", "enable-again").state == "succeeded"
        assert arm.motion_enabled and arm.state == 2
        assert arm.write_names().count("motion_enable") == 2


def test_reconnect_invalidates_session_and_requires_recovery(tmp_path: Path) -> None:
    clock = ManualClock()
    arm = FakeXArm(clock)
    with (
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Lite6RealBackend(clock, arm) as backend,
        Runtime("lite6-real", backend, journal, boot_id="boot", clock=clock) as runtime,
    ):
        old = runtime.describe().context_id
        runtime.open_session(CLIENT, SessionOpen(request_id="old", context_id=old))
        arm.disconnect()
        runtime.tick()
        assert not runtime.observe().samples["arm"].valid
        clock.t += 3.1
        runtime.tick()
        backend._reconnect.result(timeout=2)
        runtime.tick()
        new = runtime.describe().context_id
        assert new != old and not runtime.observe().samples["arm"].valid
        assert not runtime.describe().session.held
        op = runtime.manage(OPERATOR, ManagementRequest(request_id="recover", context_id=new, operation="recover"))
        _run(runtime, clock, journal, lambda: runtime.operation(op.operation_id).state != "running")
        assert runtime.operation(op.operation_id).outcome == {"recovered": ["arm"]}
        assert runtime.observe().samples["arm"].valid
        assert "motion_enable" not in arm.write_names()


def test_long_motion_deadline_and_relative_goal_are_resolved_from_feedback(tmp_path: Path) -> None:
    clock = ManualClock()
    arm = FakeXArm(clock)
    with (
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Lite6RealBackend(clock, arm) as backend,
        Runtime("lite6-real", backend, journal, boot_id="boot", clock=clock) as runtime,
    ):
        ctx = runtime.describe().context_id
        session = runtime.open_session(CLIENT, SessionOpen(request_id="session", context_id=ctx))
        request = GoalSubmit(
            request_id="slow", session_id=session.session_id, context_id=ctx,
            action=JointSmoothGoal(profile="joints.smooth/1", target="arm", delta_positions={"joint2": 0.1},
                                   min_duration_s=34.7),
        )
        with pytest.raises(RobotError, match="max_execution_s=30") as error:
            runtime.submit_goal(CLIENT, request.model_copy(update={"max_execution_s": 30.0}))
        assert error.value.code == "limit_exceeded"
        goal = runtime.submit_goal(CLIENT, request)
        assert goal.contract.max_execution_s == pytest.approx(41.7)
        _run(runtime, clock, journal, _finished(runtime, goal.goal_id), steps=850)
        assert runtime.goal(goal.goal_id).state == "succeeded"
        assert arm.angles[1] == pytest.approx(0.4)

        request = request.model_copy(update={"request_id": "tool-delta", "action": ToolPoseGoal(
            profile="tool.pose.linear/1", target="arm", delta_pose=ToolPoseDelta(position_m=[0.01, 0.0, 0.0]),
        )})
        goal = runtime.submit_goal(CLIENT, request)
        _run(runtime, clock, journal, _finished(runtime, goal.goal_id))
        assert runtime.goal(goal.goal_id).state == "succeeded"
        assert arm.pose[0] == pytest.approx(211.5)


def test_rotation_only_goal_uses_motion_speed_and_settles(tmp_path: Path) -> None:
    clock = ManualClock()
    arm = FakeXArm(clock)
    with (
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Lite6RealBackend(clock, arm) as backend,
        Runtime("lite6-real", backend, journal, boot_id="boot", clock=clock) as runtime,
    ):
        ctx = runtime.describe().context_id
        session = runtime.open_session(CLIENT, SessionOpen(request_id="session", context_id=ctx))
        orientation = rpy_to_xyzw(math.pi, 0.0, math.radians(60.5))
        goal = runtime.submit_goal(CLIENT, GoalSubmit(
            request_id="turn", session_id=session.session_id, context_id=ctx,
            action=ToolPoseGoal(profile="tool.pose.linear/1", target="arm", position_m=[0.2015, 0.0, 0.1405],
                                orientation_xyzw=orientation, speed_m_s=0.005),
        ))
        _run(runtime, clock, journal, _finished(runtime, goal.goal_id))
        command = next(data for name, data in arm.writes if name == "set_position")
        # 60.5 deg * 2.0 mm/deg = 121 mm over 3.17 s -> ~53.8 mm/s (0.500 deg/s per mm/s = 26.9 deg/s).
        assert 45.0 < command["speed"] <= 70.0
        assert runtime.goal(goal.goal_id).state == "succeeded"
        assert arm.pose[5] == pytest.approx(math.radians(60.5))


def test_camera_waits_for_a_consumer_and_recovers_from_a_stalled_subprocess(tmp_path: Path) -> None:
    clock = ManualClock()
    started = tmp_path / "starts"
    command = [sys.executable, "-c", '''
import threading, sys
from pathlib import Path
with Path(sys.argv[1]).open("ab") as count:
    count.write(b"1")
sys.stdout.buffer.write(bytes.fromhex("ffd8ffd9"))
sys.stdout.flush()
threading.Event().wait()
''', str(started)]
    with FFmpegCamera("fake", 64, 48, 30, clock, command) as camera:
        assert not started.exists()
        assert camera.latest() == (bytes.fromhex("ffd8ffd9"), clock.t)
        with camera._condition:
            clock.t += 2.1
            with pytest.raises(RobotError, match="fresh frames"):
                camera.latest()
        assert camera.latest()[1] == clock.t
        assert started.read_bytes() == b"11"
        clock.t += 2.1
        with camera._condition:
            assert camera._condition.wait_for(lambda: camera._latest is None, timeout=1.0)


def test_camera_allows_slow_avfoundation_cold_start_before_first_frame(tmp_path: Path) -> None:
    import threading
    import time

    clock = ManualClock()
    gate = tmp_path / "gate"
    command = [sys.executable, "-c", '''
import sys, time
from pathlib import Path
gate = Path(sys.argv[1])
while not gate.exists():
    time.sleep(0.01)
sys.stdout.buffer.write(bytes.fromhex("ffd8ffd9"))
sys.stdout.flush()
time.sleep(5)
''', str(gate)]
    with FFmpegCamera("fake", 64, 48, 30, clock, command) as camera:
        result: list[tuple[bytes, float]] = []
        worker = threading.Thread(target=lambda: result.append(camera.latest()))
        worker.start()
        time.sleep(0.05)
        clock.t += 3.5  # past STALE_S (2.0 s) but within STARTUP_S (6.0 s)
        time.sleep(0.25)
        gate.write_text("go")
        worker.join(timeout=2.0)
        assert result == [(bytes.fromhex("ffd8ffd9"), clock.t)]


def test_lite6_can_queue_blended_waypoints(tmp_path: Path) -> None:
    clock = ManualClock()
    arm = FakeXArm(clock)
    with (
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Lite6RealBackend(clock, arm) as backend,
        Runtime("lite6-real", backend, journal, boot_id="boot", clock=clock) as runtime,
    ):
        ctx = runtime.describe().context_id
        session = runtime.open_session(CLIENT, SessionOpen(request_id="session", context_id=ctx))
        action = JointTrajectoryGoal(
            profile="joints.trajectory/1", target="arm", joints=["joint1"], blend_radius_rad=0.02,
            points=[TrajectoryPoint(time_s=1.0, positions=[0.1], velocities=[0.1]),
                    TrajectoryPoint(time_s=2.0, positions=[0.2], velocities=[0.0])],
        )
        goal = runtime.submit_goal(CLIENT, GoalSubmit(
            request_id="blend", session_id=session.session_id, context_id=ctx, action=action,
        ))
        _run(runtime, clock, journal, lambda: runtime.goal(goal.goal_id).state == "executing")
        sent = [data for name, data in arm.writes if name == "set_servo_angle"]
        assert [(move["angle"][0], move["radius"]) for move in sent] == [(0.1, 0.02), (0.2, None)]


def test_http_wait_takeover_and_stop_with_stale_authority(tmp_path: Path) -> None:
    clock = SystemClock()
    arm = FakeXArm(clock)
    with Journal(tmp_path / "j.sqlite", "boot") as journal, Lite6RealBackend(clock, arm) as backend:
        runtime = Runtime("lite6-real", backend, journal, boot_id="boot", clock=clock)
        service = Service({"lite6-real": runtime}, {"client-token": CLIENT}, "boot", ServiceLimits())
        with serving(service) as url, httpx.Client(
            base_url=f"{url}/v1/robots/lite6-real", headers={"Authorization": "Bearer client-token"},
        ) as client:
            ctx = runtime.describe().context_id
            old = client.post("sessions", json={"request_id": "old", "context_id": ctx}).raise_for_status().json()
            new = client.post("sessions", json={
                "request_id": "takeover", "context_id": ctx, "takeover": True,
            }).raise_for_status().json()
            assert old["session_id"] != new["session_id"]
            accepted = client.post("goals", json={
                "request_id": "move", "context_id": ctx, "session_id": new["session_id"],
                "action": {"profile": "joints.smooth/1", "target": "arm", "positions": {"joint1": 0.4}},
            }).raise_for_status().json()
            path = f"goals/{accepted['goal_id']}"
            goal = client.get(path, params={"after_state": "accepted", "wait_s": 2}).raise_for_status().json()
            assert goal["state"] == "executing"
            stop = client.post("stop", json={"context_id": "stale", "session_id": old["session_id"]})
            assert stop.status_code == 202
            op = client.get(f"operations/{stop.json()['operation_id']}", params={
                "after_state": "running", "wait_s": 2,
            }).raise_for_status().json()
            assert op["state"] == "succeeded"
            assert client.get(path).raise_for_status().json()["state"] == "cancelled"


def test_teardown_stops_an_enabled_arm_before_disconnecting(caplog: pytest.LogCaptureFixture) -> None:
    import contextlib

    clock = ManualClock()
    arm = FakeXArm(clock)
    order: list[str] = []
    with Lite6RealBackend(clock, arm) as backend:
        resources = contextlib.ExitStack()
        resources.callback(lambda: order.append("disconnect"))
        backend.adopt(resources)
        backend.manage("motion.enable", {})
        assert arm.state == 2 and arm.motion_enabled
        real_set_state = arm.set_state

        def recording_set_state(state: int = 0) -> int:
            order.append(f"set_state({state})")
            return real_set_state(state)

        arm.set_state = recording_set_state  # type: ignore[method-assign]
    assert order == ["set_state(4)", "disconnect"]
    assert arm.motion_enabled is True  # teardown never switches the motors off


def test_out_of_range_args_and_missing_sdk_fail_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(StartupError, match="max_joint_speed=9 is out of range"):
        lite6_real.robots(max_joint_speed="9")
    with pytest.raises(StartupError, match="must be a number"):
        lite6_real.robots(max_tcp_speed="fast")
    with pytest.raises(StartupError, match="gripper='vacuum'"):
        lite6_real.robots(gripper="vacuum")
    monkeypatch.setitem(sys.modules, "xarm", None)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", None)
    with pytest.raises(StartupError, match=r"\[lite6\] extra|xarm-python-sdk|absorb lite6"):
        lite6_real.robots()
    assert "lite6_real" not in BUILT_IN


def test_calibration_narrows_ranges_and_grounds_a_tcp_mounted_camera(tmp_path: Path) -> None:
    clock = ManualClock()
    wide = tmp_path / "wide.json"
    wide.write_text(RobotCalibration(joint_max_override={"joint2": 3.0}).model_dump_json(), encoding="utf-8")
    with pytest.raises(StartupError, match="must lie inside the Lite 6 range"):
        Lite6RealBackend(clock, FakeXArm(clock), calibration_path=wide)

    cal = RobotCalibration(
        joint_max_override={"joint2": 2.0},
        cameras={
            "wrist_cam": CameraCalibration(
                parent_frame="tcp",
                focal_px=[510.0, 510.0],
                principal_px=[32.0, 24.0],
                position_m=[0.0, 0.05, 0.0],
                orientation_xyzw=[0.0, 0.0, 0.0, 1.0],
            )
        },
    )
    path = tmp_path / "lite6-real.json"
    path.write_text(cal.model_dump_json(), encoding="utf-8")
    with (
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Lite6RealBackend(clock, FakeXArm(clock), calibration_path=path) as backend,
        CameraSet(
            camera_layers=[camera_rig_from_calibration(cal)],
            clock=clock,
            clock_id="lite6_host",
            world_id="w0",
            started_host=clock.now(),
            injected_sources={"wrist_cam": FakeCamera(clock)},
        ) as cam_set,
    ):
        runtime = Runtime("lite6-real", backend, journal, boot_id="boot", clock=clock, cameras=cam_set)
        description = runtime.describe()
        assert "calibration_sha256" in description.revisions
        smooth = next(b for b in description.profiles if b.profile == "joints.smooth/1")
        assert next(j for j in smooth.limits.joints if j.name == "joint2").max_position == 2.0
        clock.t += 0.05
        runtime.tick()
        image = runtime.observe(["wrist_cam"]).images[0]
        assert image.calibration == "calibrated" and image.camera_pose is not None
        # The tcp points down (roll = pi), so +y in the tcp frame is -y in the world.
        assert image.camera_pose.position_m == pytest.approx([0.2015, -0.05, 0.1405])


def test_ffmpeg_rotation_filters() -> None:
    assert "-vf" not in ffmpeg_camera_command("ffmpeg", "USB2.0_CAM1", 1280, 720, 30, 0)
    for rotate, expected in ((90, "transpose=1"), (180, "hflip,vflip"), (270, "transpose=2")):
        cmd = ffmpeg_camera_command("ffmpeg", "USB2.0_CAM1", 1280, 720, 30, rotate)
        assert cmd[cmd.index("-vf") + 1] == expected
        assert cmd.index("-vf") > cmd.index("-i")
    cmd = ffmpeg_camera_command("ffmpeg", "USB2.0_CAM1", 1280, 960, 30, 180, trim_bottom=4)
    assert cmd[cmd.index("-vf") + 1] == "crop=iw:ih-4:0:0,hflip,vflip"


@pytest.mark.parametrize(
    ("k", "shape", "peak_speed"),
    [
        (MODE0_SMOOTH_SHAPE, lambda s: 10 * s**3 - 15 * s**4 + 6 * s**5, 1.875),
        (_CUBIC_K, lambda s: 3 * s * s - 2 * s**3, 1.5),
    ],
)
def test_controller_trapezoid_tracks_the_reference(
    k: float, shape: Callable[[float], float], peak_speed: float
) -> None:
    distance, duration = 1.0, 1.0
    plan = Trapezoid.timed(distance, duration, k)
    speed, acc = plan.speed, plan.acceleration
    assert speed <= peak_speed * distance / duration + 1e-3
    ta = speed / acc
    assert 2 * ta + (distance - acc * ta * ta) / speed == pytest.approx(duration)

    def trapezoid(t: float) -> float:
        if t < ta:
            return 0.5 * acc * t * t
        if t < duration - ta:
            return 0.5 * acc * ta * ta + speed * (t - ta)
        return distance - 0.5 * acc * (duration - t) ** 2

    assert max(abs(trapezoid(i / 1000) - shape(i / 1000)) for i in range(1001)) < 0.025


def test_rpy_quaternion_round_trip() -> None:
    assert rpy_to_xyzw(math.pi, 0.0, 0.0) == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-12)
    for rpy in ((0.3, -0.4, 1.2), (math.pi - 0.1, 0.2, -2.5), (0.0, 0.0, 0.0)):
        assert xyzw_to_rpy(rpy_to_xyzw(*rpy)) == pytest.approx(rpy)


def test_joint_ranges_match_the_sdk() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x_config = pytest.importorskip("xarm.core.config.x_config")
    robot = x_config.XCONF.Robot
    assert lite6_real.LITE6_DEVICE_TYPE == robot.Type.XARM6_X9
    sdk = robot.JOINT_LIMITS[robot.Axis.XARM6][robot.Type.XARM6_X9]
    assert [v for r in sdk for v in r] == pytest.approx([v for r in JOINT_RANGES for v in r])


def test_cli_goal_joints_through_the_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path / "home"))
    clock = SystemClock()
    arm = FakeXArm(clock)
    with (
        Journal(tmp_path / "real.sqlite", "boot") as journal,
        Lite6RealBackend(clock, arm) as backend,
    ):
        runtime = Runtime("lite6-real", backend, journal, boot_id="boot")
        service = Service(
            {"lite6-real": runtime}, {"client-token": CLIENT, "operator-token": OPERATOR}, "boot", ServiceLimits()
        )
        with serving(service) as url:
            store = TargetStore()
            store.connect(url, "client-token", "operator-token")
            store.save()
            assert cli_main(["-t", "lite6-real", "session", "open"]) == 0
            assert cli_main(["-t", "lite6-real", "goal", "joints", "joint6=0.15", "--duration", "1.0", "--wait"]) == 0
            assert cli_main(["-t", "lite6-real", "goal", "joints", "joint6=0.0", "--wait"]) == 0
            assert cli_main(["-t", "lite6-real", "manage", "gripper.open"]) == 0
            capsys.readouterr()
    assert arm.angles[5] == pytest.approx(0.0, abs=1e-6)
    assert "open_lite6_gripper" in arm.write_names()


def test_lite6_plugin_rig_wrist_proxy_and_calibrated_fk() -> None:
    mujoco = pytest.importorskip("mujoco")
    from homunculus.backends.mujoco import compile_rig

    folder = Path(lite6_real.__file__).parent / "rigs" / "lite6"
    rig = rigs.load(folder)
    assert rig.smooth is True
    model, _, _, _ = compile_rig(folder, rig)
    data = mujoco.MjData(model)
    wrist = {model.body("link4").id, model.body("link6").id}
    data.qpos[model.joint("joint6").qposadr[0]] = -4.379485
    for angle, expect_contact in ((97.36, False), (124.0, True)):
        data.qpos[model.joint("joint5").qposadr[0]] = math.radians(angle)
        mujoco.mj_forward(model, data)
        actual = any({model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]} == wrist for c in data.contact)
        assert actual == expect_contact

    # Held-out controller forward-kinematics queries across the full J3 range.
    for q, flange in (
        ((0.61471, 0.80299, -0.06109, 1.93513, -1.39115, 0.74920), (0.035835, -0.043887, 0.179029)),
        ((1.94538, 0.00240, 2.58745, 1.79325, -0.11746, -0.44251), (-0.033325, 0.073779, 0.734790)),
        ((-1.21189, -0.09209, 5.23599, -1.17901, -1.03783, -0.28375), (-0.015745, 0.175799, 0.204085)),
    ):
        data.qpos[:6] = q
        mujoco.mj_kinematics(model, data)
        assert math.dist(data.site("attachment_site").xpos, flange) < 0.001


def test_runtime_attaches_portable_cameras_toml_to_lite6_real(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from homunculus.cameras import load_camera_rig, save_camera_rig

    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path / "home"))
    clock = SystemClock()
    arm = FakeXArm(clock)
    cam_file = save_camera_rig(
        CameraRig(
            replace=True,
            cameras={
                "overhead": CameraSpec(
                    role="robot",
                    parent_frame="world",
                    pos_m=[0.6, -0.3, 0.55],
                    look_at_m=[0.25, 0.0, 0.10],
                    resolution=[640, 480],
                    preset="realsense_d435i_color",
                    calibration="calibrated",
                ),
                "wrist_cam": CameraSpec(
                    role="robot",
                    parent_frame="tcp",
                    pos_m=[0.0, 0.04, 0.02],
                    orientation_xyzw=[0.0, 0.0, 0.0, 1.0],
                    resolution=[640, 480],
                    focal_px=[520.0, 520.0],
                    principal_px=[320.0, 240.0],
                    calibration="calibrated",
                ),
            },
        ),
        tmp_path / "cameras.toml",
    )
    loaded_rig, sha = load_camera_rig(cam_file)
    with (
        Journal(tmp_path / "real.sqlite", "boot-cams") as journal,
        Lite6RealBackend(clock, arm) as backend,
        CameraSet(
            camera_layers=[loaded_rig],
            clock=clock,
            clock_id="lite6_host",
            world_id="w0",
            started_host=clock.now(),
            injected_sources={"overhead": FakeCamera(clock), "wrist_cam": FakeCamera(clock)},
            cameras_sha=sha,
        ) as cam_set,
    ):
        runtime = Runtime("lite6-real", backend, journal, boot_id="boot-cams", clock=clock, cameras=cam_set)
        runtime.tick()
        desc = runtime.describe()
        assert {"overhead", "wrist_cam"} <= {s.id for s in desc.sensors if s.kind == "camera"}
        assert {"world", "overhead", "wrist_cam"} <= set(desc.frames)
        assert desc.revisions["cameras_sha256"] == sha
        pose_binding = next(b for b in desc.profiles if b.profile == "tool.pose.linear/1")
        assert {"world", "overhead", "wrist_cam"} <= set(pose_binding.limits.frames)

        obs = runtime.observe(["overhead", "wrist_cam"])
        imgs = {img.sensor: img for img in obs.images}
        assert set(imgs) == {"overhead", "wrist_cam"}
        assert imgs["overhead"].camera_pose is not None
        assert imgs["overhead"].camera_pose.position_m == pytest.approx([0.6, -0.3, 0.55], abs=1e-4)
        assert imgs["wrist_cam"].camera_pose is not None
        assert imgs["wrist_cam"].camera_pose.frame_id == "world"

