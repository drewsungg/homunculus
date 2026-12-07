"""Tests for Slice 2: early settled-stall, smooth/relative/grasp CLI, verbatim targets, OperationSpec, and service."""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
import subprocess
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from conftest import CLIENT, OPERATOR, ManualClock, serving

from homunculus.backends.fake import FakeBackend
from homunculus.cli import main as cli_main
from homunculus.client import RobotClient, TargetStore
from homunculus.grasp import GraspJudge, GripperGraspLimits
from homunculus.journal import Journal
from homunculus.models import (
    GoalSubmit,
    JointLimit,
    JointTrajectoryGoal,
    JointTrajectoryLimits,
    ManagementRequest,
    OperationSpec,
    ProfileBinding,
    ServiceLimits,
    SessionOpen,
    TrajectoryPoint,
)
from homunculus.profiles import ActivityStatus, TrajectoryJudge
from homunculus.runtime import BackendFacts, Clock, Feedback, GoalCommand, Runtime, StartupError, SystemClock
from homunculus.server import Service, load_backends
from homunculus.smooth import JointSmoothGoal, JointSmoothLimits, SmoothJudge, SmoothPlan, _Quintic


@dataclass(frozen=True)
class _ActiveGrasp:
    activity_id: str
    judge: GraspJudge


class HardwareLikeArm(FakeBackend):
    """Fake arm with smooth, gripper.grasp/1 (holding squeeze preload), and live torque.off/on ops."""

    def __init__(self, clock: Clock, *, object_width_m: float = 0.035) -> None:
        super().__init__("arm", clock, smooth=True)
        self.object_width_m = object_width_m
        self.torque_enabled = True
        self._active_grasp: _ActiveGrasp | None = None
        self._holding_squeeze = False

    def describe(self) -> BackendFacts:
        facts = super().describe()
        grasp_binding = ProfileBinding(
            profile="gripper.grasp/1",
            target="gripper",
            role="gripper",
            resources=["gripper"],
            modes=["goal"],
            controller="fake_gripper_position",
            assistance="closes until contact and retains squeezing preload",
            stop_deadline_wall_s=0.5,
            limits=GripperGraspLimits(
                profile="gripper.grasp/1",
                max_width_m=0.08,
                empty_width_m=0.005,
                still_tolerance_m=0.001,
                settle_time_s=0.1,
            ),
        )
        facts.bindings = [*facts.bindings, grasp_binding]
        facts.management = [
            *facts.management,
            OperationSpec(name="torque.off", scope="live"),
            OperationSpec(name="torque.on", scope="live"),
        ]
        return facts

    def apply(self, activity_id: str, contract: GoalCommand) -> None:
        if isinstance(contract.judge, GraspJudge):
            self._holding_squeeze = True
            self._active_grasp = _ActiveGrasp(activity_id, contract.judge)
            return
        if contract.resources == ["gripper"]:
            self._holding_squeeze = False
        super().apply(activity_id, contract)

    def stop(self, resources: Sequence[str]) -> None:
        if "gripper" in resources:
            self._active_grasp = None
        super().stop(resources)

    def manage(self, operation: str, parameters: dict[str, Any]) -> dict[str, Any]:
        if operation == "torque.off":
            self.torque_enabled = False
            return {"torque_enabled": False}
        if operation == "torque.on":
            self.torque_enabled = True
            return {"torque_enabled": True}
        return super().manage(operation, parameters)

    def advance(self) -> Feedback:
        prev_time = self._time
        fb = super().advance()
        dt = max(0.0, self._time - prev_time)
        gripper = self._groups["gripper"]
        if self._active_grasp is not None:
            floor = self.object_width_m
            jaw = gripper.positions["jaw"]
            step = min(0.15 * dt, max(0.0, jaw - floor))
            gripper.positions["jaw"] = jaw - step
            gripper.velocities["jaw"] = -step / dt if dt > 0 else 0.0
            status = self._active_grasp.judge.update(gripper.positions["jaw"], dt)
            fb.activities[self._active_grasp.activity_id] = status
            fb.samples["gripper"].values["positions"]["jaw"] = gripper.positions["jaw"]
            fb.samples["gripper"].values["width_m"] = gripper.positions["jaw"]
            if status.phase == "done":
                self._active_grasp = None
                # Keep squeezing preload below measured jaw position so grip is never relaxed!
                gripper.hold["jaw"] = 0.0
            elif status.phase == "failed":
                self._active_grasp = None
        if self._holding_squeeze:
            fb.holding["gripper"] = {"jaw": 0.0}
        return fb


def test_drooping_joint_fails_early_with_settled_outside_tolerance_on_both_judges() -> None:
    joint_limit = JointLimit(
        name="elbow_flex", unit="rad", min_position=-2.0, max_position=2.0, max_velocity=2.0, max_acceleration=6.0
    )
    traj_limits = JointTrajectoryLimits(
        profile="joints.trajectory/1",
        joints=[joint_limit],
        max_points=16,
        max_duration_s=30.0,
        start_position_tolerance=0.05,
        start_velocity_tolerance=0.1,
        path_tolerance=0.25,
        goal_tolerance=0.08,
        settle_velocity=0.08,
        settle_time_s=0.2,
        max_settle_wait_s=1.5,
    )
    traj_action = JointTrajectoryGoal(
        profile="joints.trajectory/1",
        target="arm",
        joints=["elbow_flex"],
        points=[
            TrajectoryPoint(time_s=0.0, positions=[0.0], velocities=[0.0]),
            TrajectoryPoint(time_s=1.0, positions=[-0.65], velocities=[0.0]),
        ],
        path_tolerance=0.25,
        goal_tolerance=0.08,
    )
    traj_judge = TrajectoryJudge(traj_action, traj_limits)

    # Droops 0.098 rad short of -0.65 (at -0.552), zero velocity after t=1.0s.
    elapsed, dt = 0.0, 0.05
    status: ActivityStatus | None = None
    while elapsed < 10.0:
        elapsed += dt
        ref, _ = traj_judge.reference(elapsed)
        measured = max(ref[0], -0.552)
        vel = 0.0 if elapsed >= 1.0 else -0.5
        status = traj_judge.update(elapsed, [measured], [vel], dt)
        if status.phase in ("done", "failed"):
            break
    assert status is not None
    assert status.phase == "failed"
    assert status.error == "settled_outside_tolerance"
    assert math.isclose(status.measurements["final_error"]["elbow_flex"], 0.098, abs_tol=1e-6)
    assert 2.4 <= elapsed <= 2.7  # ~ duration (1.0) + max_settle_wait_s (1.5), NOT 30s!

    # Same early settled-stall verdict on SmoothJudge.
    smooth_limits = JointSmoothLimits(
        profile="joints.smooth/1",
        joints=[joint_limit],
        max_duration_s=30.0,
        start_position_tolerance=0.05,
        path_tolerance=0.25,
        goal_tolerance=0.08,
        settle_velocity=0.08,
        settle_time_s=0.2,
        max_settle_wait_s=1.5,
    )
    smooth_action = JointSmoothGoal(
        profile="joints.smooth/1",
        target="arm",
        positions={"elbow_flex": -0.65},
        path_tolerance=0.25,
        goal_tolerance=0.08,
    )
    plan = SmoothPlan(
        joints=("elbow_flex",),
        duration_s=1.0,
        curves=(_Quintic.fit(0.0, 0.0, 0.0, -0.65, 1.0),),
    )
    smooth_judge = SmoothJudge(smooth_action, smooth_limits, plan)
    elapsed = 0.0
    status = None
    while elapsed < 10.0:
        elapsed += dt
        ref, _ = smooth_judge.reference(elapsed)
        measured = max(ref[0], -0.552)
        vel = 0.0 if elapsed >= 1.0 else -0.5
        status = smooth_judge.update(elapsed, [measured], [vel], dt)
        if status.phase in ("done", "failed"):
            break
    assert status is not None
    assert status.phase == "failed"
    assert status.error == "settled_outside_tolerance"
    assert math.isclose(status.measurements["final_error"]["elbow_flex"], 0.098, abs_tol=1e-6)
    assert 2.4 <= elapsed <= 2.7


def test_live_operation_preserves_context_and_session_while_context_reset_rotates(tmp_path: Path) -> None:
    clock = ManualClock()
    with (
        Journal(tmp_path / "j.sqlite", "boot-ops") as journal,
        HardwareLikeArm(clock) as backend,
    ):
        runtime = Runtime("arm-real", backend, journal, boot_id="boot-ops", clock=clock)
        ctx0 = runtime.describe().context_id
        session = runtime.open_session(CLIENT, SessionOpen(request_id="s1", context_id=ctx0))

        # Live operation (torque.off) must NOT rotate context_id or revoke the active session.
        op = runtime.manage(
            OPERATOR,
            ManagementRequest(request_id="m1", context_id=ctx0, operation="torque.off"),
        )
        clock.t += 0.02
        runtime.tick()
        done_op = runtime.operation(op.operation_id)
        assert done_op.state == "succeeded"
        assert done_op.new_context_id is None
        assert runtime.describe().context_id == ctx0
        assert runtime.describe().session.held is True

        # Submitting a goal in the SAME session still succeeds!
        goal = runtime.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="g1",
                session_id=session.session_id,
                context_id=ctx0,
                action=JointSmoothGoal(profile="joints.smooth/1", target="arm", positions={"joint1": 0.6}),
            ),
        )
        assert goal.state == "accepted"
        clock.t += 0.02
        runtime.tick()
        journal.flush()
        for _ in range(5):
            clock.t += 0.02
            runtime.tick()
        assert runtime.goal(goal.goal_id).state == "executing"

        # Running a live op (torque.on) WHILE a goal is executing must actually stop the backend motion!
        pos_at_interrupt = runtime.observe().samples["arm"].values["positions"]["joint1"]
        live_interrupt = runtime.manage(
            OPERATOR,
            ManagementRequest(request_id="m1b", context_id=ctx0, operation="torque.on"),
        )
        clock.t += 0.02
        runtime.tick()
        assert runtime.operation(live_interrupt.operation_id).state == "succeeded"
        assert runtime.goal(goal.goal_id).state == "interrupted"
        assert runtime.describe().context_id == ctx0
        assert runtime.describe().session.held is True
        # Advance several ticks and confirm the interrupted motion really stopped (does not keep moving to 0.6).
        for _ in range(25):
            clock.t += 0.02
            runtime.tick()
        pos_after = runtime.observe().samples["arm"].values["positions"]["joint1"]
        assert abs(pos_after - pos_at_interrupt) < 0.05
        assert pos_after < 0.4

        # Context-reset operation (world.reset) MUST rotate context_id and revoke the session.
        reset_op = runtime.manage(
            OPERATOR,
            ManagementRequest(request_id="m2", context_id=ctx0, operation="world.reset"),
        )
        clock.t += 0.02
        runtime.tick()
        done_reset = runtime.operation(reset_op.operation_id)
        assert done_reset.state == "succeeded"
        assert done_reset.new_context_id is not None and done_reset.new_context_id != ctx0
        assert runtime.describe().session.held is False


def test_cli_verbatim_target_smooth_relative_grasp_and_describe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path / "home"))
    with (
        Journal(tmp_path / "journal.sqlite", "boot-cli2") as journal,
        HardwareLikeArm(SystemClock(), object_width_m=0.035) as backend,
    ):
        runtime = Runtime("arm-real", backend, journal, boot_id="boot-cli2")
        service = Service(
            {"arm-real": runtime},
            {"client-token": CLIENT, "operator-token": OPERATOR},
            "boot-cli2",
            ServiceLimits(),
        )
        with serving(service) as url:
            assert cli_main(["connect", url, "--token", "client-token", "--operator-token", "operator-token"]) == 0
            capsys.readouterr()

            # Verbatim target name: arm-real stays arm-real (NOT arm:real).
            assert cli_main(["use", "arm-real"]) == 0
            capsys.readouterr()

            # describe pretty-prints joints.smooth/1 and gripper.grasp/1 cleanly (no raw dict dumps).
            assert cli_main(["describe"]) == 0
            desc_out = capsys.readouterr().out
            assert "auto-timed C2 quintic" in desc_out
            assert "empty <=" in desc_out
            assert "{'name':" not in desc_out

            assert cli_main(["session", "open"]) == 0
            capsys.readouterr()

            # Omitting --duration auto-selects joints.smooth/1.
            assert cli_main(["--json", "goal", "joints", "joint1=0.3", "--speed-scale", "0.8", "--wait"]) == 0
            g1 = json.loads(capsys.readouterr().out)
            assert g1["state"] == "succeeded"
            assert g1["contract"]["action"]["profile"] == "joints.smooth/1"

            # --relative adds delta to current measured joint position.
            assert cli_main(["--json", "goal", "joints", "joint1=0.2", "--relative", "--wait"]) == 0
            g2 = json.loads(capsys.readouterr().out)
            assert g2["state"] == "succeeded"
            assert math.isclose(g2["contract"]["action"]["positions"]["joint1"], 0.5, abs_tol=1e-2)

            # Inline += / -= works without --relative too.
            assert cli_main(["--json", "goal", "joints", "joint1-=0.1", "--goal-tolerance", "0.01", "--wait"]) == 0
            g3 = json.loads(capsys.readouterr().out)
            assert g3["state"] == "succeeded"
            assert math.isclose(g3["contract"]["action"]["positions"]["joint1"], 0.4, abs_tol=1e-2)

            # goal grasp closes onto object (0.035 m) and holds squeezing preload (target jaw=0.0).
            assert cli_main(["--json", "goal", "grasp", "--min-width", "0.01", "--max-width", "0.06", "--wait"]) == 0
            grasp = json.loads(capsys.readouterr().out)
            assert grasp["state"] == "succeeded"
            assert math.isclose(grasp["result"]["measurements"]["width_m"], 0.035, abs_tol=0.002)
            assert grasp["retained"]["target"]["jaw"] == 0.0

            # Live management operation keeps session active!
            assert cli_main(["--json", "manage", "torque.off"]) == 0
            op = json.loads(capsys.readouterr().out)
            assert op["state"] == "succeeded"
            assert op["new_context_id"] is None
            with RobotClient(TargetStore().get("arm-real")) as client:
                assert client.describe().session.held is True


@pytest.fixture
def running_service(tmp_path: Path) -> Iterator[tuple[Path, dict[str, str], dict[str, Any]]]:
    env = {**os.environ, "HOMUNCULUS_HOME": str(tmp_path / "home")}
    svc_home = tmp_path / "custom-svc"
    cmd = [sys.executable, "-m", "homunculus.cli"]
    start = subprocess.run(
        [*cmd, "--json", "service", "start", "--backend", "fake", "--home", str(svc_home)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    started = json.loads(start.stdout)
    try:
        yield svc_home, env, started
    finally:
        stop = subprocess.run(
            [*cmd, "--json", "service", "stop", "--home", str(svc_home)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert json.loads(stop.stdout)["stopped"] is True


def test_service_daemon_start_status_stop(
    running_service: tuple[Path, dict[str, str], dict[str, Any]],
) -> None:
    svc_home, env, started = running_service
    cmd = [sys.executable, "-m", "homunculus.cli"]
    assert set(started["targets"]) == {"fake:arm", "fake:g1"}
    status_proc = subprocess.run(
        [*cmd, "--json", "service", "status", "--home", str(svc_home)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(status_proc.stdout)["running"] is True
    desc_proc = subprocess.run([*cmd, "--json", "describe"], env=env, capture_output=True, text=True, check=True)
    assert json.loads(desc_proc.stdout)["robot_id"] in {"fake:arm", "fake:g1"}


def test_load_backends_discovers_entry_points_without_shadowing_builtins(monkeypatch: pytest.MonkeyPatch) -> None:
    eps = [
        importlib.metadata.EntryPoint(
            name="custom_arm", value="homunculus.backends.fake:robots", group="homunculus.backends"
        ),
        importlib.metadata.EntryPoint(name="fake", value="nonexistent.module:robots", group="homunculus.backends"),
    ]
    monkeypatch.setattr(
        importlib.metadata, "entry_points", lambda *, group=None: eps if group == "homunculus.backends" else []
    )

    loaded = load_backends("custom_arm", {"smooth": "true"})
    try:
        assert "fake:arm" in loaded
    finally:
        for backend in loaded.values():
            backend.close()

    # Built-in names cannot be shadowed by installed entry points.
    builtin = load_backends("fake", {})
    try:
        assert "fake:arm" in builtin
    finally:
        for backend in builtin.values():
            backend.close()

    with pytest.raises(StartupError, match="custom_arm"):
        load_backends("unknown_robot", {})
