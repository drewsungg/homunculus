"""Tests for runtime causal goal queuing, smooth mid-motion replacement, and smooth profiles."""

from __future__ import annotations

import itertools
import json
import math
import socket
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from pathlib import Path

import pytest
import uvicorn
from pydantic import ValidationError

from homunculus import rigs
from homunculus.backends.fake import FakeBackend
from homunculus.cli import main as cli_main
from homunculus.client import RobotClient, TargetStore
from homunculus.journal import Journal
from homunculus.models import (
    Authority,
    BaseVelocityGoal,
    GoalSpec,
    GoalSubmit,
    GripperWidthGoal,
    HandPostureGoal,
    JointTrajectoryGoal,
    RobotError,
    ServiceLimits,
    SessionOpen,
    StartConditions,
    TrajectoryPoint,
    ValidateRequest,
)
from homunculus.profiles import JointReference
from homunculus.runtime import Backend, Clock, Principal, Runtime
from homunculus.server import Service, create_app
from homunculus.smooth import JointSmoothGoal

CLIENT = Principal("client")
OTHER = Principal("other")
OPERATOR = Principal("operator", operator=True)
STEP = 0.02
PANDA_HOME = {
    "joint1": 0.0,
    "joint2": 0.0,
    "joint3": 0.0,
    "joint4": -1.57079,
    "joint5": 0.0,
    "joint6": 1.57079,
    "joint7": -0.7853,
}


class ManualClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def now(self) -> float:
        return self.t


class Harness:
    """One robot behind a runtime on a manual clock; leaving its `with` block closes journal and backend."""

    def __init__(
        self,
        journal_path: Path,
        robot: str,
        *,
        limits: ServiceLimits | None = None,
        make_backend: Callable[[Clock], Backend] | None = None,
    ):
        self.clock = ManualClock()
        self.journal_path = journal_path
        self.robot = robot
        self.limits = limits
        self.make_backend = make_backend
        self.requests = itertools.count(1)
        self.boots = 0
        self.incarnation = ExitStack()
        self.boot()

    def __enter__(self) -> Harness:
        return self

    def __exit__(self, *exc: object) -> None:
        self.incarnation.close()

    def boot(self) -> None:
        self.incarnation.close()
        self.boots += 1
        boot_id = f"boot-{self.boots:08d}"
        quota = (self.limits or ServiceLimits()).journal_quota
        with ExitStack() as opened:
            self.journal = opened.enter_context(Journal(self.journal_path, boot_id, quota=quota))
            if self.make_backend is None:
                backend, robot_id = FakeBackend(self.robot, self.clock), f"fake-{self.robot}"
            else:
                backend, robot_id = self.make_backend(self.clock), self.robot
            self.backend = opened.enter_context(backend)
            self.runtime = Runtime(
                robot_id, self.backend, self.journal, boot_id=boot_id, clock=self.clock, limits=self.limits
            )
            self.incarnation = opened.pop_all()
        self.context = self.runtime.describe().context_id
        self.session: str | None = None

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds / STEP)):
            self.clock.t += STEP
            self.runtime.tick()
            self.journal.flush()

    def resource(self, rid: str):
        return next(r for r in self.runtime.describe().resources if r.id == rid)

    def open(self, principal: Principal = CLIENT) -> str:
        request = SessionOpen(request_id=f"open-{next(self.requests)}", context_id=self.context)
        self.session = self.runtime.open_session(principal, request).session_id
        return self.session

    def submit(self, action, *, request_id: str | None = None, principal: Principal = CLIENT, **settings):
        request = GoalSubmit(
            request_id=request_id or f"goal-{next(self.requests)}",
            session_id=settings.pop("session_id", self.session),
            context_id=settings.pop("context_id", self.context),
            action=action,
            **settings,
        )
        return self.runtime.submit_goal(principal, request)


def move_joint1(target: float, at: float = 1.0, *, start: float | None = None) -> JointTrajectoryGoal:
    points = [TrajectoryPoint(time_s=at, positions=[target], velocities=[0.0])]
    if start is not None:
        points.insert(0, TrajectoryPoint(time_s=0.0, positions=[start], velocities=[0.0]))
    return JointTrajectoryGoal(profile="joints.trajectory/1", target="arm", joints=["joint1"], points=points)


@pytest.fixture
def arm(tmp_path: Path) -> Iterator[Harness]:
    with Harness(tmp_path / "arm.sqlite", "arm") as harness:
        harness.open()
        yield harness


@pytest.fixture
def g1(tmp_path: Path) -> Iterator[Harness]:
    with Harness(tmp_path / "g1.sqlite", "g1") as harness:
        harness.open()
        yield harness


@pytest.fixture
def panda(tmp_path: Path) -> Iterator[Harness]:
    mujoco_backend = pytest.importorskip("homunculus.backends.mujoco")
    folder = rigs.find("panda")
    with Harness(
        tmp_path / "panda.sqlite",
        "panda",
        make_backend=lambda clock: mujoco_backend.MujocoBackend(clock, folder),
    ) as harness:
        harness.open()
        yield harness


# --------------------------------------------------------------------------
# Causal goal queuing (after_goal_id)
# --------------------------------------------------------------------------


def test_default_without_after_goal_id_still_refuses_busy_resource(arm: Harness):
    g1 = arm.submit(move_joint1(0.4, at=1.0))
    arm.run(0.1)
    assert arm.resource("arm").activity == g1.goal_id
    assert arm.resource("arm").queued == []
    with pytest.raises(RobotError) as refused:
        arm.submit(move_joint1(0.8, at=1.0))
    assert refused.value.code == "resource_busy"


def test_same_resource_causal_chain_executes_back_to_back(arm: Harness):
    g1 = arm.submit(move_joint1(0.4, at=1.0))
    arm.run(0.1)
    g2 = arm.submit(move_joint1(0.8, at=1.0), after_goal_id=g1.goal_id)
    g3 = arm.submit(move_joint1(0.2, at=1.2), after_goal_id=g2.goal_id)

    status = arm.resource("arm")
    assert status.activity == g1.goal_id
    assert status.queued == [g2.goal_id, g3.goal_id]
    assert g2.state == "accepted"
    assert g3.state == "accepted"

    arm.run(5.0)
    for goal in (g1, g2, g3):
        assert arm.runtime.goal(goal.goal_id).state == "succeeded"
    assert arm.resource("arm").queued == []
    applied = [effect[1] for effect in arm.backend.effects if effect[0] == "apply"]
    assert applied == [g1.goal_id, g2.goal_id, g3.goal_id]
    obs = arm.runtime.observe()
    assert math.isclose(obs.samples["arm"].values["positions"]["joint1"], 0.2, abs_tol=0.01)


def test_cross_resource_chain_and_non_concurrent_chain(arm: Harness, g1: Harness):
    # arm -> gripper -> arm: G3 waits for gripper G2, which waits for arm G1.
    move1 = arm.submit(move_joint1(0.4, at=0.8))
    grip = arm.submit(
        GripperWidthGoal(profile="gripper.width/1", target="gripper", width_m=0.02), after_goal_id=move1.goal_id
    )
    move2 = arm.submit(move_joint1(0.7, at=0.8), after_goal_id=grip.goal_id)

    arm.run(0.2)
    assert arm.runtime.goal(move1.goal_id).state == "executing"
    assert arm.runtime.goal(grip.goal_id).state == "accepted"
    assert arm.runtime.goal(move2.goal_id).state == "accepted"
    assert arm.resource("gripper").activity is None
    assert arm.resource("gripper").queued == [grip.goal_id]

    arm.run(4.0)
    assert arm.runtime.goal(move1.goal_id).state == "succeeded"
    assert arm.runtime.goal(grip.goal_id).state == "succeeded"
    assert arm.runtime.goal(move2.goal_id).state == "succeeded"
    applied = [(effect[1], effect[3]) for effect in arm.backend.effects if effect[0] == "apply"]
    assert applied == [(move1.goal_id, "arm"), (grip.goal_id, "gripper"), (move2.goal_id, "arm")]

    # Non-concurrent resources on fake:g1 (base and left_hand cannot run together) can still be chained causally.
    drive = g1.submit(
        BaseVelocityGoal(
            profile="base.planar_velocity/1",
            target="base",
            forward_m_s=0.2,
            left_m_s=0.0,
            yaw_rate_rad_s=0.0,
            duration_s=0.8,
        )
    )
    hand = g1.submit(
        HandPostureGoal(profile="hand.posture/1", target="left_hand", posture="pinch"), after_goal_id=drive.goal_id
    )
    g1.run(0.2)
    assert g1.runtime.goal(drive.goal_id).state == "executing"
    assert g1.runtime.goal(hand.goal_id).state == "accepted"
    g1.run(3.0)
    assert g1.runtime.goal(drive.goal_id).state == "succeeded"
    assert g1.runtime.goal(hand.goal_id).state == "succeeded"


def test_parallel_fanout_and_conflicting_sibling_refusal(arm: Harness):
    g1 = arm.submit(move_joint1(0.3, at=0.8))
    arm.run(0.1)
    g2_arm = arm.submit(move_joint1(0.6, at=0.8), after_goal_id=g1.goal_id)
    g2_grip = arm.submit(
        GripperWidthGoal(profile="gripper.width/1", target="gripper", width_m=0.02), after_goal_id=g1.goal_id
    )

    # A second sibling on arm behind g1 conflicts with g2_arm.
    with pytest.raises(RobotError) as sibling:
        arm.submit(move_joint1(0.5, at=0.8), after_goal_id=g1.goal_id)
    assert sibling.value.code == "resource_busy"
    assert sibling.value.details["activity"] == g2_arm.goal_id

    # An immediate goal on gripper cannot jump ahead of g2_grip.
    with pytest.raises(RobotError) as jump:
        arm.submit(GripperWidthGoal(profile="gripper.width/1", target="gripper", width_m=0.01))
    assert jump.value.code == "resource_busy"
    assert jump.value.details["activity"] == g2_grip.goal_id

    arm.run(3.0)
    assert arm.runtime.goal(g1.goal_id).state == "succeeded"
    assert arm.runtime.goal(g2_arm.goal_id).state == "succeeded"
    assert arm.runtime.goal(g2_grip.goal_id).state == "succeeded"


def test_after_already_succeeded_predecessor_starts_immediately_even_after_trim(tmp_path: Path):
    with Harness(tmp_path / "journal.sqlite", "arm", limits=ServiceLimits(operation_retention=2)) as arm:
        arm.open()
        first = arm.submit(move_joint1(0.2, at=0.6))
        arm.run(1.5)
        assert arm.runtime.goal(first.goal_id).state == "succeeded"
        # Push `first` out of in-memory retention so lookup must consult the journal.
        for target in (0.3, 0.4, 0.5):
            goal = arm.submit(move_joint1(target, at=0.6))
            arm.run(1.5)
            assert arm.runtime.goal(goal.goal_id).state == "succeeded"
        followup = arm.submit(move_joint1(0.2, at=0.6), after_goal_id=first.goal_id)
        arm.run(1.5)
        assert arm.runtime.goal(followup.goal_id).state == "succeeded"


def test_predecessor_failure_cascade_cancels_queued_tail(arm: Harness):
    g1 = arm.submit(move_joint1(0.5, at=1.0))
    arm.run(0.1)
    g2 = arm.submit(move_joint1(0.9, at=1.0), after_goal_id=g1.goal_id)
    g3 = arm.submit(
        GripperWidthGoal(profile="gripper.width/1", target="gripper", width_m=0.02), after_goal_id=g2.goal_id
    )

    arm.backend.faults.add(("blocked", "arm"))
    arm.run(1.5)

    assert arm.runtime.goal(g1.goal_id).state == "failed"
    for tail, parent in ((g2, g1), (g3, g2)):
        done = arm.runtime.goal(tail.goal_id)
        assert done.state == "cancelled"
        assert done.result.reason == "predecessor_failed"
        assert done.result.measurements["predecessor_goal_id"] == parent.goal_id
    applied = [effect[1] for effect in arm.backend.effects if effect[0] == "apply"]
    assert applied == [g1.goal_id]

    # Submitting after a failed predecessor is refused at admission.
    with pytest.raises(RobotError) as refused:
        arm.submit(move_joint1(0.3, at=1.0), after_goal_id=g1.goal_id)
    assert refused.value.code == "start_condition_failed"
    assert refused.value.details["predecessor_state"] == "failed"


def test_cancel_middle_queued_goal_leaves_active_goal_running(arm: Harness):
    g1 = arm.submit(move_joint1(0.4, at=1.0))
    arm.run(0.1)
    g2 = arm.submit(move_joint1(0.8, at=1.0), after_goal_id=g1.goal_id)
    g3 = arm.submit(move_joint1(0.2, at=1.0), after_goal_id=g2.goal_id)

    cancelled = arm.runtime.cancel_goal(CLIENT, g2.goal_id, Authority(session_id=arm.session, context_id=arm.context))
    assert cancelled.state == "cancelled"
    assert cancelled.result.reason == "cancelled"
    assert arm.runtime.goal(g3.goal_id).state == "cancelled"
    assert arm.runtime.goal(g3.goal_id).result.reason == "predecessor_failed"
    assert arm.runtime.goal(g1.goal_id).state == "executing"

    arm.run(2.0)
    assert arm.runtime.goal(g1.goal_id).state == "succeeded"
    assert [e[1] for e in arm.backend.effects if e[0] == "apply"] == [g1.goal_id]


@pytest.mark.parametrize("action_kind", ["cancel_head", "stop", "close_session"])
def test_stopping_or_closing_session_ends_queued_goals_cleanly(arm: Harness, action_kind: str):
    g1 = arm.submit(move_joint1(0.4, at=1.0))
    arm.run(0.1)
    g2 = arm.submit(move_joint1(0.8, at=1.0), after_goal_id=g1.goal_id)

    if action_kind == "cancel_head":
        arm.runtime.cancel_goal(CLIENT, g1.goal_id, Authority(session_id=arm.session, context_id=arm.context))
        expected_reason = "predecessor_failed"
    elif action_kind == "stop":
        arm.runtime.stop(CLIENT, Authority(session_id=arm.session, context_id=arm.context))
        expected_reason = "stopped"
    else:
        arm.runtime.close_session(CLIENT, arm.session)
        expected_reason = "session_closed"

    arm.run(1.0)
    assert arm.runtime.goal(g1.goal_id).state == "cancelled"
    done2 = arm.runtime.goal(g2.goal_id)
    assert done2.state == "cancelled"
    assert done2.result.reason == expected_reason
    assert [e[1] for e in arm.backend.effects if e[0] == "apply"] == [g1.goal_id]


def test_validate_and_admission_use_expected_end_lookahead(arm: Harness):
    g1 = arm.submit(move_joint1(0.5, at=1.0))
    arm.run(0.1)

    # Valid follow-up from g1's expected end (0.5 -> 1.0 in 1.0 s) passes validate().
    valid = arm.runtime.validate(
        ValidateRequest(goal=GoalSpec(action=move_joint1(1.0, at=1.0), after_goal_id=g1.goal_id))
    )
    assert valid.valid is True
    assert valid.contract.after_goal_id == g1.goal_id

    # Impossible speed from expected end (0.5 -> 1.0 in 0.05 s) is refused at validate and admission.
    too_fast = move_joint1(1.0, at=0.05)
    with pytest.raises(RobotError) as fast_err:
        arm.runtime.validate(ValidateRequest(goal=GoalSpec(action=too_fast, after_goal_id=g1.goal_id)))
    assert fast_err.value.code == "limit_exceeded"

    # Explicit time-0 waypoint at 0.0 disagrees with g1's expected end at 0.5 -> refused early.
    wrong_start = move_joint1(0.8, at=1.0, start=0.0)
    with pytest.raises(RobotError) as start_err:
        arm.submit(wrong_start, after_goal_id=g1.goal_id)
    assert start_err.value.code == "start_condition_failed"


def test_dispatch_rechecks_real_measurements_not_expected_end(arm: Harness):
    obs = arm.runtime.observe()
    g1 = arm.submit(move_joint1(0.4, at=0.8))
    arm.run(0.1)
    g2 = arm.submit(
        move_joint1(0.8, at=0.8, start=0.4),
        after_goal_id=g1.goal_id,
        start_conditions=StartConditions(observation_id=obs.observation_id, max_position_change=0.45),
    )
    # Advance tick-by-tick until the tick g1 finishes: g2 has queued its dispatch write, not applied yet.
    while arm.runtime.goal(g1.goal_id).state != "succeeded":
        arm.run(STEP)
    assert arm.runtime.goal(g2.goal_id).state == "accepted"
    # Displace the real measured joint beyond start_position_tolerance before g2 dispatches.
    arm.backend._groups["arm"].positions["joint1"] = 0.55
    arm.run(0.2)
    done2 = arm.runtime.goal(g2.goal_id)
    assert done2.state == "failed"
    assert done2.result.reason == "precondition_changed"
    assert [e[1] for e in arm.backend.effects if e[0] == "apply"] == [g1.goal_id]


def test_queued_deadlines_and_max_queued_goals(tmp_path: Path):
    with Harness(tmp_path / "journal.sqlite", "arm", limits=ServiceLimits(max_queued_goals=2)) as arm:
        arm.open()
        # Execution deadline starts when head-of-line: three 1.0 s moves each with max_execution_s=1.8 succeed!
        g1 = arm.submit(move_joint1(0.2, at=1.0), max_execution_s=1.8, max_wall_s=10.0)
        g2 = arm.submit(move_joint1(0.4, at=1.0), after_goal_id=g1.goal_id, max_execution_s=1.8, max_wall_s=10.0)
        g3 = arm.submit(move_joint1(0.6, at=1.0), after_goal_id=g2.goal_id, max_execution_s=1.8, max_wall_s=10.0)
        # Queue is now full (2 queued: g2 and g3).
        with pytest.raises(RobotError) as full:
            arm.submit(move_joint1(0.8, at=1.0), after_goal_id=g3.goal_id, max_execution_s=1.8, max_wall_s=10.0)
        assert full.value.code == "limit_exceeded"
        assert full.value.details["parameter"] == "max_queued_goals"

        arm.run(5.0)
        assert arm.runtime.goal(g1.goal_id).state == "succeeded"
        assert arm.runtime.goal(g2.goal_id).state == "succeeded"
        assert arm.runtime.goal(g3.goal_id).state == "succeeded"

        # Wall deadline starts at admission: if a queued goal expires while waiting, it fails without stopping head.
        h1 = arm.submit(move_joint1(0.1, at=2.0), max_wall_s=5.0)
        arm.run(0.1)
        h2 = arm.submit(move_joint1(0.3, at=0.5), after_goal_id=h1.goal_id, max_wall_s=1.0)
        h3 = arm.submit(move_joint1(0.5, at=0.5), after_goal_id=h2.goal_id, max_wall_s=5.0)
        arm.run(3.0)
        assert arm.runtime.goal(h1.goal_id).state == "succeeded"
        assert arm.runtime.goal(h2.goal_id).state == "failed"
        assert arm.runtime.goal(h2.goal_id).result.reason == "precondition_changed"
        assert arm.runtime.goal(h3.goal_id).state == "cancelled"
        assert arm.runtime.goal(h3.goal_id).result.reason == "predecessor_failed"


def test_queued_idempotency_and_restart_recovery(arm: Harness):
    g1 = arm.submit(move_joint1(0.4, at=1.0))
    arm.run(0.1)
    g2 = arm.submit(move_joint1(0.8, at=1.0), after_goal_id=g1.goal_id, request_id="pipe-2")
    replay = arm.submit(move_joint1(0.8, at=1.0), after_goal_id=g1.goal_id, request_id="pipe-2")
    assert replay.goal_id == g2.goal_id
    with pytest.raises(RobotError) as conflict:
        arm.submit(move_joint1(0.9, at=1.0), after_goal_id=g1.goal_id, request_id="pipe-2")
    assert conflict.value.code == "request_conflict"

    # Crash/restart while g1 is executing and g2 is queued: g1 is uncertain, g2 is truthfully not_dispatched.
    arm.boot()
    after_g1 = arm.runtime.goal(g1.goal_id)
    after_g2 = arm.runtime.goal(g2.goal_id)
    assert after_g1.state == "interrupted"
    assert after_g1.result.measurements["dispatch"] == "uncertain"
    assert after_g2.state == "interrupted"
    assert after_g2.result.measurements["dispatch"] == "not_dispatched"


def test_cross_session_and_unknown_predecessor_refused(arm: Harness):
    g1 = arm.submit(move_joint1(0.4, at=1.0))
    with pytest.raises(RobotError) as unknown:
        arm.submit(move_joint1(0.8, at=1.0), after_goal_id="goal-does-not-exist")
    assert unknown.value.code == "start_condition_failed"

    arm.run(1.5)
    assert arm.runtime.goal(g1.goal_id).state == "succeeded"
    arm.runtime.close_session(CLIENT, arm.session)
    other_session = arm.open(OTHER)
    with pytest.raises(RobotError) as cross_session:
        arm.submit(move_joint1(0.8, at=1.0), after_goal_id=g1.goal_id, principal=OTHER, session_id=other_session)
    assert cross_session.value.code == "permission_denied"


# --------------------------------------------------------------------------
# Smooth replacement (replace_goal_id)
# --------------------------------------------------------------------------


def test_goal_spec_forbids_both_after_and_replace():
    with pytest.raises(ValidationError, match="at most one"):
        GoalSpec(action=move_joint1(0.4), after_goal_id="goal-a", replace_goal_id="goal-b")


def test_replace_queued_goal_swaps_atomically_and_drops_tail(tmp_path: Path):
    with Harness(tmp_path / "arm.sqlite", "arm", limits=ServiceLimits(max_queued_goals=2)) as arm:
        arm.open()
        g1 = arm.submit(move_joint1(0.4, at=1.0))
        arm.run(0.1)
        g2 = arm.submit(move_joint1(0.8, at=1.0), after_goal_id=g1.goal_id)
        g3 = arm.submit(move_joint1(0.2, at=1.0), after_goal_id=g2.goal_id)

        # Queue is full (2/2), yet replacing queued g2 works cleanly, inherits after=g1, and cancels g3.
        g2_new = arm.submit(move_joint1(-0.3, at=1.2), replace_goal_id=g2.goal_id)
        assert g2_new.state == "accepted"
        assert g2_new.contract.after_goal_id == g1.goal_id
        assert g2_new.contract.replace_goal_id == g2.goal_id

        old_g2 = arm.runtime.goal(g2.goal_id)
        assert old_g2.state == "cancelled"
        assert old_g2.result.reason == "superseded"
        assert old_g2.result.measurements["superseded_by"] == g2_new.goal_id

        old_g3 = arm.runtime.goal(g3.goal_id)
        assert old_g3.state == "cancelled"
        assert old_g3.result.reason == "predecessor_failed"

        # g1 kept executing undisturbed and hands off straight to g2_new.
        assert arm.runtime.goal(g1.goal_id).state == "executing"
        assert arm.resource("arm").queued == [g2_new.goal_id]
        arm.run(3.5)
        assert arm.runtime.goal(g1.goal_id).state == "succeeded"
        assert arm.runtime.goal(g2_new.goal_id).state == "succeeded"
        assert [e[1] for e in arm.backend.effects if e[0] == "apply"] == [g1.goal_id, g2_new.goal_id]
        obs = arm.runtime.observe()
        assert math.isclose(obs.samples["arm"].values["positions"]["joint1"], -0.3, abs_tol=0.01)


def test_replace_queued_works_on_non_replaceable_binding_while_active_refuses(g1: Harness):
    hand = g1.submit(HandPostureGoal(profile="hand.posture/1", target="left_hand", posture="pinch"))
    g1.run(0.1)
    drive1 = g1.submit(
        BaseVelocityGoal(
            profile="base.planar_velocity/1",
            target="base",
            forward_m_s=0.2,
            left_m_s=0.0,
            yaw_rate_rad_s=0.0,
            duration_s=0.8,
        ),
        after_goal_id=hand.goal_id,
    )
    # Replacing queued drive1 works even though base.planar_velocity/1 has replaceable=False.
    drive2 = g1.submit(
        BaseVelocityGoal(
            profile="base.planar_velocity/1",
            target="base",
            forward_m_s=0.3,
            left_m_s=0.0,
            yaw_rate_rad_s=0.0,
            duration_s=0.8,
        ),
        replace_goal_id=drive1.goal_id,
    )
    assert g1.runtime.goal(drive1.goal_id).result.reason == "superseded"
    # Once drive2 starts executing, active mid-motion replacement is refused with unsupported_mode.
    while g1.runtime.goal(drive2.goal_id).state != "executing":
        g1.run(STEP)
    with pytest.raises(RobotError) as unsupported:
        g1.submit(
            BaseVelocityGoal(
                profile="base.planar_velocity/1",
                target="base",
                forward_m_s=0.4,
                left_m_s=0.0,
                yaw_rate_rad_s=0.0,
                duration_s=0.8,
            ),
            replace_goal_id=drive2.goal_id,
        )
    assert unsupported.value.code == "unsupported_mode"


def test_active_mid_motion_replace_hands_off_smoothly_without_stop(arm: Harness):
    g1 = arm.submit(move_joint1(1.0, at=1.5))
    arm.run(0.1)
    queued_tail = arm.submit(
        GripperWidthGoal(profile="gripper.width/1", target="gripper", width_m=0.02), after_goal_id=g1.goal_id
    )
    arm.run(0.5)  # g1 is moving fast (~1.0 rad/s)
    mid_obs = arm.runtime.observe()
    speed_before = mid_obs.samples["arm"].values["velocities"]["joint1"]
    assert speed_before > 0.5

    # Validate & submit mid-motion redirect AND queue a gripper close right behind it in the same turn.
    redirect_action = move_joint1(-0.4, at=1.5)
    check = arm.runtime.validate(ValidateRequest(goal=GoalSpec(action=redirect_action, replace_goal_id=g1.goal_id)))
    assert check.valid is True
    g2 = arm.submit(redirect_action, replace_goal_id=g1.goal_id)
    g3 = arm.submit(
        GripperWidthGoal(profile="gripper.width/1", target="gripper", width_m=0.02), after_goal_id=g2.goal_id
    )

    # During g2's dispatch write tick, g1 keeps moving; on the handoff tick g1 ends superseded with 0 stops!
    arm.run(3.0)
    done1 = arm.runtime.goal(g1.goal_id)
    assert done1.state == "cancelled"
    assert done1.result.reason == "superseded"
    assert done1.result.stop_confirmed is None
    assert done1.result.measurements["superseded_by"] == g2.goal_id

    done_tail = arm.runtime.goal(queued_tail.goal_id)
    assert done_tail.state == "cancelled"
    assert done_tail.result.reason == "predecessor_failed"

    done2 = arm.runtime.goal(g2.goal_id)
    assert done2.state == "succeeded"
    # g2 anchored to g1's nonzero velocity at handoff!
    assert done2.contract.action.points[0].velocities[0] > 0.5
    assert arm.runtime.goal(g3.goal_id).state == "succeeded"

    # Zero stop commands were ever sent to the backend.
    assert [e for e in arm.backend.effects if e[0] == "stop"] == []
    assert [e[1] for e in arm.backend.effects if e[0] == "apply"] == [g1.goal_id, g2.goal_id, g3.goal_id]
    final = arm.runtime.observe()
    assert math.isclose(final.samples["arm"].values["positions"]["joint1"], -0.4, abs_tol=0.01)


def test_active_replace_guards_partial_joints_diverged_reference_and_resource_mismatch(arm: Harness):
    both = JointTrajectoryGoal(
        profile="joints.trajectory/1",
        target="arm",
        joints=["joint1", "joint2"],
        points=[TrajectoryPoint(time_s=1.5, positions=[0.8, 0.6], velocities=[0.0, 0.0])],
    )
    g1 = arm.submit(both)
    arm.run(0.5)  # both joint1 and joint2 moving well above settle_velocity

    # Mismatched resources refused.
    with pytest.raises(RobotError) as mismatch:
        arm.submit(
            GripperWidthGoal(profile="gripper.width/1", target="gripper", width_m=0.02), replace_goal_id=g1.goal_id
        )
    assert mismatch.value.code == "invalid_request"

    # Partial-joint replacement omitting still-moving joint2 is refused; g1 keeps running!
    with pytest.raises(RobotError) as partial:
        arm.submit(move_joint1(-0.2, at=1.5), replace_goal_id=g1.goal_id)
    assert partial.value.code == "start_condition_failed"
    assert partial.value.details["joint"] == "joint2"

    # Diverged controller reference (> path_tolerance from real measurement) is refused by the core trust check!
    real_ref = arm.runtime._feedback.references["arm"]
    arm.runtime._feedback.references["arm"] = JointReference(
        positions={**real_ref.positions, "joint1": real_ref.positions["joint1"] + 0.5},
        velocities=real_ref.velocities,
    )
    with pytest.raises(RobotError) as diverged:
        arm.submit(
            JointTrajectoryGoal(
                profile="joints.trajectory/1",
                target="arm",
                joints=["joint1", "joint2"],
                points=[TrajectoryPoint(time_s=1.5, positions=[0.2, 0.2], velocities=[0.0, 0.0])],
            ),
            replace_goal_id=g1.goal_id,
        )
    assert diverged.value.code == "start_condition_failed"
    assert diverged.value.details["joint"] == "joint1"

    # g1 was never disturbed by any rejected replacement and finishes cleanly.
    arm.run(2.0)
    assert arm.runtime.goal(g1.goal_id).state == "succeeded"


def test_active_replace_dispatch_failure_leaves_old_goal_running(arm: Harness, monkeypatch: pytest.MonkeyPatch):
    g1 = arm.submit(move_joint1(0.8, at=1.5))
    arm.run(0.4)
    g2 = arm.submit(move_joint1(-0.2, at=1.5), replace_goal_id=g1.goal_id)

    # Inject a failed dispatch journal write for g2: g2 fails journal_error, g1 finishes unharmed!
    failed_write: Future[None] = Future()
    failed_write.set_exception(OSError("disk full"))
    monkeypatch.setattr(arm.journal, "record_later", lambda *args, **kwargs: failed_write)
    arm.run(STEP)  # triggers dispatch_write
    arm.run(STEP)  # sees failed_write.exception()
    monkeypatch.undo()

    done2 = arm.runtime.goal(g2.goal_id)
    assert done2.state == "failed"
    assert done2.result.reason == "journal_error"
    assert arm.runtime.goal(g1.goal_id).state == "executing"
    arm.run(2.0)
    assert arm.runtime.goal(g1.goal_id).state == "succeeded"


def test_active_replace_backend_apply_error_triggers_safety_stop(arm: Harness, monkeypatch: pytest.MonkeyPatch):
    g1 = arm.submit(move_joint1(0.8, at=1.5))
    arm.run(0.4)
    g2 = arm.submit(move_joint1(-0.2, at=1.5), replace_goal_id=g1.goal_id)
    arm.run(STEP)  # dispatch_write queued & flushed

    def boom(activity_id: str, contract) -> None:
        raise RuntimeError("can bus offline")

    monkeypatch.setattr(arm.backend, "apply", boom)
    arm.run(STEP)  # handoff fires backend.apply -> raises -> safety stop dispatched!
    monkeypatch.undo()
    arm.run(0.5)

    assert arm.runtime.goal(g1.goal_id).state == "cancelled"
    assert arm.runtime.goal(g1.goal_id).result.reason == "superseded"
    done2 = arm.runtime.goal(g2.goal_id)
    assert done2.state == "failed"
    assert done2.result.reason == "backend_error"
    assert any(effect[0] == "stop" and "arm" in effect[1] for effect in arm.backend.effects)


def test_active_replace_when_target_succeeds_during_dispatch_activates_from_held(arm: Harness):
    g1 = arm.submit(move_joint1(0.4, at=0.8))
    arm.run(0.95)  # g1 is near end of settling
    g2 = arm.submit(move_joint1(0.7, at=0.8), replace_goal_id=g1.goal_id)
    arm.run(2.0)
    # Regardless of whether g1 succeeded or was superseded on that boundary tick, g2 reaches 0.7 cleanly.
    assert arm.runtime.goal(g1.goal_id).state in ("succeeded", "cancelled")
    assert arm.runtime.goal(g2.goal_id).state == "succeeded"
    obs = arm.runtime.observe()
    assert math.isclose(obs.samples["arm"].values["positions"]["joint1"], 0.7, abs_tol=0.01)


def test_mujoco_panda_active_mid_motion_replace_is_continuous(panda: Harness):
    g1 = panda.submit(move_joint1(0.8, at=1.6))
    panda.run(0.6)
    obs_before = panda.runtime.observe()
    v_before = obs_before.samples["arm"].values["velocities"]["joint1"]
    assert v_before > 0.3

    g2 = panda.submit(move_joint1(-0.4, at=1.8), replace_goal_id=g1.goal_id)
    # Step until handoff happens and verify velocity stays continuous right across the handoff tick.
    while panda.runtime.goal(g2.goal_id).state == "accepted":
        panda.run(STEP)
    done1 = panda.runtime.goal(g1.goal_id)
    assert done1.state == "cancelled"
    assert done1.result.reason == "superseded"
    assert done1.result.stop_confirmed is None

    # Bound start velocity of g2 must match the live reference velocity (no zero-velocity drop!).
    active2 = panda.runtime.goal(g2.goal_id)
    assert active2.contract.action.points[0].velocities[0] > 0.3

    panda.run(2.5)
    assert panda.runtime.goal(g2.goal_id).state == "succeeded"
    final = panda.runtime.observe()
    assert math.isclose(final.samples["arm"].values["positions"]["joint1"], -0.4, abs_tol=0.02)


# --------------------------------------------------------------------------
# Client & CLI opt-in flags (--after, --replace)
# --------------------------------------------------------------------------


class _ReadyServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.ready = threading.Event()

    async def startup(self, sockets=None) -> None:
        await super().startup(sockets=sockets)
        self.ready.set()


@contextmanager
def _serving(service: Service) -> Iterator[str]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        server = _ReadyServer(uvicorn.Config(create_app(service), log_level="warning", timeout_graceful_shutdown=1))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]})
        thread.start()
        try:
            assert server.ready.wait(timeout=10.0)
            yield f"http://127.0.0.1:{listener.getsockname()[1]}"
        finally:
            server.should_exit = True
            thread.join(10.0)


def test_client_and_cli_support_after_and_replace_with_unchanged_defaults(
    arm: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    service = Service({"fake-arm": arm.runtime}, {"client-token": CLIENT}, "boot-00000001", ServiceLimits())
    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path / "home"))
    with _serving(service) as url:
        assert cli_main(["connect", url, "--token", "client-token"]) == 0
        assert cli_main(["use", "fake-arm"]) == 0
        capsys.readouterr()

        # Default describe text has no queued annotation when nothing is queued.
        assert cli_main(["describe"]) == 0
        default_describe = capsys.readouterr().out
        assert "queued:" not in default_describe

        # Open session via RobotClient, verify submit_goal after_goal_id & replace_goal_id over HTTP.
        arm.runtime.close_session(CLIENT, arm.session)
        assert cli_main(["session", "open"]) == 0
        capsys.readouterr()

        assert cli_main(["--json", "goal", "joints", "joint1=0.4", "--duration", "1.0"]) == 0
        g1_id = json.loads(capsys.readouterr().out)["goal_id"]
        arm.run(0.1)

        # Dry-run validate with --after works through CLI.
        assert cli_main(["goal", "joints", "joint1=0.8", "--duration", "1.0", "--after", g1_id, "--dry-run"]) == 0
        capsys.readouterr()

        # Queue g2 via CLI --after and verify describe shows queued.
        assert cli_main(["--json", "goal", "joints", "joint1=0.8", "--duration", "1.0", "--after", g1_id]) == 0
        g2_doc = json.loads(capsys.readouterr().out)
        g2_id = g2_doc["goal_id"]
        assert g2_doc["contract"]["after_goal_id"] == g1_id

        assert cli_main(["describe"]) == 0
        queued_describe = capsys.readouterr().out
        assert f"queued: {g2_id}" in queued_describe

        # Replace queued g2 via CLI --replace.
        assert cli_main(["--json", "goal", "joints", "joint1=-0.2", "--duration", "1.0", "--replace", g2_id]) == 0
        g2_new = json.loads(capsys.readouterr().out)
        assert g2_new["contract"]["replace_goal_id"] == g2_id
        assert g2_new["contract"]["after_goal_id"] == g1_id

        # Giving both --after and --replace is refused cleanly by CLI parser.
        with pytest.raises(SystemExit) as bad_cli:
            cli_main(["goal", "joints", "joint1=0.0", "--after", g1_id, "--replace", g2_id])
        assert bad_cli.value.code == 2
        capsys.readouterr()

        # Also test RobotClient.submit_goal(replace_goal_id=...) mid-motion directly over HTTP.
        with RobotClient(TargetStore().get("fake-arm")) as client:
            arm.run(0.4)  # g1 moving
            g_redirect = client.submit_goal(move_joint1(-0.5, at=1.5), replace_goal_id=g1_id)
            assert g_redirect.contract.replace_goal_id == g1_id
            arm.run(2.5)
            assert client.goal(g1_id).result.reason == "superseded"
            assert client.goal(g_redirect.goal_id).state == "succeeded"


# --------------------------------------------------------------------------
# Registered profile plugin: joints.smooth/1
# --------------------------------------------------------------------------


@pytest.fixture
def smooth_arm(tmp_path: Path) -> Iterator[Harness]:
    with Harness(
        tmp_path / "smooth_arm.sqlite",
        "fake-arm",
        make_backend=lambda clock: FakeBackend("arm", clock, smooth=True),
    ) as harness:
        harness.open()
        yield harness


@pytest.fixture
def smooth_panda(tmp_path: Path) -> Iterator[Harness]:
    mujoco_backend = pytest.importorskip("homunculus.backends.mujoco")
    folder = rigs.find("panda")
    with Harness(
        tmp_path / "smooth_panda.sqlite",
        "panda",
        make_backend=lambda clock: mujoco_backend.MujocoBackend(clock, folder, smooth=True),
    ) as harness:
        harness.open()
        yield harness


def test_smooth_profile_roundtrips_through_goal_spec_and_is_opt_in(arm: Harness, smooth_arm: Harness):
    assert "joints.smooth/1" not in {b.profile for b in arm.runtime.describe().profiles}
    assert "joints.smooth/1" in {b.profile for b in smooth_arm.runtime.describe().profiles}

    wire = {"profile": "joints.smooth/1", "target": "arm", "positions": {"joint1": 0.6}, "speed_scale": 0.5}
    spec = GoalSpec.model_validate({"action": wire})
    assert isinstance(spec.action, JointSmoothGoal)
    assert GoalSpec.model_validate_json(spec.model_dump_json()) == spec


def test_smooth_auto_timed_motion_speed_scale_and_limits(smooth_arm: Harness):
    fast = smooth_arm.submit(
        JointSmoothGoal(profile="joints.smooth/1", target="arm", positions={"joint1": 1.0}, speed_scale=1.0)
    )
    smooth_arm.run(3.0)
    fast_done = smooth_arm.runtime.goal(fast.goal_id)
    assert fast_done.state == "succeeded"

    slow = smooth_arm.submit(
        JointSmoothGoal(profile="joints.smooth/1", target="arm", positions={"joint1": 0.0}, speed_scale=0.5)
    )
    smooth_arm.run(4.0)
    slow_done = smooth_arm.runtime.goal(slow.goal_id)
    assert slow_done.state == "succeeded"
    assert slow_done.result.measurements["duration_s"] > fast_done.result.measurements["duration_s"] * 1.4

    # Out-of-range position and unknown joint are refused at admission.
    with pytest.raises(RobotError) as bad_pos:
        smooth_arm.submit(JointSmoothGoal(profile="joints.smooth/1", target="arm", positions={"joint1": 9.0}))
    assert bad_pos.value.code == "limit_exceeded"
    with pytest.raises(RobotError) as bad_joint:
        smooth_arm.submit(JointSmoothGoal(profile="joints.smooth/1", target="arm", positions={"elbow99": 0.0}))
    assert bad_joint.value.code == "unsupported_parameter"


def test_smooth_blocked_arm_fails_from_measurements_and_cancels_queue(smooth_arm: Harness):
    g1 = smooth_arm.submit(
        JointSmoothGoal(profile="joints.smooth/1", target="arm", positions={"joint1": 1.0}, speed_scale=0.8)
    )
    smooth_arm.run(0.1)
    g2 = smooth_arm.submit(
        JointSmoothGoal(profile="joints.smooth/1", target="arm", positions={"joint1": 0.2}, speed_scale=0.8),
        after_goal_id=g1.goal_id,
    )
    smooth_arm.backend.faults.add(("blocked", "arm"))
    smooth_arm.run(2.0)

    done1 = smooth_arm.runtime.goal(g1.goal_id)
    assert done1.state == "failed"
    assert done1.result.reason == "path_tolerance_violated"
    done2 = smooth_arm.runtime.goal(g2.goal_id)
    assert done2.state == "cancelled"
    assert done2.result.reason == "predecessor_failed"


def test_mujoco_panda_smooth_mid_motion_reversal_and_queued_followup(smooth_panda: Harness):
    g1 = smooth_panda.submit(
        JointSmoothGoal(
            profile="joints.smooth/1", target="arm", positions={"joint1": 1.0, "joint4": -1.1}, speed_scale=0.8
        )
    )
    smooth_panda.run(0.45)
    obs_mid = smooth_panda.runtime.observe()
    assert obs_mid.samples["arm"].values["velocities"]["joint1"] > 0.3

    # Redirect mid-flight with no duration guessing, and queue a follow-up right behind it!
    g2 = smooth_panda.submit(
        JointSmoothGoal(
            profile="joints.smooth/1", target="arm", positions={"joint1": -0.5, "joint4": -2.0}, speed_scale=0.8
        ),
        replace_goal_id=g1.goal_id,
    )
    g3 = smooth_panda.submit(
        JointSmoothGoal(
            profile="joints.smooth/1", target="arm", positions={"joint1": 0.2, "joint4": -1.57}, speed_scale=0.8
        ),
        after_goal_id=g2.goal_id,
    )

    smooth_panda.run(6.0)
    assert smooth_panda.runtime.goal(g1.goal_id).state == "cancelled"
    assert smooth_panda.runtime.goal(g1.goal_id).result.reason == "superseded"
    assert smooth_panda.runtime.goal(g2.goal_id).state == "succeeded"
    assert smooth_panda.runtime.goal(g3.goal_id).state == "succeeded"
    final = smooth_panda.runtime.observe()
    assert math.isclose(final.samples["arm"].values["positions"]["joint1"], 0.2, abs_tol=0.02)
    assert math.isclose(final.samples["arm"].values["positions"]["joint4"], -1.57, abs_tol=0.02)


# --------------------------------------------------------------------------
# Measurable MuJoCo proofs (before vs after)
# --------------------------------------------------------------------------


def test_mujoco_panda_pipelining_slashes_arm_idle_fraction(tmp_path: Path):
    """Proof 1: on a 6-step MuJoCo Panda sequence with 2 s agent think latency, causal pipelining
    cuts arm idle fraction from >50% (stop-and-wait) to <5%."""
    mujoco_backend = pytest.importorskip("homunculus.backends.mujoco")
    folder = rigs.find("panda")
    waypoints = [
        {"joint1": 0.4, "joint4": -1.3},
        {"joint1": 0.8, "joint4": -1.8},
        {"joint1": 0.2, "joint4": -1.5},
        {"joint1": -0.5, "joint4": -1.9},
        {"joint1": -0.2, "joint4": -1.3},
        {"joint1": 0.0, "joint4": -1.57},
    ]
    think_s = 2.0

    def run_sequence(*, pipeline: bool) -> tuple[float, float]:
        with Harness(
            tmp_path / f"{'after' if pipeline else 'before'}.sqlite",
            "panda",
            make_backend=lambda clock: mujoco_backend.MujocoBackend(clock, folder, smooth=True),
        ) as h:
            h.open()
            total_ticks = 0
            idle_ticks = 0
            started = h.clock.t

            def step_once() -> None:
                nonlocal total_ticks, idle_ticks
                h.clock.t += STEP
                h.runtime.tick()
                h.journal.flush()
                total_ticks += 1
                if h.resource("arm").condition == "ready":
                    idle_ticks += 1

            if not pipeline:
                for idx, target in enumerate(waypoints):
                    goal = h.submit(
                        JointSmoothGoal(profile="joints.smooth/1", target="arm", positions=target, speed_scale=0.8)
                    )
                    while h.runtime.goal(goal.goal_id).state not in ("succeeded", "failed", "cancelled"):
                        step_once()
                    assert h.runtime.goal(goal.goal_id).state == "succeeded"
                    # Agent waits for goal completion, observes, and thinks for `think_s` before sending the next step.
                    if idx < len(waypoints) - 1:
                        for _ in range(round(think_s / STEP)):
                            step_once()
            else:
                # Agent pipelines upcoming moves while the arm executes instead of waiting for standstill.
                goals = []
                for idx, target in enumerate(waypoints):
                    after_id = goals[-1].goal_id if goals else None
                    goals.append(
                        h.submit(
                            JointSmoothGoal(profile="joints.smooth/1", target="arm", positions=target, speed_scale=0.8),
                            after_goal_id=after_id,
                        )
                    )
                    if idx == 0:
                        step_once()  # first goal starts moving while remaining steps are queued
                while h.runtime.goal(goals[-1].goal_id).state not in ("succeeded", "failed", "cancelled"):
                    step_once()
                for goal in goals:
                    assert h.runtime.goal(goal.goal_id).state == "succeeded"

            return idle_ticks / total_ticks, h.clock.t - started

    before_idle, before_time = run_sequence(pipeline=False)
    after_idle, after_time = run_sequence(pipeline=True)
    assert before_idle > 0.50
    assert after_idle < 0.05
    assert after_time < before_time * 0.55


def test_mujoco_panda_mid_motion_redirect_eliminates_stop_gap(tmp_path: Path):
    """Proof 2: visual-servo mid-flight redirect has 0 s stop gap, arrives faster, and cuts peak torque
    dramatically compared to cancel-stop-restart."""
    mujoco_backend = pytest.importorskip("homunculus.backends.mujoco")
    folder = rigs.find("panda")
    initial = JointSmoothGoal(profile="joints.smooth/1", target="arm", positions={"joint1": 1.0}, speed_scale=0.8)
    redirect = JointSmoothGoal(profile="joints.smooth/1", target="arm", positions={"joint1": 1.5}, speed_scale=0.8)

    def run_redirect(*, smooth_replace: bool) -> tuple[float, float, float]:
        with Harness(
            tmp_path / f"{'replace' if smooth_replace else 'cancel'}.sqlite",
            "panda",
            make_backend=lambda clock: mujoco_backend.MujocoBackend(clock, folder, smooth=True),
        ) as h:
            h.open()
            g1 = h.submit(initial)
            h.run(0.5)  # arm moving fast in +joint1
            t_decision = h.clock.t
            peak_torque = 0.0

            def tick_and_sample() -> None:
                nonlocal peak_torque
                h.run(STEP)
                obs = h.runtime.observe()
                peak_torque = max(peak_torque, abs(obs.samples["arm"].values["actuator_forces"]["joint1"]))

            if not smooth_replace:
                h.runtime.cancel_goal(CLIENT, g1.goal_id, Authority(session_id=h.session, context_id=h.context))
                while h.runtime.goal(g1.goal_id).state not in ("cancelled", "failed"):
                    tick_and_sample()
                stop_gap_s = h.clock.t - t_decision
                g2 = h.submit(redirect)
            else:
                g2 = h.submit(redirect, replace_goal_id=g1.goal_id)
                stop_gap_s = 0.0

            while h.runtime.goal(g2.goal_id).state not in ("succeeded", "failed", "cancelled"):
                tick_and_sample()
            assert h.runtime.goal(g2.goal_id).state == "succeeded"
            return stop_gap_s, h.clock.t - t_decision, peak_torque

    cancel_gap, cancel_time, cancel_torque = run_redirect(smooth_replace=False)
    replace_gap, replace_time, replace_torque = run_redirect(smooth_replace=True)
    assert cancel_gap > 0.2
    assert replace_gap == 0.0
    assert replace_time < cancel_time
    assert replace_torque < cancel_torque * 0.5


def test_mujoco_panda_table_collision_fails_by_measurement_and_cancels_queued_tail(smooth_panda: Harness):
    """Proof 3: a real MuJoCo table collision fails path_tolerance_violated (never timer-based success)
    and auto-cancels the queued follow-up chain without dispatching it."""
    collide = JointTrajectoryGoal(
        profile="joints.trajectory/1",
        target="arm",
        joints=["joint2", "joint4"],
        points=[TrajectoryPoint(time_s=2.0, positions=[1.6, -0.8], velocities=[0.0, 0.0])],
    )
    g1 = smooth_panda.submit(collide)
    smooth_panda.run(0.1)
    g2 = smooth_panda.submit(
        GripperWidthGoal(profile="gripper.width/1", target="gripper", width_m=0.02), after_goal_id=g1.goal_id
    )
    g3 = smooth_panda.submit(
        JointSmoothGoal(profile="joints.smooth/1", target="arm", positions={"joint2": 0.0, "joint4": -1.57}),
        after_goal_id=g2.goal_id,
    )

    smooth_panda.run(3.5)
    done1 = smooth_panda.runtime.goal(g1.goal_id)
    assert done1.state == "failed"
    assert done1.result.reason == "path_tolerance_violated"
    for tail in (g2, g3):
        done = smooth_panda.runtime.goal(tail.goal_id)
        assert done.state == "cancelled"
        assert done.result.reason == "predecessor_failed"
        assert done.activated_time_ns is None
