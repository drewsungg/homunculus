"""Unit and integration tests for homunculus-g1-mujoco (pure-NumPy LSTM walking policy + CPU MuJoCo backend)."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import numpy as np
import pytest
from homunculus_g1_mujoco.backend import G1MuJoCoBackend, robots
from homunculus_g1_mujoco.policy import LEG_STANCE, UnitreeWalkPolicy

from homunculus.journal import Journal
from homunculus.models import GoalSubmit, HandPostureGoal, SessionOpen
from homunculus.move import BaseMoveGoal
from homunculus.runtime import Principal, Runtime
from homunculus.studio_host import ManualClock

CLIENT = Principal("test-client")


def _step_until_done(rt: Runtime, journal: Journal, clock: ManualClock, goal_id: str, *, max_s: float = 20.0):
    dt = rt.describe().control_loop.period_s
    for _ in range(int(max_s / dt) + 1):
        clock.t += dt
        rt.tick()
        journal.flush()
        goal = rt.goal(goal_id)
        if goal.state in ("succeeded", "failed", "cancelled", "interrupted"):
            return goal
    return rt.goal(goal_id)


def test_walk_policy_is_deterministic_and_finite() -> None:
    p1 = UnitreeWalkPolicy()
    p2 = UnitreeWalkPolicy()
    kwargs = {
        "pose_xy_yaw": np.array([0.0, 0.0, 0.0], dtype=np.float64),
        "ang_vel_body": np.zeros(3, dtype=np.float64),
        "gravity_body": np.array([0.0, 0.0, -1.0], dtype=np.float64),
        "leg_q": LEG_STANCE.copy(),
        "leg_v": np.zeros(12, dtype=np.float64),
        "want_vel": np.array([0.3, 0.0, 0.0], dtype=np.float64),
    }
    out1 = [p1.compute_leg_targets(**kwargs) for _ in range(25)]
    out2 = [p2.compute_leg_targets(**kwargs) for _ in range(25)]
    for a, b in zip(out1, out2, strict=True):
        assert a.shape == (12,)
        assert np.all(np.isfinite(a))
        np.testing.assert_allclose(a, b, atol=1e-6)

    p1.reset()
    first_after_reset = p1.compute_leg_targets(**kwargs)
    np.testing.assert_allclose(first_after_reset, out1[0], atol=1e-6)


def test_g1_mujoco_bare_floor_goal_move_hand_and_telemetry(tmp_path: Path) -> None:
    clock = ManualClock()
    telemetry_path = tmp_path / "telemetry.json"
    backend = G1MuJoCoBackend(clock=clock, scene=None, clock_mode="stepped", telemetry_path=telemetry_path)

    with Journal(tmp_path / "journal.sqlite", "boot-g1") as journal, backend:
        rt = Runtime("g1", backend, journal, boot_id="boot-g1", clock=clock)
        desc = rt.describe()
        profiles = {b.profile for b in desc.profiles}
        assert "base.planar_velocity/1" in profiles
        assert "base.planar_move/1" in profiles
        assert "hand.posture/1" in profiles
        assert any(s.id == "head" and s.kind == "camera" for s in desc.sensors)

        session = rt.open_session(CLIENT, SessionOpen(request_id="open-1", context_id=desc.context_id))

        # 1. Closed-loop forward walk via synthesized base.planar_move/1
        fwd = rt.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="move-fwd",
                context_id=desc.context_id,
                session_id=session.session_id,
                action=BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=0.6),
            ),
        )
        done_fwd = _step_until_done(rt, journal, clock, fwd.goal_id, max_s=15.0)
        assert done_fwd.state == "succeeded", done_fwd.model_dump()

        obs_after_fwd = rt.observe()
        pos = obs_after_fwd.samples["base"].values["positions"]
        assert pos["x_m"] == pytest.approx(0.6, abs=0.12)
        assert obs_after_fwd.samples["base"].values["upright"] is True
        transform_pairs = {(t.parent, t.child) for t in obs_after_fwd.transforms}
        assert ("world", "base_heading") in transform_pairs
        assert ("world", "head") in transform_pairs

        # 2. In-place 90 deg left turn
        turn = rt.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="move-turn",
                context_id=desc.context_id,
                session_id=session.session_id,
                action=BaseMoveGoal(profile="base.planar_move/1", target="base", turn_rad=math.pi / 2.0),
            ),
        )
        done_turn = _step_until_done(rt, journal, clock, turn.goal_id, max_s=15.0)
        assert done_turn.state == "succeeded", done_turn.model_dump()
        yaw = rt.observe().samples["base"].values["positions"]["yaw_rad"]
        assert yaw == pytest.approx(math.pi / 2.0, abs=0.15)

        # 3. Hand posture goal
        hand = rt.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="hand-pinch",
                context_id=desc.context_id,
                session_id=session.session_id,
                action=HandPostureGoal(profile="hand.posture/1", target="right_hand", posture="pinch"),
            ),
        )
        done_hand = _step_until_done(rt, journal, clock, hand.goal_id, max_s=6.0)
        assert done_hand.state == "succeeded", done_hand.model_dump()

        # 4. Head camera RGB-D capture
        frames = backend.capture("head")
        assert len(frames) == 2
        rgb_frame, depth_frame = frames
        assert rgb_frame.image.kind == "rgb"
        assert rgb_frame.data[:2] == b"\xff\xd8"  # valid JPEG SOI marker
        assert depth_frame.image.kind == "depth"
        assert depth_frame.image.media_type == "application/x-npy"
        assert depth_frame.image.calibration == "sim_exact"
        depth = np.load(io.BytesIO(depth_frame.data))
        assert depth.shape == (rgb_frame.image.height, rgb_frame.image.width)
        assert np.isfinite(depth).all()
        assert float(depth.max()) > 0.5

        assert len(backend._telemetry.trajectory) >= 5

        # 5. world.reset restores origin pose, policy state, and stays upright
        reset_res = backend.manage("world.reset", {})
        assert "world_id" in reset_res
        clock.t += desc.control_loop.period_s
        rt.tick()
        obs_after_reset = rt.observe()
        pos_reset = obs_after_reset.samples["base"].values["positions"]
        assert pos_reset["x_m"] == pytest.approx(0.0, abs=0.05)
        assert pos_reset["y_m"] == pytest.approx(0.0, abs=0.05)
        assert pos_reset["yaw_rad"] == pytest.approx(0.0, abs=0.08)
        assert obs_after_reset.samples["base"].values["upright"] is True

    assert telemetry_path.is_file()
    telem = json.loads(telemetry_path.read_text(encoding="utf-8"))
    assert telem["fallen"] is False


def test_robots_factory_builds_default_g1() -> None:
    built = robots(robot_id="tungsten", clock_mode="stepped")
    assert list(built.keys()) == ["tungsten"]
    built["tungsten"].close()
