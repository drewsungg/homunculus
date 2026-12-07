"""Round-trip tests proving every exported CLI command parses cleanly in `homunculus.cli._parser()`."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest
from homunculus_studio.cli_export import (
    action_to_cli,
    export_oracle_cli,
    management_to_cli,
    observe_to_cli,
)

from homunculus.cli import _parser
from homunculus.grasp import GripperGraspGoal
from homunculus.models import (
    BaseVelocityGoal,
    GripperWidthGoal,
    HandPostureGoal,
    JointTrajectoryGoal,
    ToolPoseDelta,
    ToolPoseGoal,
    TrajectoryPoint,
)
from homunculus.smooth import JointSmoothGoal


@pytest.mark.parametrize(
    ("action", "expected_subcommand"),
    [
        (
            ToolPoseGoal(
                profile="tool.pose.linear/1",
                target="arm",
                position_m=[0.35, -0.1, 0.25],
                orientation_xyzw=[1.0, 0.0, 0.0, 0.0],
                speed_m_s=0.12,
                position_tolerance_m=0.02,
                orientation_tolerance_rad=0.15,
            ),
            "pose",
        ),
        (
            ToolPoseGoal(
                profile="tool.pose.linear/1",
                target="left_hand",
                frame_id="base_heading",
                delta_pose=ToolPoseDelta(position_m=[0.0, 0.0, 0.05], orientation_xyzw=[0, 0, 0, 1]),
                speed_m_s=0.08,
            ),
            "pose",
        ),
        (
            JointSmoothGoal(
                profile="joints.smooth/1",
                target="arm",
                positions={"joint1": 0.25, "joint2": -0.4},
                speed_scale=0.6,
                min_duration_s=1.0,
            ),
            "joints",
        ),
        (
            JointSmoothGoal(
                profile="joints.smooth/1",
                target="arm",
                delta_positions={"joint1": 0.1, "joint2": -0.05},
            ),
            "joints",
        ),
        (
            JointTrajectoryGoal(
                profile="joints.trajectory/1",
                target="arm",
                joints=["joint1", "joint2"],
                points=[TrajectoryPoint(time_s=1.5, positions=[0.1, -0.2], velocities=[0.0, 0.0])],
            ),
            "joints",
        ),
        (
            JointTrajectoryGoal(
                profile="joints.trajectory/1",
                target="arm",
                joints=["joint1"],
                points=[
                    TrajectoryPoint(time_s=0.5, positions=[0.1], velocities=[0.2]),
                    TrajectoryPoint(time_s=1.2, positions=[0.3], velocities=[0.0]),
                ],
            ),
            "submit",
        ),
        (
            GripperWidthGoal(profile="gripper.width/1", target="gripper", width_m=0.035),
            "gripper",
        ),
        (
            GripperGraspGoal(profile="gripper.grasp/1", target="left_gripper", min_width_m=0.01, max_width_m=0.06),
            "grasp",
        ),
        (
            HandPostureGoal(profile="hand.posture/1", target="right_hand", posture="open_50"),
            "hand",
        ),
        (
            BaseVelocityGoal(
                profile="base.planar_velocity/1",
                target="base",
                forward_m_s=0.2,
                left_m_s=-0.05,
                yaw_rate_rad_s=0.1,
                duration_s=1.5,
            ),
            "base",
        ),
    ],
)
def test_action_to_cli_parses_in_real_homunculus_cli(action: object, expected_subcommand: str) -> None:
    cmd = action_to_cli(action, wait=True)  # type: ignore[arg-type]
    parsed = _parser().parse_args(cmd.argv)
    assert parsed.command == "goal"
    assert parsed.goal_command == expected_subcommand
    assert parsed.wait is True
    if expected_subcommand == "submit":
        assert cmd.stdin_json is not None
        assert json.loads(cmd.stdin_json)["profile"] == action.profile  # type: ignore[attr-defined]


def test_management_and_observe_cli_parse() -> None:
    mgmt = management_to_cli("episode.finish", {"reason": "done", "attempts": 2})
    parsed_m = _parser().parse_args(mgmt.argv)
    assert parsed_m.command == "manage"
    assert parsed_m.operation == "episode.finish"

    obs = observe_to_cli(["workspace", "wrist"])
    parsed_o = _parser().parse_args(obs.argv)
    assert parsed_o.command == "observe"
    assert parsed_o.camera == ["workspace", "wrist"]
    assert parsed_o.json is True


def test_export_oracle_cli_writes_executable_script_and_rejects_non_playable(tmp_path: Path) -> None:
    cmd = action_to_cli(GripperWidthGoal(profile="gripper.width/1", target="gripper", width_m=0.02))
    nodes = {
        "n_0000": {"node_id": "n_0000", "parent_id": None, "label": "root", "is_playable": True, "edge": None},
        "n_0001": {
            "node_id": "n_0001",
            "parent_id": "n_0000",
            "label": "close gripper",
            "is_playable": True,
            "sim_time_s": 0.6,
            "edge": {"kind": "goal", "cli": cmd.argv, "cli_stdin": cmd.stdin_json, "action": {"width_m": 0.02}},
        },
        "n_0002": {
            "node_id": "n_0002",
            "parent_id": "n_0000",
            "label": "precarious:shift",
            "is_playable": False,
            "is_precarious_root": True,
            "edge": {"kind": "precarious:shift"},
        },
    }
    meta = {"session_id": "s1", "robot_id": "panda", "scene_sha256": "abc123"}

    res = export_oracle_cli(meta, nodes, "n_0001", tmp_path / "out")
    script_path = Path(res["artifact_paths"][0])
    actions_path = Path(res["artifact_paths"][1])
    assert script_path.is_file()
    assert actions_path.is_file()
    assert script_path.stat().st_mode & stat.S_IXUSR
    script_text = script_path.read_text(encoding="utf-8")
    assert "goal gripper 0.02 --on gripper --wait" in script_text

    rows = [json.loads(line) for line in actions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["cli"] == cmd.argv

    with pytest.raises(ValueError, match="non-playable"):
        export_oracle_cli(meta, nodes, "n_0002", tmp_path / "bad")
