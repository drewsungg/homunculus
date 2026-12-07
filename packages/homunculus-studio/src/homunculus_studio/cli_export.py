"""Canonical `homunculus` CLI serialization and oracle/dataset export for Studio DAGs.

Owns one invariant:
  - Every `homunculus` Action, management operation, or observation step recorded in a Studio
    session serializes deterministically into valid `homunculus` CLI tokens (and runnable
    `oracle.sh` + `actions.jsonl` artifacts) matching `homunculus.cli._parser()`.
"""

from __future__ import annotations

import itertools
import json
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from homunculus.grasp import GripperGraspGoal
from homunculus.models import (
    Action,
    BaseVelocityGoal,
    GripperWidthGoal,
    HandPostureGoal,
    JointTrajectoryGoal,
    ToolPoseGoal,
)
from homunculus.smooth import JointSmoothGoal


@dataclass(frozen=True)
class CliCommand:
    """One exact `homunculus` CLI invocation (optionally piping JSON to stdin for custom profiles)."""

    argv: list[str]
    stdin_json: str | None = None

    def display(self, executable: str = "homunculus") -> str:
        line = shlex.join([executable, *self.argv])
        if self.stdin_json is None:
            return line
        return f"{line} <<'EOF'\n{self.stdin_json}\nEOF"

    def format_shell(self, prefix: str = "hom") -> str:
        args_str = " ".join(shlex.quote(arg) for arg in self.argv)
        if self.stdin_json is None:
            return f"{prefix} {args_str}"
        return f"{prefix} {args_str} <<'EOF'\n{self.stdin_json}\nEOF"


def _fmt(value: float, digits: int = 4) -> str:
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def action_to_cli(action: Action, *, wait: bool = True) -> CliCommand:
    """Serialize any typed `homunculus` Action into exact `homunculus` CLI tokens."""
    wait_flag = ["--wait"] if wait else []

    match action:
        case ToolPoseGoal():
            argv = ["goal", "pose"]
            if action.delta_pose is not None:
                dx, dy, dz = action.delta_pose.position_m
                qx, qy, qz, qw = action.delta_pose.orientation_xyzw
                argv.extend(["--delta", _fmt(dx, 5), _fmt(dy, 5), _fmt(dz, 5)])
                if abs(qx) > 1e-6 or abs(qy) > 1e-6 or abs(qz) > 1e-6 or abs(abs(qw) - 1.0) > 1e-6:
                    argv.extend(["--orientation", _fmt(qx, 5), _fmt(qy, 5), _fmt(qz, 5), _fmt(qw, 5)])
            elif action.position_m is not None and action.orientation_xyzw is not None:
                x, y, z = action.position_m
                qx, qy, qz, qw = action.orientation_xyzw
                argv.extend([
                    _fmt(x, 5),
                    _fmt(y, 5),
                    _fmt(z, 5),
                    "--orientation",
                    _fmt(qx, 5),
                    _fmt(qy, 5),
                    _fmt(qz, 5),
                    _fmt(qw, 5),
                ])
            else:
                raise ValueError("ToolPoseGoal requires either position_m + orientation_xyzw or delta_pose")
            if action.frame_id != "world":
                argv.extend(["--frame", action.frame_id])
            argv.extend(["--on", action.target])
            if action.speed_m_s is not None:
                argv.extend(["--speed", _fmt(action.speed_m_s, 4)])
            if action.position_tolerance_m is not None:
                argv.extend(["--position-tolerance", _fmt(action.position_tolerance_m, 4)])
            if action.orientation_tolerance_rad is not None:
                argv.extend(["--orientation-tolerance", _fmt(action.orientation_tolerance_rad, 4)])
            argv.extend(wait_flag)
            return CliCommand(argv=argv)

        case JointSmoothGoal():
            if action.delta_positions:
                assignments = [
                    f"{name}-={_fmt(-delta, 5)}" if delta < 0 else f"{name}+={_fmt(delta, 5)}"
                    for name, delta in action.delta_positions.items()
                ]
            else:
                assignments = [f"{name}={_fmt(pos, 5)}" for name, pos in action.positions.items()]
            argv = [
                "goal",
                "joints",
                *assignments,
                "--smooth",
                "--on",
                action.target,
            ]
            if action.speed_scale is not None and abs(action.speed_scale - 1.0) > 1e-6:
                argv.extend(["--speed-scale", _fmt(action.speed_scale, 3)])
            if action.min_duration_s is not None:
                argv.extend(["--min-duration", _fmt(action.min_duration_s, 3)])
            if action.goal_tolerance is not None:
                argv.extend(["--goal-tolerance", _fmt(action.goal_tolerance, 4)])
            if action.path_tolerance is not None:
                argv.extend(["--path-tolerance", _fmt(action.path_tolerance, 4)])
            argv.extend(wait_flag)
            return CliCommand(argv=argv)

        case JointTrajectoryGoal():
            if len(action.points) == 1:
                pt = action.points[0]
                argv = [
                    "goal",
                    "joints",
                    *(f"{name}={_fmt(pos, 5)}" for name, pos in zip(action.joints, pt.positions, strict=True)),
                    "--duration",
                    _fmt(pt.time_s, 3),
                    "--on",
                    action.target,
                ]
                if action.goal_tolerance is not None:
                    argv.extend(["--goal-tolerance", _fmt(action.goal_tolerance, 4)])
                if action.path_tolerance is not None:
                    argv.extend(["--path-tolerance", _fmt(action.path_tolerance, 4)])
                argv.extend(wait_flag)
                return CliCommand(argv=argv)
            return CliCommand(
                argv=["goal", "submit", "--file", "-", *wait_flag],
                stdin_json=action.model_dump_json(exclude_none=True),
            )

        case GripperWidthGoal():
            return CliCommand(argv=["goal", "gripper", _fmt(action.width_m, 4), "--on", action.target, *wait_flag])

        case GripperGraspGoal():
            argv = ["goal", "grasp", "--on", action.target]
            if action.min_width_m is not None:
                argv.extend(["--min-width", _fmt(action.min_width_m, 4)])
            if action.max_width_m is not None:
                argv.extend(["--max-width", _fmt(action.max_width_m, 4)])
            argv.extend(wait_flag)
            return CliCommand(argv=argv)

        case HandPostureGoal():
            return CliCommand(argv=["goal", "hand", action.posture, "--on", action.target, *wait_flag])

        case BaseVelocityGoal():
            argv = ["goal", "base"]
            if abs(action.forward_m_s) > 1e-9:
                argv.extend(["--forward", _fmt(action.forward_m_s, 4)])
            if abs(action.left_m_s) > 1e-9:
                argv.extend(["--left", _fmt(action.left_m_s, 4)])
            if abs(action.yaw_rate_rad_s) > 1e-9:
                argv.extend(["--yaw", _fmt(action.yaw_rate_rad_s, 4)])
            argv.extend(["--duration", _fmt(action.duration_s, 3), "--on", action.target, *wait_flag])
            return CliCommand(argv=argv)

        case _:
            return CliCommand(
                argv=["goal", "submit", "--file", "-", *wait_flag],
                stdin_json=action.model_dump_json(exclude_none=True),
            )


def management_to_cli(operation: str, parameters: Mapping[str, Any] | None = None) -> CliCommand:
    """Serialize a `homunculus manage` operation into CLI tokens."""
    argv = ["manage", operation]
    for key, value in (parameters or {}).items():
        encoded = value if isinstance(value, str) else json.dumps(value, separators=(",", ":"))
        argv.extend(["--param", f"{key}={encoded}"])
    return CliCommand(argv=argv)


def observe_to_cli(cameras: Sequence[str] = ()) -> CliCommand:
    """Serialize a `homunculus observe` checkpoint into CLI tokens."""
    argv = ["observe"]
    for cam in cameras:
        argv.extend(["--camera", cam])
    argv.append("--json")
    return CliCommand(argv=argv)


def write_atomic_text(path: Path, text: str, *, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    if executable:
        tmp.chmod(0o755)
    tmp.replace(path)


def trace_branch(
    nodes: Mapping[str, dict[str, Any]],
    leaf_node_id: str,
    *,
    stop_at_node_id: str | None = None,
) -> list[dict[str, Any]]:
    """Trace root (or `stop_at_node_id`) -> `leaf_node_id` in chronological order."""
    if leaf_node_id not in nodes:
        raise ValueError(f"Unknown node_id {leaf_node_id!r}")
    chain: list[dict[str, Any]] = []
    cur: str | None = leaf_node_id
    seen: set[str] = set()
    while cur is not None:
        if cur in seen:
            raise ValueError(f"Cycle detected in checkpoint DAG at {cur!r}")
        seen.add(cur)
        node = nodes[cur]
        chain.append(node)
        if cur == stop_at_node_id:
            break
        cur = node.get("parent_id")
    chain.reverse()
    return chain


def _node_cli(node: Mapping[str, Any]) -> CliCommand:
    edge = node["edge"]
    return CliCommand(argv=list(edge["cli"]), stdin_json=edge.get("cli_stdin"))


def export_oracle_cli(
    session_meta: Mapping[str, Any],
    nodes: Mapping[str, dict[str, Any]],
    leaf_node_id: str,
    out_dir: Path,
) -> dict[str, Any]:
    """Export a pure `homunculus` CLI oracle script (`oracle.sh`) + structured `actions.jsonl`."""
    chain = trace_branch(nodes, leaf_node_id)
    steps = [node for node in chain[1:] if node.get("edge")]
    non_playable = [node["node_id"] for node in steps if not node.get("is_playable", False)]
    if non_playable:
        raise ValueError(
            f"Branch {leaf_node_id} contains non-playable nodes {non_playable}; "
            "export a branch whose steps are all valid homunculus commands."
        )
    if not steps:
        raise ValueError(f"Branch {leaf_node_id} has no recorded homunculus actions to export.")

    header = [
        "#!/usr/bin/env bash",
        "# Exported by homunculus-studio",
        f"# Session: {session_meta['session_id']} | Leaf: {leaf_node_id} | Robot: {session_meta['robot_id']}",
        f"# Scene SHA: {session_meta.get('scene_sha256') or 'remote'}",
        "set -euo pipefail",
        "",
        'HOM="${HOMUNCULUS_BIN:-homunculus}"',
        "hom() {",
        '  if [[ -n "${HOMUNCULUS_TARGET:-}" ]]; then',
        '    "$HOM" -t "$HOMUNCULUS_TARGET" "$@"',
        "  else",
        '    "$HOM" "$@"',
        "  fi",
        "}",
        "",
        "cleanup() { hom session close >/dev/null 2>&1 || true; }",
        "trap cleanup EXIT",
        "",
        "hom session open --lifetime 600",
        "",
    ]
    body: list[str] = []
    action_rows: list[dict[str, Any]] = []
    for idx, node in enumerate(steps, start=1):
        cmd = _node_cli(node)
        label = node.get("label") or node["node_id"]
        body.append(f"# [{idx:02d} | {node['node_id']}] {label}")
        body.append(cmd.format_shell())
        body.append("")
        edge = node["edge"]
        action_rows.append({
            "step": idx,
            "node_id": node["node_id"],
            "label": label,
            "sim_time_s": node.get("sim_time_s"),
            "cli": cmd.argv,
            "cli_stdin": cmd.stdin_json,
            "cli_display": cmd.display(),
            "action": edge.get("action"),
            "operation": edge.get("operation"),
            "anchor": edge.get("anchor"),
            "goal_result": edge.get("goal_result"),
        })

    script_text = "\n".join([*header, *body])
    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = out_dir / "oracle.sh"
    actions_path = out_dir / "actions.jsonl"
    write_atomic_text(script_path, script_text, executable=True)
    write_atomic_text(
        actions_path,
        "\n".join(json.dumps(row, separators=(",", ":")) for row in action_rows) + "\n",
    )
    return {
        "ok": True,
        "leaf_node_id": leaf_node_id,
        "step_count": len(steps),
        "artifact_paths": [str(script_path), str(actions_path)],
        "script_text": script_text,
        "commands": [row["cli_display"] for row in action_rows],
    }


def export_dataset(
    session_meta: Mapping[str, Any],
    nodes: Mapping[str, dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    """Export playable trajectories and contrastive preference pairs from the session DAG."""
    children: dict[str, list[str]] = {nid: [] for nid in nodes}
    for nid, node in nodes.items():
        pid = node.get("parent_id")
        if pid is not None and pid in children:
            children[pid].append(nid)

    leaves = [nid for nid, ch in children.items() if not ch and nid != "n_0000"]
    precarious_roots = [nid for nid, node in nodes.items() if node.get("is_precarious_root")]
    roots = precarious_roots or ["n_0000"]

    traj_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    for root_id in roots:
        root_node = nodes[root_id]
        branches: list[dict[str, Any]] = []
        for leaf_id in leaves:
            chain = trace_branch(nodes, leaf_id, stop_at_node_id=root_id)
            if not chain or chain[0]["node_id"] != root_id:
                continue
            steps = chain[1:]
            if not steps or not all(s.get("is_playable", False) for s in steps):
                continue

            grade = chain[-1].get("grade_preview") or {}
            outcome = grade.get("outcome") or (
                "SUCCEEDED" if (chain[-1].get("edge") or {}).get("goal_state") == "succeeded" else "FAILED"
            )
            is_success = outcome in ("SAFE_SUCCESS", "SUCCEEDED")
            branches.append({
                "leaf_node_id": leaf_id,
                "outcome": outcome,
                "is_success": is_success,
                "commands": [_node_cli(s).display() for s in steps if s.get("edge")],
                "actions": [s["edge"] for s in steps if s.get("edge")],
            })
            for prev_node, cur_node in itertools.pairwise(chain):
                traj_rows.append({
                    "session_id": session_meta["session_id"],
                    "robot_id": session_meta["robot_id"],
                    "root_node_id": root_id,
                    "is_precarious_branch": bool(root_node.get("is_precarious_root")),
                    "perturbation": root_node.get("edge") if root_node.get("is_precarious_root") else None,
                    "parent_node_id": prev_node["node_id"],
                    "node_id": cur_node["node_id"],
                    "sim_time_s": cur_node.get("sim_time_s"),
                    "edge": cur_node.get("edge"),
                    "outcome": outcome,
                })

        chosen = [b for b in branches if b["is_success"]]
        rejected = [b for b in branches if not b["is_success"]]
        pert = root_node.get("edge") if root_node.get("is_precarious_root") else None
        pair_rows.extend(
            {
                "session_id": session_meta["session_id"],
                "robot_id": session_meta["robot_id"],
                "root_node_id": root_id,
                "perturbation": pert,
                "chosen": good,
                "rejected": bad,
            }
            for good in chosen
            for bad in rejected
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / "trajectories.jsonl"
    pairs_path = out_dir / "preference_pairs.jsonl"
    write_atomic_text(
        traj_path,
        "\n".join(json.dumps(r, separators=(",", ":")) for r in traj_rows) + ("\n" if traj_rows else ""),
    )
    write_atomic_text(
        pairs_path,
        "\n".join(json.dumps(r, separators=(",", ":")) for r in pair_rows) + ("\n" if pair_rows else ""),
    )
    return {
        "ok": True,
        "trajectory_steps": len(traj_rows),
        "preference_pairs": len(pair_rows),
        "artifact_paths": [str(traj_path), str(pairs_path)],
    }
