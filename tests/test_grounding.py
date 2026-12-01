"""Tests for Slice 3: CameraImage calibration, live transforms, ModelKinematics, ground CLI, delta pose, and check."""

from __future__ import annotations

import io
import json
from pathlib import Path

import mujoco
import mujoco_menagerie
import numpy as np
import pytest
from conftest import CLIENT, OPERATOR, ManualClock, serving
from PIL import Image
from pydantic import ValidationError

from homunculus import rigs
from homunculus.backends.fake import FakeBackend
from homunculus.backends.mujoco import MujocoBackend
from homunculus.cli import main as cli_main
from homunculus.client import TargetStore
from homunculus.journal import Journal
from homunculus.kinematics import ModelKinematics, load_calibration, project, quat_mul, resolve_transform, unproject
from homunculus.models import (
    CameraCalibration,
    CameraImage,
    Pose,
    RobotCalibration,
    RobotError,
    SensorInfo,
    ServiceLimits,
)
from homunculus.runtime import BackendFacts, Frame, Runtime, StartupError, SystemClock
from homunculus.server import Service


class UncalibratedCameraArm(FakeBackend):
    def describe(self) -> BackendFacts:
        facts = super().describe()
        facts.sensors = [
            *facts.sensors,
            SensorInfo(id="raw_cam", kind="camera", provenance="sensed", description="uncalibrated usb cam"),
        ]
        return facts

    def capture(self, sensor: str) -> list[Frame]:
        buf = io.BytesIO()
        with Image.new("RGB", (32, 24), color=(100, 120, 140)) as img:
            img.save(buf, format="JPEG")
        image = CameraImage(
            kind="rgb",
            media_type="image/jpeg",
            width=32,
            height=24,
            clock_id="fake_execution",
            clock_epoch=self._world_id(),
            capture_time_ns="0",
            calibration="uncalibrated",
        )
        return [Frame(image=image, data=buf.getvalue())]


def test_camera_image_calibration_schema_invariant() -> None:
    base = {
        "kind": "rgb",
        "media_type": "image/jpeg",
        "width": 640,
        "height": 480,
        "clock_id": "host",
        "clock_epoch": "e1",
        "capture_time_ns": "0",
    }
    pose = Pose(frame_id="world", position_m=[0.0, 0.0, 1.0], orientation_xyzw=[0.0, 0.0, 0.0, 1.0])

    # Uncalibrated with None intrinsics/pose is valid.
    uncal = CameraImage(**base, calibration="uncalibrated")
    assert uncal.focal_px is None and uncal.principal_px is None and uncal.camera_pose is None

    # Uncalibrated with fabricated values is rejected by the schema.
    with pytest.raises(ValidationError, match="uncalibrated"):
        CameraImage(
            **base, calibration="uncalibrated", focal_px=[320.0, 320.0], principal_px=[320.0, 240.0], camera_pose=pose
        )

    # Calibrated / sim_exact / nominal with missing values is rejected by the schema.
    for status in ("sim_exact", "calibrated", "nominal"):
        with pytest.raises(ValidationError, match="requires focal_px"):
            CameraImage(**base, calibration=status)


def test_uncalibrated_camera_refuses_project_and_unproject_in_api_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    uncal = CameraImage(
        kind="rgb",
        media_type="image/jpeg",
        width=32,
        height=24,
        clock_id="host",
        clock_epoch="e1",
        capture_time_ns="0",
        calibration="uncalibrated",
    )
    with pytest.raises(RobotError) as proj_err:
        project([0.1, 0.0, 0.5], uncal)
    assert proj_err.value.code == "uncalibrated_sensor"

    with pytest.raises(RobotError) as unproj_err:
        unproject([16.0, 12.0], uncal, depth_m=0.5)
    assert unproj_err.value.code == "uncalibrated_sensor"

    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path / "home"))
    with (
        Journal(tmp_path / "j.sqlite", "boot-uncal") as journal,
        UncalibratedCameraArm("arm", SystemClock()) as backend,
    ):
        runtime = Runtime("raw-arm", backend, journal, boot_id="boot-uncal")
        service = Service({"raw-arm": runtime}, {"client-token": CLIENT}, "boot-uncal", ServiceLimits())
        with serving(service) as url:
            store = TargetStore()
            store.connect(url, "client-token")
            store.save()

            assert cli_main(["observe", "--camera", "raw_cam"]) == 0
            assert "uncalibrated" in capsys.readouterr().out

            assert cli_main(["--json", "ground", "project", "0.1", "0.0", "0.5", "--camera", "raw_cam"]) == 3
            err = json.loads(capsys.readouterr().err)["error"]
            assert err["code"] == "uncalibrated_sensor"

            assert cli_main(["--json", "ground", "unproject", "16", "12", "--camera", "raw_cam", "--depth", "0.5"]) == 3
            err = json.loads(capsys.readouterr().err)["error"]
            assert err["code"] == "uncalibrated_sensor"


@pytest.mark.parametrize(
    ("rig_name", "tool_frame", "camera_name"),
    [
        ("so101", "gripperframe", "wrist_cam"),
        ("panda", "hand", "wrist"),
        ("ur5e", "attachment_site", "realsense"),
    ],
)
def test_model_kinematics_matches_mujoco_poses_within_1e6_and_roundtrips_projection(
    rig_name: str, tool_frame: str, camera_name: str
) -> None:
    clock = ManualClock()
    with MujocoBackend(clock, rigs.find(rig_name)) as backend:
        fb = backend.advance()
        # Tool pose resolved from Observation.transforms matches reported arm.tool within 1e-6 m.
        tool_pose, cal = resolve_transform(fb.transforms, tool_frame, "world")
        assert cal == "sim_exact"
        arm_tool = fb.samples["arm"].values["tool"]
        assert tool_pose.position_m == pytest.approx(arm_tool["position_m"], abs=1e-6)
        assert tool_pose.orientation_xyzw == pytest.approx(arm_tool["orientation_xyzw"], abs=1e-6)

        # Nonexistent frame is rejected even when frame_id == in_frame.
        with pytest.raises(RobotError) as bad_frame:
            resolve_transform(fb.transforms, "nonexistent_frame", "nonexistent_frame")
        assert bad_frame.value.code == "unsupported_parameter"

        # Camera pose resolved from live transforms matches rendered CameraImage.camera_pose within 1e-6 m.
        cam_pose, cam_cal = resolve_transform(fb.transforms, camera_name, "world")
        assert cam_cal == "sim_exact"
        frame = backend.capture(camera_name)[0]
        assert frame.image.calibration == "sim_exact"
        assert frame.image.camera_pose is not None
        assert cam_pose.position_m == pytest.approx(frame.image.camera_pose.position_m, abs=1e-6)

        # project <-> unproject round-trip for both depth_m and plane_z.
        pt = unproject(
            [frame.image.width / 2.0, frame.image.height / 2.0],
            frame.image,
            depth_m=0.5,
        )
        u, v, depth = project(pt, frame.image)
        assert u == pytest.approx(frame.image.width / 2.0, abs=1e-6)
        assert v == pytest.approx(frame.image.height / 2.0, abs=1e-6)
        assert depth == pytest.approx(0.5, abs=1e-6)
        pt_plane = unproject([u, v], frame.image, plane_z=pt[2])
        assert pt_plane == pytest.approx(pt, abs=1e-6)


def test_so101_mujoco_projects_desk_objects_and_executes_cartesian_delta_pose_and_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path / "home"))
    with (
        Journal(tmp_path / "so101.sqlite", "boot-so101") as journal,
        MujocoBackend(SystemClock(), rigs.find("so101"), smooth=True) as backend,
    ):
        runtime = Runtime("so101", backend, journal, boot_id="boot-so101")
        service = Service(
            {"so101": runtime},
            {"client-token": CLIENT, "operator-token": OPERATOR},
            "boot-so101",
            ServiceLimits(),
        )
        with serving(service) as url:
            store = TargetStore()
            store.connect(url, "client-token", "operator-token")
            store.save()

            # describe() derives live frames from Observation.transforms.
            assert cli_main(["--json", "describe"]) == 0
            desc = json.loads(capsys.readouterr().out)
            assert "gripperframe" in desc["frames"]
            assert "wrist_cam" in desc["frames"]

            # ground pose works in both world and base frames.
            assert cli_main(["--json", "ground", "pose", "gripperframe", "--in", "world"]) == 0
            before_pose = json.loads(capsys.readouterr().out)["pose"]
            assert cli_main(["--json", "ground", "pose", "gripperframe", "--in", "base"]) == 0
            assert json.loads(capsys.readouterr().out)["calibration"] == "sim_exact"

            # Open session and lift gripperframe by +3 cm in world Z via goal pose --delta!
            assert cli_main(["session", "open"]) == 0
            capsys.readouterr()
            assert cli_main(["--json", "observe"]) == 0
            gripper_before = json.loads(capsys.readouterr().out)["samples"]["arm"]["values"]["positions"]["gripper"]

            rc = cli_main(
                [
                    "--json",
                    "goal",
                    "pose",
                    "--delta",
                    "0",
                    "0",
                    "0.03",
                    "--position-tolerance",
                    "0.025",
                    "--orientation-tolerance",
                    "0.4",
                    "--wait",
                ]
            )
            assert rc == 0
            pose_goal = json.loads(capsys.readouterr().out)
            assert pose_goal["state"] == "succeeded"

            assert cli_main(["--json", "ground", "pose", "gripperframe", "--in", "world"]) == 0
            after_pose = json.loads(capsys.readouterr().out)["pose"]
            assert after_pose["position_m"][2] - before_pose["position_m"][2] == pytest.approx(0.03, abs=0.025)

            # Gripper joint stayed untouched during Cartesian arm move!
            assert cli_main(["--json", "observe"]) == 0
            gripper_after = json.loads(capsys.readouterr().out)["samples"]["arm"]["values"]["positions"]["gripper"]
            assert abs(gripper_after - gripper_before) < 0.03

            # Dry-run goal pose --delta in a non-world frame with --orientation rotates BOTH delta and orientation.
            assert cli_main(["--json", "ground", "pose", "gripperframe", "--in", "world"]) == 0
            tool_tf = json.loads(capsys.readouterr().out)["pose"]
            q_local = [0.0, 0.0, 0.70710678, 0.70710678]
            rc = cli_main(
                [
                    "--json",
                    "goal",
                    "pose",
                    "--delta",
                    "0",
                    "0",
                    "0.01",
                    "--frame",
                    "tool",
                    "--orientation",
                    *(str(v) for v in q_local),
                    "--dry-run",
                ]
            )
            assert rc == 0
            dry = json.loads(capsys.readouterr().out)
            expected_q = quat_mul(tool_tf["orientation_xyzw"], q_local)
            got_q = dry["contract"]["action"]["orientation_xyzw"]
            assert abs(sum(a * b for a, b in zip(got_q, expected_q, strict=True))) == pytest.approx(1.0, abs=1e-4)

            assert cli_main(["session", "close"]) == 0
            capsys.readouterr()

            # Universal `homunculus check --out DIR` runs end-to-end and writes a complete trace-v1 bundle!
            check_dir = tmp_path / "check_trace"
            assert cli_main(["--json", "check", "--hold", "0.2", "--out", str(check_dir)]) == 0
            report = json.loads(capsys.readouterr().out)
            assert report["passed"] is True
            assert (check_dir / "meta.json").is_file()
            assert (check_dir / "ticks.jsonl").is_file()
            assert (check_dir / "summary.json").is_file()
            frame_lines = (check_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()
            assert len(frame_lines) >= 1
            first_frame = json.loads(frame_lines[0])
            assert (check_dir / first_frame["file"]).is_file()
            # Ensure stripped CameraImage schema (no leaked ImageHandle fields).
            assert "handle" not in first_frame["camera_image"]
            assert "sensor" not in first_frame["camera_image"]


def test_load_calibration_boundary_validation_and_digest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path))
    assert load_calibration("arm-real") == (None, None)

    cal = RobotCalibration(
        joint_min_override={"shoulder_lift": -1.95},
        gripper_empty_rad=-0.10,
        gripper_open_rad=1.65,
        gripper_max_width_m=0.085,
        cameras={
            "wrist_cam": CameraCalibration(
                parent_frame="wrist",
                focal_px=[520.0, 520.0],
                principal_px=[320.0, 240.0],
                position_m=[0.0, 0.03, 0.02],
                orientation_xyzw=[0.0, 0.0, 0.0, 1.0],
                reprojection_error_px=0.62,
            )
        },
    )
    cal_path = tmp_path / "calibration" / "arm-real.json"
    cal_path.parent.mkdir(parents=True)
    cal_path.write_text(cal.model_dump_json(indent=2), encoding="utf-8")

    loaded, sha = load_calibration("arm-real")
    assert loaded == cal
    assert sha is not None and len(sha) == 12

    bad_path = tmp_path / "bad.json"
    bad_path.write_text('{"unknown_key": 123}', encoding="utf-8")
    with pytest.raises(StartupError, match="invalid calibration file"):
        load_calibration("arm-real", path=bad_path)

    with pytest.raises(StartupError, match="calibration file not found"):
        load_calibration("arm-real", path=tmp_path / "missing.json")

    # Schema boundary validation rejects unphysical optical/range values.
    with pytest.raises(ValidationError, match="positive"):
        CameraCalibration(
            parent_frame="wrist",
            focal_px=[0.0, 520.0],
            principal_px=[320.0, 240.0],
            position_m=[0.0, 0.0, 0.0],
            orientation_xyzw=[0.0, 0.0, 0.0, 1.0],
        )
    with pytest.raises(ValidationError, match="non-zero quaternion"):
        CameraCalibration(
            parent_frame="wrist",
            focal_px=[520.0, 520.0],
            principal_px=[320.0, 240.0],
            position_m=[0.0, 0.0, 0.0],
            orientation_xyzw=[0.0, 0.0, 0.0, 0.0],
        )
    with pytest.raises(ValidationError):
        RobotCalibration(gripper_max_width_m=0.0)
    with pytest.raises(ValidationError, match="less than max"):
        RobotCalibration(joint_min_override={"elbow_flex": 1.0}, joint_max_override={"elbow_flex": 0.5})


def test_model_kinematics_ik_reaches_target_on_so101_and_panda_without_stepping() -> None:
    so101_model = mujoco.MjModel.from_xml_path(str(mujoco_menagerie.get("robotstudio_so101").path() / "so101.xml"))
    kin = ModelKinematics(
        so101_model,
        joint_names=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
        tool_frame="gripperframe",
        calibration="nominal",
    )
    seed = {
        "shoulder_pan": 0.0,
        "shoulder_lift": -0.5,
        "elbow_flex": 0.3,
        "wrist_flex": 0.8,
        "wrist_roll": 0.0,
    }
    start_pos, _ = kin.tool_pose(seed)
    target_pos = [start_pos[0] + 0.04, start_pos[1] - 0.03, start_pos[2] + 0.03]
    solved = kin.ik_step(seed, target_pos, max_iters=30)
    reached_pos, _ = kin.tool_pose(solved)
    assert float(np.linalg.norm(np.array(reached_pos) - np.array(target_pos))) < 1e-3

    # Full 6-DOF pose (position + orientation) on 7-DOF Panda.
    panda_model = mujoco.MjModel.from_xml_path(str(mujoco_menagerie.get("franka_emika_panda").path() / "panda.xml"))
    panda_joints = [f"joint{i}" for i in range(1, 8)]
    panda_kin = ModelKinematics(panda_model, joint_names=panda_joints, tool_frame="hand", calibration="sim_exact")
    seed_panda = {
        "joint1": 0.0,
        "joint2": 0.0,
        "joint3": 0.0,
        "joint4": -1.57079,
        "joint5": 0.0,
        "joint6": 1.57079,
        "joint7": -0.7853,
    }
    p0, q0 = panda_kin.tool_pose(seed_panda)
    target_p = [p0[0] + 0.05, p0[1] - 0.04, p0[2] - 0.03]
    solved_p = panda_kin.ik_step(seed_panda, target_p, q0, max_iters=40)
    rp, rq = panda_kin.tool_pose(solved_p)
    assert float(np.linalg.norm(np.array(rp) - np.array(target_p))) < 1e-3
    assert abs(sum(a * b for a, b in zip(rq, q0, strict=True))) > 0.9999
