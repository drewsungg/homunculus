"""Tests for M3: ground clearance, doctor, describe notes, auto-session, observe --crop, and unchanged warning."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import numpy as np
import pytest
from conftest import CLIENT, OPERATOR, serving
from PIL import Image

from homunculus.backends.fake import FakeBackend
from homunculus.clearance import compute_clearance
from homunculus.cli import main as cli_main
from homunculus.journal import Journal
from homunculus.kinematics import quat_to_mat
from homunculus.models import CameraImage, FrameTransform, Pose, SensorInfo, ServiceLimits
from homunculus.runtime import BackendFacts, Clock, Feedback, Frame, Runtime, SystemClock
from homunculus.server import Service


def _pitched_head_camera(pitch_deg: float = 47.6, height_m: float = 1.15) -> tuple[CameraImage, np.ndarray, np.ndarray]:
    """Synthetic pinhole camera pitched downward by pitch_deg, looking at a flat z=0 floor."""
    pitch = math.radians(pitch_deg)
    # Build camera-to-base rotation: optical +z forward/down, optical +x right (-y), optical +y down.
    z_opt = np.array([math.cos(pitch), 0.0, -math.sin(pitch)])
    x_opt = np.array([0.0, -1.0, 0.0])
    y_opt = np.cross(z_opt, x_opt)
    # Convert 3x3 rotation to xyzw quaternion via Shepperd's method.
    r = np.column_stack((x_opt, y_opt, z_opt))
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    s = 2.0 * math.sqrt(max(1e-12, 1.0 + tr))
    qw = 0.25 * s
    qx = float((r[2, 1] - r[1, 2]) / s)
    qy = float((r[0, 2] - r[2, 0]) / s)
    qz = float((r[1, 0] - r[0, 1]) / s)

    width, height = 160, 120
    fx = fy = 120.0
    cx, cy = 80.0, 60.0
    pos = np.array([0.05, 0.0, height_m], dtype=np.float64)
    cam = CameraImage(
        kind="rgb",
        media_type="image/jpeg",
        width=width,
        height=height,
        clock_id="wall",
        clock_epoch="boot",
        capture_time_ns="1000",
        calibration="nominal",
        focal_px=[fx, fy],
        principal_px=[cx, cy],
        camera_pose=Pose(frame_id="base_heading", position_m=pos.tolist(), orientation_xyzw=[qx, qy, qz, qw]),
    )
    rot = np.array(quat_to_mat([qx, qy, qz, qw]), dtype=np.float64)
    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_cam = np.stack(((us - cx) / fx, (vs - cy) / fy, np.ones_like(us)), axis=-1)
    dirs_base = dirs_cam @ rot.T
    # Ray-plane intersection with floor z = 0: pos[2] + t * dir_z = 0 -> t = -pos[2] / dir_z.
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dirs_base[..., 2] < -1e-4, -pos[2] / dirs_base[..., 2], np.nan)
    depth = np.where((t > 0.15) & (t < 6.0), t, np.nan).astype(np.float32)
    return cam, depth, pos + dirs_base * depth[..., None]


def test_compute_clearance_floor_corridor_and_obstacles() -> None:
    cam, depth, _pts = _pitched_head_camera()

    # Clear floor: no obstacles in corridor, blind zone ~0.5-0.7 m, visible floor > 2 m.
    clear = compute_clearance(depth, cam, camera="head", corridor_width_m=0.6)
    assert clear.floor_z_m == pytest.approx(0.0, abs=0.03)
    assert 0.35 <= clear.blind_zone_m <= 0.9
    assert clear.free_ahead_m == pytest.approx(clear.visible_floor_max_m, abs=0.05)
    assert clear.nearest_left_m is None and clear.nearest_right_m is None
    assert clear.recommended_step_m > 0.5

    # Place a box across the corridor at x = 1.15 m, height 0.4 m (by pulling depth closer where rays hit it).
    depth_obs = depth.copy()
    rot = np.array(quat_to_mat(cam.camera_pose.orientation_xyzw), dtype=np.float64)
    pos = np.array(cam.camera_pose.position_m, dtype=np.float64)
    # Any pixel whose ray hits plane x = 1.15 with |y| <= 0.25 and 0.0 <= z <= 0.40 gets depth at x = 1.15.
    us, vs = np.meshgrid(np.arange(cam.width, dtype=np.float64), np.arange(cam.height, dtype=np.float64))
    dirs_cam = np.stack(((us - 80.0) / 120.0, (vs - 60.0) / 120.0, np.ones_like(us)), axis=-1)
    dirs_base = dirs_cam @ rot.T
    t_box = (1.15 - pos[0]) / dirs_base[..., 0]
    hit_y = pos[1] + t_box * dirs_base[..., 1]
    hit_z = pos[2] + t_box * dirs_base[..., 2]
    box_mask = (t_box > 0.2) & (np.abs(hit_y) <= 0.22) & (hit_z >= 0.0) & (hit_z <= 0.45)
    depth_obs[box_mask] = t_box[box_mask].astype(np.float32)

    blocked = compute_clearance(depth_obs, cam, camera="head", corridor_width_m=0.6)
    assert blocked.free_ahead_m == pytest.approx(1.15, abs=0.08)
    assert blocked.recommended_step_m == pytest.approx(0.90, abs=0.08)

    # Lateral obstacle to the left (y in [0.5, 0.8], x = 1.15) leaves corridor ahead clear.
    depth_side = depth.copy()
    side_mask = (t_box > 0.2) & (hit_y >= 0.50) & (hit_y <= 0.85) & (hit_z >= 0.0) & (hit_z <= 0.50)
    depth_side[side_mask] = t_box[side_mask].astype(np.float32)
    lateral = compute_clearance(depth_side, cam, camera="head", corridor_width_m=0.6)
    assert lateral.free_ahead_m > 2.0
    assert lateral.nearest_left_m is not None
    assert lateral.nearest_left_m == pytest.approx(0.20, abs=0.08)
    assert lateral.nearest_right_m is None


class _QoLFakeG1(FakeBackend):
    """Fake G1 with notes, real JPEG + depth image, and base_heading transform."""

    def __init__(self, clock: Clock) -> None:
        super().__init__("g1", clock)
        self._cam_template, self._depth, _ = _pitched_head_camera()
        img = Image.new("RGB", (self._cam_template.width, self._cam_template.height), (40, 120, 200))
        buf = io.BytesIO()
        img.save(buf, "JPEG")
        self._jpeg = buf.getvalue()
        dbuf = io.BytesIO()
        np.save(dbuf, self._depth)
        self._depth_bytes = dbuf.getvalue()

    def describe(self) -> BackendFacts:
        facts = super().describe()
        facts.info = facts.info.model_copy(
            update={"notes": ["head camera: D435i at 47.6 deg downward pitch", "base: closed-loop moves enabled"]}
        )
        facts.sensors = [
            *facts.sensors,
            SensorInfo(id="head", kind="camera", provenance="fake", description="synthetic D435i"),
        ]
        return facts

    def advance(self) -> Feedback:
        fb = super().advance()
        pose = fb.samples["base"].values["positions"]
        yaw = float(pose["yaw_rad"])
        fb.transforms = [
            FrameTransform(
                parent="world",
                child="base_heading",
                position_m=[float(pose["x_m"]), float(pose["y_m"]), 0.0],
                orientation_xyzw=[0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)],
                calibration="nominal",
            )
        ]
        return fb

    def capture(self, sensor: str) -> list[Frame]:
        if sensor != "head":
            return []
        now_ns = str(int(self._clock.now() * 1e9))
        rgb = self._cam_template.model_copy(update={"capture_time_ns": now_ns})
        depth = rgb.model_copy(update={"kind": "depth", "media_type": "application/x-npy"})
        return [Frame(rgb, self._jpeg), Frame(depth, self._depth_bytes)]


def test_cli_qol_doctor_clearance_notes_auto_session_crop_and_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path / "home"))
    # Before connecting: doctor fails cleanly with fix hint.
    assert cli_main(["--json", "doctor"]) == 1
    bad_doc = json.loads(capsys.readouterr().out)
    assert bad_doc["passed"] is False
    assert any(c["name"] == "target" and c["status"] == "FAIL" and c["fix"] for c in bad_doc["checks"])

    with (
        Journal(tmp_path / "journal.sqlite", "boot-qol") as journal,
        _QoLFakeG1(SystemClock()) as backend,
    ):
        runtime = Runtime("g1", backend, journal, boot_id="boot-qol")
        service = Service(
            {"g1": runtime},
            {"client-token": CLIENT, "operator-token": OPERATOR},
            "boot-qol",
            ServiceLimits(),
        )
        with serving(service) as url:
            assert cli_main(["connect", url, "--token", "client-token", "--operator-token", "operator-token"]) == 0
            capsys.readouterr()

            # 1. doctor passes when healthy.
            assert cli_main(["--json", "doctor"]) == 0
            good_doc = json.loads(capsys.readouterr().out)
            assert good_doc["passed"] is True
            assert all(c["status"] == "OK" for c in good_doc["checks"])

            # 2. describe prints BackendInfo.notes.
            assert cli_main(["describe"]) == 0
            desc_text = capsys.readouterr().out
            assert "notes" in desc_text
            assert "D435i at 47.6 deg downward pitch" in desc_text

            # 3. ground clearance works end-to-end.
            assert cli_main(["--json", "ground", "clearance", "--camera", "head", "--width", "0.6"]) == 0
            clr = json.loads(capsys.readouterr().out)
            assert clr["free_ahead_m"] > 1.5
            assert clr["blind_zone_m"] > 0.3

            # 4. --no-session refuses when no session is open.
            assert cli_main(["goal", "move", "--forward", "0.2", "--no-session", "--wait"]) != 0
            capsys.readouterr()

            # 5. Auto-session opens and closes cleanly on --wait without explicit `session open`.
            assert cli_main(["--json", "goal", "move", "--forward", "0.25", "--wait"]) == 0
            moved = json.loads(capsys.readouterr().out)
            assert moved["state"] == "succeeded"
            assert cli_main(["--json", "describe"]) == 0
            desc_after = json.loads(capsys.readouterr().out)
            assert desc_after["session"]["held"] is False

            # 6. observe --crop saves zoomed JPEG.
            assert cli_main(["--json", "observe", "--camera", "head", "--crop", "20", "15", "40", "30"]) == 0
            obs_crop = json.loads(capsys.readouterr().out)
            rgb_entry = next(img for img in obs_crop["images"] if img["kind"] == "rgb")
            crop_file = Path(rgb_entry["crop_file"])
            assert crop_file.is_file()
            with Image.open(crop_file) as cropped_img:
                assert cropped_img.size == (40, 30)

            # 7. observe --follow warns when pose is unchanged across consecutive captures.
            assert cli_main(["--json", "observe", "--follow", "--every", "0.02", "--count", "2"]) == 0
            captured = capsys.readouterr()
            lines = [json.loads(line) for line in captured.out.strip().splitlines()]
            assert len(lines) == 2
            assert lines[0].get("unchanged") is None
            assert lines[1]["unchanged"] is True
            assert "unchanged" in captured.err
