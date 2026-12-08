"""Tests for portable `homunculus.cameras` config, pinhole optics, MuJoCo parity, Runtime attachment, and CLI."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from homunculus import rigs
from homunculus.backends._camera import CameraSet, UndistortCamera
from homunculus.backends.fake import FakeBackend
from homunculus.cameras import (
    LENS_PRESETS,
    CameraDevice,
    CameraRig,
    CameraSpec,
    apply_cameras_to_spec,
    camera_rig_from_calibration,
    dumps_camera_rig_toml,
    euler_xyz_deg_to_xyzw,
    frustum_corners_optical,
    load_camera_rig,
    look_at_optical_xyzw,
    merge_camera_rigs,
    mujoco_wxyz_to_optical_xyzw,
    optical_xyzw_to_mujoco_wxyz,
    resolve_camera,
    resolve_intrinsics,
    save_camera_rig,
    transform_intrinsics,
)
from homunculus.cli import _parser, _serve_options
from homunculus.cli import main as cli_main
from homunculus.journal import Journal
from homunculus.kinematics import project, resolve_transform, rotate_vec
from homunculus.models import (
    TERMINAL_GOAL_STATES,
    CameraCalibration,
    GoalSubmit,
    RobotCalibration,
    SessionOpen,
    ToolPoseDelta,
    ToolPoseGoal,
)
from homunculus.runtime import Principal, Runtime, StartupError
from homunculus.studio_host import ManualClock


def test_preset_aspect_crop_and_fov_math() -> None:
    # Logitech C920 native 16:9 (70.42 x 43.30 deg) captured at 4:3 crops horizontally, keeping vertical FOV intact.
    c920_16_9 = resolve_intrinsics(CameraSpec(pos_m=[0, 0, 1], preset="logitech_c920", resolution=[1920, 1080]))
    c920_4_3 = resolve_intrinsics(CameraSpec(pos_m=[0, 0, 1], preset="logitech_c920", resolution=[640, 480]))
    assert c920_16_9.fovx_deg == pytest.approx(70.42, abs=0.1)
    assert c920_16_9.fovy_deg == pytest.approx(43.30, abs=0.1)
    assert c920_4_3.fovy_deg == pytest.approx(43.30, abs=0.1)
    assert c920_4_3.fovx_deg < 57.0
    assert c920_4_3.fovx_deg == pytest.approx(55.78, abs=0.2)

    # Vertical FOV round-trip
    fovy_spec = CameraSpec(pos_m=[0, 0, 1], resolution=[800, 600], fovy_deg=60.0)
    intr = resolve_intrinsics(fovy_spec)
    assert intr.fovy_deg == pytest.approx(60.0, abs=0.05)
    assert intr.fx == pytest.approx(intr.fy, rel=1e-6)


def test_pose_conversions_and_intrinsics_transforms() -> None:
    # Optical <-> MuJoCo quaternion round-trip
    q_opt = look_at_optical_xyzw([0.8, -0.4, 0.6], [0.2, 0.0, 0.1], roll_deg=15.0)
    q_mj = optical_xyzw_to_mujoco_wxyz(q_opt)
    q_back = mujoco_wxyz_to_optical_xyzw(q_mj)
    dot = abs(sum(a * b for a, b in zip(q_opt, q_back, strict=True)))
    assert dot == pytest.approx(1.0, abs=1e-6)

    # Euler XYZ orientation check (180 deg around X flips +Z -> -Z)
    q_flip = euler_xyz_deg_to_xyzw([180.0, 0.0, 0.0])
    assert rotate_vec(q_flip, [0.0, 0.0, 1.0]) == pytest.approx([0.0, 0.0, -1.0], abs=1e-6)

    # Look-at straight down singularity fallback does not produce NaN
    q_down = look_at_optical_xyzw([0.0, 0.0, 1.0], [0.0, 0.0, 0.0])
    assert all(math.isfinite(v) for v in q_down)
    fwd = rotate_vec(q_down, [0.0, 0.0, 1.0])
    assert fwd == pytest.approx([0.0, 0.0, -1.0], abs=1e-6)

    # Trim + clockwise 90 deg rotation moves pixel (u, v) -> (H' - v, u)
    w, h, fx, fy, cx, cy = 640, 480, 500.0, 520.0, 340.0, 210.0
    u0, v0 = 400.0, 150.0
    w2, h2, f2, c2 = transform_intrinsics(w, h, [fx, fy], [cx, cy], trim_bottom_px=40, rotate_deg=90)
    assert (w2, h2) == (440, 640)
    assert f2 == [520.0, 500.0]
    assert c2 == [440.0 - 210.0, 340.0]
    u2, v2 = 440.0 - v0, u0
    assert (u2 - c2[0]) / f2[0] == pytest.approx(-(v0 - cy) / fy, abs=1e-9)
    assert (v2 - c2[1]) / f2[1] == pytest.approx((u0 - cx) / fx, abs=1e-9)

    # Frustum corners for asymmetric principal point are exact
    intr = resolve_intrinsics(
        CameraSpec(pos_m=[0, 0, 0], resolution=[800, 450], focal_px=[610.0, 650.0], principal_px=[435.0, 195.0])
    )
    near_pts, far_pts = frustum_corners_optical(intr, near_m=0.2, far_m=1.0)
    assert len(near_pts) == 4 and len(far_pts) == 4
    tl = far_pts[0]
    assert intr.fx * tl[0] / tl[2] + intr.cx == pytest.approx(0.0, abs=1e-6)
    assert intr.fy * tl[1] / tl[2] + intr.cy == pytest.approx(0.0, abs=1e-6)


def test_merge_override_disable_replace_and_toml_roundtrip(tmp_path: Path) -> None:
    base = CameraRig(
        cameras={
            "wrist": CameraSpec(pos_m=[0.05, 0.0, 0.02], parent_frame="hand", fovy_deg=58.0, resolution=[640, 480]),
            "workspace": CameraSpec(
                pos_m=[0.8, -0.5, 0.6], look_at_m=[0.3, 0.0, 0.1], fovy_deg=50.0, resolution=[640, 480]
            ),
        }
    )
    overlay = CameraRig(
        cameras={
            # Partial override: change FOV and enable depth without retyping wrist pose
            "wrist": CameraSpec(fovy_deg=72.0, depth=True),
            # Disable default workspace camera
            "workspace": CameraSpec(enabled=False),
            # Add brand-new tripod camera using look_at_m + preset
            "tripod": CameraSpec(
                pos_m=[0.85, -0.40, 0.55],
                look_at_m=[0.3, 0.0, 0.1],
                preset="realsense_d435i_color",
                resolution=[960, 720],
            ),
        }
    )
    merged = merge_camera_rigs(base, overlay)
    assert set(merged.cameras) == {"wrist", "tripod"}
    assert merged.cameras["wrist"].pos_m == [0.05, 0.0, 0.02]
    assert merged.cameras["wrist"].parent_frame == "hand"
    assert merged.cameras["wrist"].fovy_deg == 72.0
    assert merged.cameras["wrist"].depth is True
    tripod = resolve_camera("tripod", merged.cameras["tripod"])
    assert tripod.depth is True  # inherited from realsense_d435i_color preset
    assert tripod.intrinsics.width == 960 and tripod.intrinsics.height == 720

    # Replace mode drops all base cameras
    replaced = merge_camera_rigs(
        base,
        CameraRig(
            replace=True,
            cameras={"only_cam": CameraSpec(pos_m=[1.0, 0.0, 0.5], look_at_m=[0.0, 0.0, 0.2], fovy_deg=55.0)},
        ),
    )
    assert replaced.replace is True
    assert list(replaced.cameras) == ["only_cam"]

    # TOML save & reload round-trip
    out = save_camera_rig(merged, tmp_path / "cameras.toml")
    reloaded, sha = load_camera_rig(out)
    assert len(sha) == 12
    assert set(reloaded.cameras) == {"wrist", "tripod"}
    assert reloaded.cameras["wrist"].fovy_deg == 72.0
    assert reloaded.cameras["tripod"].preset == "realsense_d435i_color"

    # Explicit RobotCalibration bridge
    cal = RobotCalibration(
        cameras={
            "wrist_cam": CameraCalibration(
                parent_frame="link6",
                focal_px=[512.0, 515.0],
                principal_px=[325.0, 238.0],
                position_m=[0.0, 0.04, 0.02],
                orientation_xyzw=[0.0, 0.0, 0.0, 1.0],
                reprojection_error_px=0.42,
            )
        }
    )
    cal_rig = camera_rig_from_calibration(cal)
    assert cal_rig.cameras["wrist_cam"].calibration == "calibrated"
    assert cal_rig.cameras["wrist_cam"].focal_px == [512.0, 515.0]


def test_mujoco_subpixel_pinhole_multires_depth_and_occlusion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mujoco = pytest.importorskip("mujoco")
    from homunculus.backends.mujoco import MujocoBackend

    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path / "home"))
    scene_xml = tmp_path / "optics_scene.xml"
    scene_xml.write_text(
        """<mujoco model="optics_test">
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 0.05" pos="0 0 0" rgba="0.2 0.2 0.2 1"/>
    <body name="red_ball" pos="0.15 -0.09 0.70">
      <geom name="red_ball_geom" type="sphere" size="0.02" rgba="1 0 0 1"/>
    </body>
    <body name="occluder" pos="0.50 0.0 0.70">
      <geom name="blocker_wall" type="box" size="0.02 0.25 0.25" rgba="0.2 0.2 0.9 1"/>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )

    cam_rig = CameraRig(
        replace=True,
        cameras={
            "pinhole_hd": CameraSpec(
                role="robot",
                parent_frame="world",
                pos_m=[0.0, 0.0, 0.0],
                orientation_xyzw=[0.0, 0.0, 0.0, 1.0],
                resolution=[800, 450],
                focal_px=[610.0, 650.0],
                principal_px=[435.0, 195.0],
                calibration="calibrated",
                depth=True,
                depth_range_m=[0.15, 2.5],
            ),
            "blocked_cam": CameraSpec(
                role="robot",
                parent_frame="world",
                pos_m=[0.90, 0.0, 0.70],
                look_at_m=[0.15, -0.09, 0.70],
                resolution=[320, 240],
                fovy_deg=55.0,
                depth=False,
            ),
        },
    )
    spec = mujoco.MjSpec.from_file(str(scene_xml))
    resolved = apply_cameras_to_spec(spec, cam_rig)
    assert set(resolved) == {"pinhole_hd", "blocked_cam"}
    model = spec.compile()
    assert model.vis.global_.offwidth >= 800
    assert model.vis.global_.offheight >= 450

    cam_file = save_camera_rig(cam_rig, tmp_path / "cameras.toml")
    clock = ManualClock()
    with (
        MujocoBackend(
            clock,
            rigs.find("panda"),
            scene=scene_xml,
            mount_pos=[-1.0, 0.0, 0.0],
            cameras=cam_file,
            clock_mode="stepped",
            authoring=True,
        ) as backend,
        Journal(tmp_path / "j.sqlite", "boot-cam") as journal,
    ):
        rt = Runtime("panda", backend, journal, boot_id="boot-cam", clock=clock)
        rt.tick()
        desc = rt.describe()
        cam_sensors = {s.id: s for s in desc.sensors if s.kind == "camera"}
        assert set(cam_sensors) == {"pinhole_hd", "blocked_cam"}
        assert {"pinhole_hd", "blocked_cam"} <= set(desc.frames)

        obs = rt.observe(["pinhole_hd", "blocked_cam"])
        hd_rgb = next(img for img in obs.images if img.sensor == "pinhole_hd" and img.kind == "rgb")
        hd_depth = next(img for img in obs.images if img.sensor == "pinhole_hd" and img.kind == "depth")
        lo_rgb = next(img for img in obs.images if img.sensor == "blocked_cam" and img.kind == "rgb")
        assert not any(img.sensor == "blocked_cam" and img.kind == "depth" for img in obs.images)

        assert (hd_rgb.width, hd_rgb.height) == (800, 450)
        assert hd_rgb.calibration == "calibrated"
        assert hd_rgb.focal_px == pytest.approx([610.0, 650.0], abs=1e-3)
        assert hd_rgb.principal_px == pytest.approx([435.0, 195.0], abs=1e-3)
        assert (lo_rgb.width, lo_rgb.height) == (320, 240)

        # Rendered red sphere centroid matches homunculus.kinematics.project() to < 1.2 px.
        _, jpeg_bytes = rt.image(hd_rgb.handle)
        rgb_arr = np.asarray(Image.open(io.BytesIO(jpeg_bytes)))
        assert rgb_arr.shape == (450, 800, 3)
        red_mask = (rgb_arr[:, :, 0] > 120) & (rgb_arr[:, :, 1] < 80) & (rgb_arr[:, :, 2] < 80)
        ys, xs = np.nonzero(red_mask)
        assert ys.size > 10
        u_meas, v_meas = float(xs.mean()) + 0.5, float(ys.mean()) + 0.5
        u_exp, v_exp, z_exp = project([0.15, -0.09, 0.70], hd_rgb, transforms=obs.transforms, frame_id="world")
        assert abs(u_meas - u_exp) < 1.2
        assert abs(v_meas - v_exp) < 1.2
        assert z_exp == pytest.approx(0.70, abs=1e-4)

        # Aligned metric float32 depth matches front surface (~0.68 m for r=0.02 sphere at z=0.70 m).
        _, depth_bytes = rt.image(hd_depth.handle)
        depth_arr = np.load(io.BytesIO(depth_bytes), allow_pickle=False)
        assert depth_arr.shape == (450, 800) and depth_arr.dtype == np.float32
        assert float(depth_arr[round(v_meas), round(u_meas)]) == pytest.approx(0.68, abs=0.025)

        # Raycast visibility & occlusion check.
        vis = {r["camera"]: r for r in backend.studio_check_visibility([0.15, -0.09, 0.70])}
        assert vis["pinhole_hd"]["visible"] is True
        assert vis["pinhole_hd"]["occluded"] is False
        assert vis["blocked_cam"]["in_fov"] is True
        assert vis["blocked_cam"]["occluded"] is True
        assert vis["blocked_cam"]["visible"] is False
        assert "blocker_wall" in (vis["blocked_cam"]["occluder"] or "")


def test_camera_frame_cartesian_delta_move(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("mujoco")
    from homunculus.backends.mujoco import MujocoBackend

    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path / "home"))
    clock = ManualClock()
    with (
        MujocoBackend(clock, rigs.find("panda"), clock_mode="stepped") as backend,
        Journal(tmp_path / "j.sqlite", "boot-cf") as journal,
    ):
        rt = Runtime("panda", backend, journal, boot_id="boot-cf", clock=clock)
        rt.tick()
        desc = rt.describe()
        pose_binding = next(b for b in desc.profiles if b.profile == "tool.pose.linear/1")
        assert {"workspace", "wrist"} <= set(pose_binding.limits.frames)

        client = Principal("test")
        sess = rt.open_session(client, SessionOpen(request_id="s1", context_id=desc.context_id))
        before = rt.observe()
        start_tool = before.samples["arm"].values["tool"]["position_m"]
        cam_tf, _ = resolve_transform(before.transforms, "workspace", "world")

        delta_cam = [0.04, 0.0, 0.0]
        expected_world_dp = rotate_vec(cam_tf.orientation_xyzw, delta_cam)

        goal_ref = rt.submit_goal(
            client,
            GoalSubmit(
                request_id="g1",
                session_id=sess.session_id,
                context_id=desc.context_id,
                action=ToolPoseGoal(
                    profile="tool.pose.linear/1",
                    target="arm",
                    frame_id="workspace",
                    delta_pose=ToolPoseDelta(position_m=delta_cam, orientation_xyzw=[0.0, 0.0, 0.0, 1.0]),
                    speed_m_s=0.15,
                ),
            ),
        )
        for _ in range(400):
            clock.advance(0.01)
            rt.tick()
            if rt.goal(goal_ref.goal_id).state in TERMINAL_GOAL_STATES:
                break
        assert rt.goal(goal_ref.goal_id).state == "succeeded"
        end_tool = rt.observe().samples["arm"].values["tool"]["position_m"]
        actual_dp = [e - s for e, s in zip(end_tool, start_tool, strict=True)]
        assert actual_dp == pytest.approx(expected_world_dp, abs=0.015)


def test_cli_cameras_commands_and_serve_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["--json", "cameras", "presets"]) == 0
    presets = json.loads(capsys.readouterr().out)
    assert any(p["name"] == "realsense_d435i_color" for p in presets)
    assert len(presets) == len(LENS_PRESETS)

    out_toml = tmp_path / "starter.toml"
    assert cli_main(["--json", "cameras", "init", "--out", str(out_toml)]) == 0
    init_res = json.loads(capsys.readouterr().out)
    assert Path(init_res["path"]) == out_toml.resolve()
    assert out_toml.is_file()

    assert cli_main(["--json", "cameras", "inspect", str(out_toml)]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["replace"] is False
    assert inspected["cameras"][0]["name"] == "overhead"
    assert inspected["cameras"][0]["depth"] is True

    # --cameras forwards at top level of `serve`, never stuffed into motor backend kwargs.
    args = _parser().parse_args(["demo", "start", "panda", "--cameras", str(out_toml)])
    serve_opts = _serve_options(args)
    assert "--cameras" in serve_opts
    assert serve_opts[serve_opts.index("--cameras") + 1] == str(out_toml.resolve())
    assert not any(tok.startswith("cameras=") for tok in serve_opts)

    with pytest.raises(StartupError, match="camera config file not found"):
        load_camera_rig(tmp_path / "missing.toml")

    text = dumps_camera_rig_toml(CameraRig(replace=True))
    assert "version = 1" in text and "replace = true" in text


def test_runtime_camera_attachment_undistortion_and_parent_frame_validation(tmp_path: Path) -> None:
    class _StubCam:
        def __init__(self, device: str, w: int, h: int, jpeg: bytes) -> None:
            self.device, self.width, self.height, self._jpeg = device, w, h, jpeg

        def latest(self, timeout_s: float = 3.0) -> tuple[bytes, float]:
            return self._jpeg, 1.5

    # Synthetic JPEG with known radial distortion k1=-0.35
    w, h = 160, 120
    fx, fy, cx, cy = 140.0, 140.0, 80.0, 60.0
    k1 = -0.35
    u_target = 145.0
    x = (u_target - cx) / fx
    u_dist = round((x * (1.0 + k1 * x * x)) * fx + cx)
    raw_arr = np.zeros((h, w, 3), dtype=np.uint8)
    raw_arr[57:64, u_dist - 3 : u_dist + 4, 0] = 255
    buf = io.BytesIO()
    Image.fromarray(raw_arr, mode="RGB").save(buf, format="JPEG", quality=98)
    distorted_jpeg = buf.getvalue()

    undist = UndistortCamera(_StubCam("usb0", w, h, distorted_jpeg), [fx, fy], [cx, cy], [k1, 0.0, 0.0, 0.0, 0.0])
    assert undist.focal_px == [fx, fy]
    assert undist.principal_px == [cx, cy]
    out_arr = np.asarray(Image.open(io.BytesIO(undist.latest()[0])))
    _, xs = np.nonzero((out_arr[:, :, 0] > 120) & (out_arr[:, :, 1] < 80))
    assert xs.size > 0 and float(xs.mean()) == pytest.approx(u_target, abs=1.0)

    # Core Runtime attaches cameras to ANY motor backend (zero camera code in FakeBackend).
    rig = CameraRig(
        replace=True,
        cameras={
            "overhead": CameraSpec(
                role="robot",
                parent_frame="world",
                pos_m=[0.6, -0.3, 0.5],
                look_at_m=[0.25, 0.0, 0.05],
                resolution=[w, h],
                focal_px=[fx, fy],
                principal_px=[cx, cy],
                distortion=[k1, 0.0, 0.0, 0.0, 0.0],
                calibration="calibrated",
            ),
            "raw_usb": CameraSpec(role="robot", calibration="uncalibrated"),
            "side_view": CameraSpec(
                role="spectator",
                parent_frame="world",
                pos_m=[0.0, -0.8, 0.4],
                look_at_m=[0.25, 0.0, 0.1],
                resolution=[w, h],
                fovy_deg=55.0,
            ),
        },
    )
    clock = ManualClock()
    with (
        Journal(tmp_path / "j.sqlite", "boot-att") as journal,
        FakeBackend("arm", clock) as backend,
        CameraSet(
            camera_layers=[rig],
            clock=clock,
            clock_id="fake_execution",
            world_id="w0",
            started_host=0.0,
            injected_sources={
                "overhead": _StubCam("dev0", w, h, distorted_jpeg),
                "raw_usb": _StubCam("dev1", w, h, distorted_jpeg),
                "side_view": _StubCam("dev2", w, h, distorted_jpeg),
            },
            cameras_sha="abc123456789",
        ) as cam_set,
    ):
        rt = Runtime("fake-arm", backend, journal, boot_id="boot-att", clock=clock, cameras=cam_set)
        desc = rt.describe()
        sensors = {s.id: s for s in desc.sensors}
        assert sensors["overhead"].kind == "camera"
        assert sensors["raw_usb"].kind == "camera"
        assert sensors["side_view"].kind == "spectator_camera"
        assert "overhead" in desc.frames and "raw_usb" not in desc.frames
        assert desc.revisions["cameras_sha256"] == "abc123456789"

        obs = rt.observe(["overhead", "raw_usb"])
        imgs = {img.sensor: img for img in obs.images}
        assert imgs["overhead"].calibration == "calibrated"
        assert imgs["overhead"].camera_pose is not None
        assert imgs["overhead"].camera_pose.position_m == pytest.approx([0.6, -0.3, 0.5])
        assert imgs["raw_usb"].calibration == "uncalibrated"
        assert imgs["raw_usb"].camera_pose is None

        # Spectator camera serves live video frames through Runtime.video_frame().
        assert rt.video_frame("side_view").image.kind == "rgb"

    # Mounting on an unknown parent frame fails fast at Runtime startup.
    bad_rig = CameraRig(
        cameras={"bad": CameraSpec(parent_frame="nonexistent_link", pos_m=[0.0, 0.0, 0.1], fovy_deg=60.0)}
    )
    with (
        Journal(tmp_path / "j2.sqlite", "boot-bad") as journal,
        FakeBackend("arm", clock) as backend,
        CameraSet(
            camera_layers=[bad_rig],
            clock=clock,
            clock_id="fake_execution",
            world_id="w0",
            started_host=0.0,
            injected_sources={"bad": _StubCam("dev0", w, h, distorted_jpeg)},
        ) as bad_set,
        pytest.raises(StartupError, match="nonexistent_link"),
    ):
        Runtime("fake-arm", backend, journal, boot_id="boot-bad", clock=clock, cameras=bad_set)


def test_sim_over_real_overlay_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("mujoco")
    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path / "home"))

    cam_toml = save_camera_rig(
        CameraRig(
            cameras={
                "overhead": CameraSpec(
                    role="robot",
                    parent_frame="world",
                    pos_m=[0.7, -0.4, 0.6],
                    look_at_m=[0.3, 0.0, 0.2],
                    resolution=[320, 240],
                    focal_px=[295.4, 296.1],
                    principal_px=[164.2, 118.5],
                    calibration="calibrated",
                    device=CameraDevice(driver="avfoundation", source="0", fps=30),
                )
            }
        ),
        tmp_path / "cameras.toml",
    )
    real_img_path = tmp_path / "real.jpg"
    Image.fromarray(np.full((240, 320, 3), 40, dtype=np.uint8), mode="RGB").save(real_img_path, format="JPEG")
    out_overlay = tmp_path / "overlay.jpg"

    rc = cli_main(
        [
            "--json",
            "cameras",
            "overlay",
            "panda",
            "--cameras",
            str(cam_toml),
            "--camera",
            "overhead",
            "--image",
            str(real_img_path),
            "--joints",
            json.dumps({"joint1": 0.1}),
            "--out",
            str(out_overlay),
        ]
    )
    assert rc == 0
    res = json.loads(capsys.readouterr().out)
    assert Path(res["out"]) == out_overlay.resolve()
    with Image.open(out_overlay) as overlay_img:
        assert overlay_img.size == (320, 240)
