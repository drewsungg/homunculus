"""End-to-end tests for `homunculus-studio`: real goals, bit-exact checkpoints, scene+rig composition,
custom backend `.py` loading, `TaskHooks`, and pure-CLI `oracle.sh` replay parity."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest
from homunculus_studio.server import create_app
from homunculus_studio.session import LocalLaunch, StudioSession


def _parse_ndjson(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


@asynccontextmanager
async def _studio_client(session: StudioSession) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(session)
    with session:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://studio") as client:
            yield client


def test_studio_preview_execute_bit_exact_restore_unproject_and_export(tmp_path: Path) -> None:
    async def run() -> None:
        session = StudioSession(
            LocalLaunch(rig="panda", smooth=True, clock_mode="stepped"),
            studio_root=tmp_path / "studio",
            session_id="test_panda",
        )
        async with _studio_client(session) as client:
            boot = (await client.get("/api/bootstrap")).json()
            assert boot["capabilities"]["has_3d_scene"] is True
            assert boot["capabilities"]["has_checkpoints"] is True
            assert boot["capabilities"]["clock_mode"] == "stepped"
            assert boot["active_node_id"] == "n_0000"

            # Scene & meshes endpoints serve direct MjModel geometry.
            assert (await client.get("/api/scene")).json()["n_visual"] > 10
            assert (await client.get("/api/meshes.bin")).status_code == 200

            # Non-mutating kinematic preview leaves live sim_time at 0.
            home_q = boot["observation"]["samples"]["arm"]["values"]["positions"]
            prev = await client.post(
                "/api/preview",
                json={"joint_positions": {"joint1": home_q["joint1"] + 0.15}},
            )
            assert prev.status_code == 200
            assert prev.json()["preview"]["reachable"] is True
            assert (await client.get("/api/bootstrap")).json()["sim_time_s"] == 0.0

            # Execute real homunculus joints.smooth/1 goal through NDJSON stream -> n_0001.
            target_q = dict(home_q)
            target_q["joint1"] = round(home_q["joint1"] + 0.12, 4)
            action1 = {
                "profile": "joints.smooth/1",
                "target": "arm",
                "positions": target_q,
            }
            r1 = await client.post("/api/execute", json={"action": action1, "label": "swing_j1"})
            assert r1.status_code == 200
            evs1 = _parse_ndjson(r1.text)
            done1 = [e for e in evs1 if e["type"] == "done"][-1]
            assert done1["goal"]["state"] == "succeeded"
            assert done1["node"]["node_id"] == "n_0001"
            assert done1["node"]["is_playable"] is True
            assert done1["node"]["edge"]["cli"][:2] == ["goal", "joints"]

            # Branch A from n_0001: close gripper to 0.03 m -> n_0002.
            grip_action = {"profile": "gripper.width/1", "target": "gripper", "width_m": 0.03}
            resp_a = await client.post("/api/execute", json={"action": grip_action})
            done_a = [e for e in _parse_ndjson(resp_a.text) if e["type"] == "done"][-1]
            q_a = done_a["node"]["samples"]["arm"]["positions"]
            g_a = done_a["node"]["samples"]["gripper"]["positions"]

            # Restore n_0001 and execute identical Branch B -> n_0003; assert bit-exact equality!
            rest = await client.post("/api/restore", json={"node_id": "n_0001"})
            assert rest.status_code == 200
            resp_b = await client.post("/api/execute", json={"action": grip_action})
            done_b = [e for e in _parse_ndjson(resp_b.text) if e["type"] == "done"][-1]
            q_b = done_b["node"]["samples"]["arm"]["positions"]
            g_b = done_b["node"]["samples"]["gripper"]["positions"]
            assert q_a == q_b
            assert g_a == g_b

            # Camera observe + MuJoCo raycast click-to-unproject.
            obs_r = await client.post("/api/observe", json={"camera": "workspace"})
            assert obs_r.status_code == 200
            obs_doc = obs_r.json()
            unp = (
                await client.post(
                    "/api/unproject",
                    json={"camera": "workspace", "u": obs_doc["width"] * 0.5, "v": obs_doc["height"] * 0.5},
                )
            ).json()
            assert unp["is_valid"] is True
            assert unp["method"] == "raycast"
            assert len(unp["world_xyz"]) == 3

            # Export pure homunculus CLI oracle.sh + actions.jsonl from n_0003.
            exp = (await client.post("/api/export", json={"target": "oracle", "leaf_node_id": "n_0003"})).json()
            assert exp["step_count"] == 2
            assert "goal joints" in exp["script_text"]
            assert "goal gripper 0.03 --on gripper --wait" in exp["script_text"]
            return [Path(p) for p in exp["artifact_paths"]]

    for path in anyio.run(run):
        assert path.is_file()


def test_scene_composition_task_hooks_and_precarious_fork(tmp_path: Path) -> None:
    scene_xml = tmp_path / "peg_scene.xml"
    scene_xml.write_text(
        """<mujoco model="peg_task">
          <worldbody>
            <light pos="0 0 2.5" dir="0 0 -1"/>
            <geom name="floor" type="plane" size="2 2 0.1" rgba="0.3 0.3 0.3 1"/>
            <site name="robot_mount" pos="0.15 0.0 0.0" quat="1 0 0 0"/>
            <body name="task_cube" pos="0.60 0.0 0.03">
              <freejoint name="task_cube_free"/>
              <geom name="task_cube_geom" type="box" size="0.03 0.03 0.03" rgba="0.9 0.2 0.2 1"/>
            </body>
            <camera name="task_front" pos="1.3 0.0 0.7" xyaxes="0 1 0 -0.5 0 0.86" fovy="52"/>
          </worldbody>
        </mujoco>""",
        encoding="utf-8",
    )

    hooks_file = tmp_path / "peg_hooks.py"
    hooks_file.write_text(
        """from __future__ import annotations
import mujoco
from homunculus.studio_host import PerturbationParam, PerturbationSpec, TaskHooks

class PegHooks(TaskHooks):
    def __init__(self) -> None:
        self.shifts = 0

    def snapshot_extra(self) -> dict:
        return {"shifts": self.shifts}

    def restore_extra(self, state: dict) -> None:
        self.shifts = int(state.get("shifts", 0))

    def grade_preview(self, model, data) -> dict:
        bid = model.body("env_task_cube").id
        pos = data.xpos[bid].tolist()
        outcome = "SAFE_SUCCESS" if pos[0] > 0.62 else "SAFE_FAILURE"
        return {"outcome": outcome, "cube_x": round(pos[0], 4), "shifts": self.shifts}

    def perturbations(self) -> list[PerturbationSpec]:
        return [PerturbationSpec(
            kind="shift_cube",
            label="Shift Cube",
            params=[PerturbationParam(key="dx", label="dx (m)", default=0.04, step=0.01)],
        )]

    def apply_perturbation(self, kind: str, params: dict, model, data) -> None:
        if kind != "shift_cube":
            raise ValueError(f"unknown {kind}")
        jid = model.joint("env_task_cube_free").id
        adr = int(model.jnt_qposadr[jid])
        data.qpos[adr] += float(params.get("dx", 0.04))
        self.shifts += 1
        mujoco.mj_forward(model, data)
""",
        encoding="utf-8",
    )

    async def run() -> None:
        session = StudioSession(
            LocalLaunch(
                rig="panda",
                scene=scene_xml,
                hooks_spec=f"{hooks_file}:PegHooks",
                clock_mode="stepped",
            ),
            studio_root=tmp_path / "studio",
        )
        async with _studio_client(session) as client:
            boot = (await client.get("/api/bootstrap")).json()
            assert boot["capabilities"]["has_grader"] is True
            assert boot["capabilities"]["has_perturbations"] is True
            cam_ids = [s["id"] for s in boot["description"]["sensors"] if s["kind"] == "camera"]
            assert "env_task_front" in cam_ids
            assert boot["nodes"][0]["grade_preview"]["outcome"] == "SAFE_FAILURE"

            forked = await client.post(
                "/api/fork",
                json={"parent_node_id": "n_0000", "kind": "shift_cube", "params": {"dx": 0.05}},
            )
            assert forked.status_code == 200
            f_node = forked.json()["node"]
            assert f_node["is_precarious_root"] is True
            assert f_node["grade_preview"]["outcome"] == "SAFE_SUCCESS"
            assert f_node["grade_preview"]["shifts"] == 1

            step = await client.post(
                "/api/execute",
                json={"action": {"profile": "gripper.width/1", "target": "gripper", "width_m": 0.05}},
            )
            assert step.status_code == 200
            ds = (await client.post("/api/export", json={"target": "dataset"})).json()
            assert ds["trajectory_steps"] == 1

            restored = (await client.post("/api/restore", json={"node_id": "n_0000"})).json()
            assert restored["node"]["grade_preview"]["shifts"] == 0
            return [Path(p) for p in ds["artifact_paths"]]

    for path in anyio.run(run):
        assert path.is_file()


def test_custom_local_movement_backend_file(tmp_path: Path) -> None:
    custom_file = tmp_path / "my_motion.py"
    custom_file.write_text(
        """from homunculus.backends.fake import robots as fake_robots
def robots() -> dict:
    return {"custom_bot": next(iter(fake_robots().values()))}
""",
        encoding="utf-8",
    )

    async def run() -> None:
        session = StudioSession(
            LocalLaunch(backend=f"{custom_file}:robots"),
            studio_root=tmp_path / "studio",
        )
        async with _studio_client(session) as client:
            boot = (await client.get("/api/bootstrap")).json()
            assert boot["description"]["robot_id"] == "custom_bot"
            assert boot["capabilities"]["has_3d_scene"] is False
            hand_binding = next(p for p in boot["description"]["profiles"] if p["profile"] == "hand.posture/1")
            posture = next(iter(hand_binding["limits"]["postures"]))
            res = await client.post(
                "/api/execute",
                json={"action": {"profile": "hand.posture/1", "target": hand_binding["target"], "posture": posture}},
            )
            assert res.status_code == 200
            done = [e for e in _parse_ndjson(res.text) if e["type"] == "done"][-1]
            assert done["goal"]["state"] == "succeeded"
            exp = (await client.post("/api/export", json={"target": "oracle"})).json()
            assert f"goal hand {posture} --on {hand_binding['target']} --wait" in exp["script_text"]

    anyio.run(run)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def _running_serve(hom_bin: str, svc_home: Path, port: int, env: dict[str, str]) -> Iterator[None]:
    with subprocess.Popen(
        [
            hom_bin,
            "serve",
            "--backend",
            "mujoco",
            "--backend-arg",
            "rig=panda",
            "--backend-arg",
            "smooth=true",
            "--home",
            str(svc_home),
            "--port",
            str(port),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as proc:
        try:
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                if (svc_home / "service.json").is_file():
                    try:
                        if httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=1.0).status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                time.sleep(0.15)
            else:
                raise AssertionError("homunculus serve did not become ready in time")
            yield
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def test_exported_oracle_sh_replays_verbatim_against_real_homunculus_serve(tmp_path: Path) -> None:
    async def author() -> tuple[Path, float, float]:
        session = StudioSession(
            LocalLaunch(rig="panda", smooth=True, clock_mode="stepped"),
            studio_root=tmp_path / "studio",
        )
        async with _studio_client(session) as client:
            boot = (await client.get("/api/bootstrap")).json()
            home_q = dict(boot["observation"]["samples"]["arm"]["values"]["positions"])
            moved_q = dict(home_q)
            moved_q["joint1"] = round(home_q["joint1"] + 0.15, 4)

            await client.post(
                "/api/execute",
                json={
                    "action": {
                        "profile": "joints.smooth/1",
                        "target": "arm",
                        "positions": moved_q,
                    },
                    "label": "rotate_base",
                },
            )
            await client.post(
                "/api/execute",
                json={
                    "action": {"profile": "gripper.width/1", "target": "gripper", "width_m": 0.025},
                    "label": "pinch",
                },
            )
            exp = (await client.post("/api/export", json={"target": "oracle"})).json()
            leaf = (await client.get("/api/bootstrap")).json()["nodes"][-1]
            return (
                Path(exp["artifact_paths"][0]),
                leaf["samples"]["arm"]["positions"]["joint1"],
                leaf["samples"]["gripper"]["width_m"],
            )

    oracle_sh, studio_j1, studio_width = anyio.run(author)

    hom_bin = str(Path(sys.executable).parent / "homunculus")
    port = _free_port()
    svc_home = tmp_path / "svc_home"
    cli_home = tmp_path / "cli_home"
    env = {**os.environ, "HOMUNCULUS_HOME": str(cli_home), "HOMUNCULUS_BIN": hom_bin}

    with _running_serve(hom_bin, svc_home, port, env):
        subprocess.run([hom_bin, "connect", "--home", str(svc_home)], env=env, check=True, capture_output=True)
        replay = subprocess.run(["bash", str(oracle_sh)], env=env, capture_output=True, text=True)
        assert replay.returncode == 0, f"oracle.sh failed:\n{replay.stdout}\n{replay.stderr}"

        obs_proc = subprocess.run([hom_bin, "--json", "observe"], env=env, check=True, capture_output=True, text=True)
        obs = json.loads(obs_proc.stdout)
        replayed_j1 = obs["samples"]["arm"]["values"]["positions"]["joint1"]
        replayed_width = obs["samples"]["gripper"]["values"]["width_m"]
        assert abs(replayed_j1 - studio_j1) < 0.02
        assert abs(replayed_width - studio_width) < 0.005


def test_studio_camera_workbench_live_edit_visibility_and_portable_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from homunculus import rigs
    from homunculus.backends.mujoco import MujocoBackend
    from homunculus.cameras import CameraRig, CameraSpec, load_camera_rig, save_camera_rig
    from homunculus.studio_host import ManualClock

    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path / "home"))
    initial_cam_file = save_camera_rig(
        CameraRig(
            replace=False,
            cameras={
                "workspace": CameraSpec(fovy_deg=64.0, depth=True),
            },
        ),
        tmp_path / "initial_cameras.toml",
    )

    async def scenario() -> Path:
        session = StudioSession(
            LocalLaunch(rig="panda", cameras=initial_cam_file, clock_mode="stepped"),
            studio_root=tmp_path / "studio",
        )
        async with _studio_client(session) as client:
            boot = (await client.get("/api/bootstrap")).json()
            assert boot["capabilities"]["has_cameras"] is True
            cams = {c["name"]: c for c in boot["cameras"]["cameras"]}
            assert "wrist" in cams and "workspace" in cams
            assert cams["workspace"]["depth"] is True
            assert cams["workspace"]["fovy_deg"] == pytest.approx(64.0, abs=0.2)

            # Dynamically add a new RGB-D camera mid-session (zero recompile)
            add_resp = await client.post(
                "/api/cameras/set",
                json={
                    "name": "side_rgbd",
                    "spec": {
                        "enabled": True,
                        "role": "robot",
                        "parent_frame": "world",
                        "pos_m": [0.75, -0.55, 0.55],
                        "look_at_m": [0.30, 0.0, 0.25],
                        "resolution": [800, 450],
                        "preset": "realsense_d435i_color",
                        "depth": True,
                    },
                },
            )
            assert add_resp.status_code == 200, add_resp.text
            added = add_resp.json()
            assert any(c["name"] == "side_rgbd" for c in added["cameras"]["cameras"])
            assert any(s["id"] == "side_rgbd" for s in added["description"]["sensors"])

            # Observe the new RGB-D camera -> verify resolution + depth preview PNG
            obs_resp = await client.post("/api/observe", json={"camera": "side_rgbd", "record_step": False})
            assert obs_resp.status_code == 200, obs_resp.text
            obs_data = obs_resp.json()
            assert (obs_data["width"], obs_data["height"]) == (800, 450)
            assert obs_data["has_depth"] is True
            assert obs_data["depth_b64"] is not None

            # Preview IK automatically returns per-camera visibility HUD including side_rgbd
            tool_pos = boot["observation"]["samples"]["arm"]["values"]["tool"]["position_m"]
            prev_resp = await client.post(
                "/api/preview",
                json={"target": "arm", "position_m": [tool_pos[0] + 0.03, tool_pos[1], tool_pos[2]]},
            )
            assert prev_resp.status_code == 200, prev_resp.text
            vis_names = {r["camera"] for r in prev_resp.json()["visibility"]}
            assert {"wrist", "workspace", "side_rgbd"} <= vis_names

            # Export portable cameras.toml (replace=True)
            exp_path = tmp_path / "exported_cameras.toml"
            exp_resp = await client.post(
                "/api/cameras/export", json={"replace": True, "path": str(exp_path)}
            )
            assert exp_resp.status_code == 200, exp_resp.text
            exp_data = exp_resp.json()
            assert exp_data["replace"] is True
            assert "side_rgbd" in exp_data["toml_text"]

            # Remove the dynamic camera cleanly
            rem_resp = await client.post("/api/cameras/remove", json={"name": "side_rgbd"})
            assert rem_resp.status_code == 200, rem_resp.text
            assert not any(c["name"] == "side_rgbd" for c in rem_resp.json()["cameras"]["cameras"])
            return exp_path

    exported_path = anyio.run(scenario)

    # Reload exported cameras.toml into a fresh MujocoBackend and verify portability!
    rig_doc, _ = load_camera_rig(exported_path)
    assert rig_doc.replace is True
    assert "side_rgbd" in rig_doc.cameras
    with MujocoBackend(ManualClock(), rigs.find("panda"), cameras=exported_path, clock_mode="stepped") as backend:
        sensors = {s.id: s for s in backend.describe().sensors}
        assert "side_rgbd" in sensors
        frames = backend.capture("side_rgbd")
        assert len(frames) == 2  # RGB + aligned depth
        assert (frames[0].image.width, frames[0].image.height) == (800, 450)
        assert frames[1].image.kind == "depth"


def test_scene_pack_extracts_pbr_maps_unflips_mesh_uvs_and_lights(tmp_path: Path) -> None:
    import mujoco
    import numpy as np
    from homunculus_studio.scene_pack import build_scene_pack
    from PIL import Image

    # Spatially varying albedo/roughness/normal stay as WebP textures; constant metallic folds into scalar.
    grad = np.tile(np.linspace(40, 220, 16, dtype=np.uint8), (16, 1))
    Image.fromarray(np.stack([grad, grad // 2, np.full_like(grad, 90)], axis=2), mode="RGB").save(
        tmp_path / "albedo.png"
    )
    Image.fromarray(np.stack([grad, grad, grad], axis=2), mode="RGB").save(tmp_path / "rough.png")
    Image.new("RGB", (16, 16), color=(15, 15, 15)).save(tmp_path / "metal_const.png")
    Image.fromarray(np.stack([grad, np.full_like(grad, 128), np.full_like(grad, 255)], axis=2), mode="RGB").save(
        tmp_path / "normal.png"
    )
    # 3x4 cross-layout skybox cubemap (4 cols x 3 rows of 16x16 = 64x48)
    Image.new("RGB", (64, 48), color=(140, 150, 165)).save(tmp_path / "sky.png")

    xml = f"""
    <mujoco model="pbr_test">
      <asset>
        <texture name="t_sky" type="skybox" file="{tmp_path / 'sky.png'}" gridsize="3 4" gridlayout=".U..LFRB.D.."/>
        <texture name="t_rgb" type="2d" file="{tmp_path / 'albedo.png'}"/>
        <texture name="t_rough" type="2d" file="{tmp_path / 'rough.png'}"/>
        <texture name="t_metal" type="2d" file="{tmp_path / 'metal_const.png'}"/>
        <texture name="t_norm" type="2d" file="{tmp_path / 'normal.png'}"/>
        <material name="pbr_mat" roughness="1.0" metallic="1.0">
          <layer texture="t_rgb" role="rgb"/>
          <layer texture="t_rough" role="roughness"/>
          <layer texture="t_metal" role="metallic"/>
          <layer texture="t_norm" role="normal"/>
        </material>
        <mesh name="tetra"
              vertex="0 0 0  1 0 0  0 1 0  0 0 1"
              normal="0 0 1  0 0 1  0 0 1  0 0 1"
              texcoord="0 0.25  1 0.25  1 0.75  0 0.75"
              face="0 1 2  0 1 3  1 2 3  0 2 3"/>
      </asset>
      <worldbody>
        <light name="key_spot" pos="0 0 3" dir="0 0 -1" type="spot" cutoff="50" diffuse="0.9 0.95 1.0"/>
        <light name="fill_dir" pos="1 1 2" dir="-1 -1 -1" type="directional" diffuse="0.5 0.5 0.6"/>
        <geom name="quad_vis" type="mesh" mesh="tetra" material="pbr_mat" group="2"/>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    pack = build_scene_pack(model, "test_pbr_sha_0123456789", tmp_path / "cache")

    mat = next(m for m in pack.scene_meta["materials"] if m["name"] == "pbr_mat")
    assert mat["texture_url"] is not None and mat["texture_url"].endswith(".webp")
    assert mat["roughness_url"] is not None and mat["roughness_url"].endswith(".webp")
    assert mat["normal_url"] is not None and mat["normal_url"].endswith(".webp")
    # Constant metallic map folded directly into scalar metallic (~15/255) with zero texture emitted.
    assert mat["metallic_url"] is None
    assert abs(mat["metallic"] - (15.0 / 255.0)) < 0.005
    for key in ("texture_url", "roughness_url", "normal_url"):
        fname = mat[key].rsplit("/", 1)[-1]
        assert (pack.textures_dir / fname).is_file()

    # Skybox cubemap extracted into 6 WebP faces.
    env_faces = pack.scene_meta["environment_faces"]
    assert isinstance(env_faces, list) and len(env_faces) == 6
    for url in env_faces:
        assert url.endswith(".webp")
        assert (pack.textures_dir / url.rsplit("/", 1)[-1]).is_file()

    # Indexed geometry deduplicated (4 unique verts, 12 u16 indices) & mesh UVs unflipped back to V-up.
    entry = next(iter(pack.scene_meta["meshes"].values()))
    assert entry["verts"] == 4
    assert entry["indices_count"] == 12
    assert entry["index_type"] == "u16"
    raw = pack.meshes_bin_path.read_bytes()
    uvs = np.frombuffer(raw, dtype=np.float32, count=entry["verts"] * 2, offset=entry["uv_offset"]).reshape(-1, 2)
    raw_mj_v = model.mesh_texcoord[:, 1]
    assert np.allclose(np.sort(np.unique(uvs[:, 1])), np.sort(np.unique(1.0 - raw_mj_v)), atol=1e-5)

    lights = {lt["name"]: lt for lt in pack.scene_meta["lights"]}
    assert lights["key_spot"]["type"] == "spot"
    assert lights["key_spot"]["cutoff_deg"] == 50.0
    assert lights["fill_dir"]["type"] == "directional"
