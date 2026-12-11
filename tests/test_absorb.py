"""Tests for embodiment plugin discovery, `homunculus absorb`, and `homunculus shed`."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

from homunculus import absorb as absorb_mod
from homunculus import rigs
from homunculus.cli import main as cli_main
from homunculus.runtime import StartupError
from homunculus.server import BUILT_IN, load_backends


def _write_dummy_plugin(root: Path) -> Path:
    pkg = root / "homunculus-toy"
    src = pkg / "src" / "homunculus_toy"
    rig_dir = src / "rig"
    rig_dir.mkdir(parents=True)
    (pkg / "pyproject.toml").write_text(
        """[project]
name = "homunculus-toy"
version = "0.1.0"
requires-python = ">=3.15"
dependencies = []

[project.entry-points."homunculus.backends"]
toy_real = "homunculus_toy.backend:robots"

[project.entry-points."homunculus.rigs"]
toy = "homunculus_toy.rig"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/homunculus_toy"]
""",
        encoding="utf-8",
    )
    (src / "__init__.py").write_text("", encoding="utf-8")
    (src / "backend.py").write_text(
        """from homunculus.backends.fake import robots as fake_robots


def robots() -> dict:
    return {"toy-real": next(iter(fake_robots().values()))}
""",
        encoding="utf-8",
    )
    (rig_dir / "__init__.py").write_text("", encoding="utf-8")
    (rig_dir / "rig.toml").write_text(
        """description = "Synthetic toy embodiment rig"
model = "toy.xml"
arm = ["joint1"]
smooth = true
""",
        encoding="utf-8",
    )
    (rig_dir / "toy.xml").write_text("<mujoco model='toy'><worldbody/></mujoco>\n", encoding="utf-8")
    return pkg


@pytest.fixture
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate `HOMUNCULUS_HOME` and strip any pre-activated host plugin overlays from `sys.path`."""
    home = tmp_path / "home"
    monkeypatch.setenv("HOMUNCULUS_HOME", str(home))
    cleaned = [
        p
        for p in sys.path
        if ".homunculus/plugins" not in p.replace("\\", "/") and "/packages/homunculus-" not in p.replace("\\", "/")
    ]
    monkeypatch.setattr(sys, "path", cleaned)
    importlib.invalidate_caches()
    return home


def test_catalog_aliases_and_unabsorbed_hints(isolated_home: Path) -> None:
    del isolated_home
    assert "so101_real" not in BUILT_IN
    assert "lite6_real" not in BUILT_IN

    so101 = absorb_mod.find_catalog_entry("so-101")
    lite6 = absorb_mod.find_catalog_entry("ufactory-lite6")
    studio = absorb_mod.find_catalog_entry("oracle-studio")
    g1 = absorb_mod.find_catalog_entry("g1_real")
    assert so101 is not None and so101.name == "so101" and so101.package == "homunculus-so101"
    assert lite6 is not None and lite6.name == "lite6" and lite6.package == "homunculus-lite6"
    assert studio is not None and studio.name == "studio" and studio.package == "homunculus-studio"
    assert absorb_mod.find_catalog_entry("g1-edu") == absorb_mod.find_catalog_entry("unitree") == g1
    assert g1 is not None and g1.ref == "g1-real" and g1.package == "homunculus-g1-real"
    assert absorb_mod.hint_for_backend("g1_real") == "run: homunculus absorb g1-edu"
    assert absorb_mod.hint_for_backend("lite6_real") == "run: homunculus absorb lite6"
    assert absorb_mod.hint_for_rig("so101") == "run: homunculus absorb so101"
    assert absorb_mod.hint_for_command("studio") == "run: homunculus absorb studio"

    with pytest.raises(StartupError, match="not absorbed yet — run: homunculus absorb lite6"):
        load_backends("lite6_real", {})
    with pytest.raises(StartupError, match="not absorbed yet — run: homunculus absorb so101"):
        rigs.find("so101")
    with pytest.raises(StartupError, match="not installed yet — run: homunculus absorb studio"):
        absorb_mod.load_command("studio")


def test_absorb_and_shed_local_plugin_end_to_end(
    tmp_path: Path, isolated_home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    del isolated_home
    plugin_dir = _write_dummy_plugin(tmp_path)
    try:
        # Listing catalog works before absorbing anything.
        assert cli_main(["--json", "absorb"]) == 0
        listing = json.loads(capsys.readouterr().out)["bodies"]
        assert {b["name"] for b in listing} >= {"so101", "lite6"}

        # Absorb the local plugin via CLI.
        assert cli_main(["--json", "absorb", str(plugin_dir)]) == 0
        absorbed = json.loads(capsys.readouterr().out)
        assert absorbed["package"] == "homunculus-toy"
        assert absorbed["editable"] is True
        assert absorbed["backends"] == ["toy_real"]
        assert absorbed["rigs"] == ["toy"]

        # Both backend and rig entry points are immediately live.
        loaded = load_backends("toy_real", {})
        assert "toy-real" in loaded
        for b in loaded.values():
            b.close()
        toy_rig = rigs.find("toy")
        assert (toy_rig / "rig.toml").is_file()
        assert rigs.load(toy_rig).smooth is True

        # `homunculus rigs` reports both demo rigs and absorbed plugin rigs.
        assert cli_main(["--json", "rigs"]) == 0
        rig_rows = {r["name"]: r["source"] for r in json.loads(capsys.readouterr().out)["rigs"]}
        assert rig_rows["panda"] == "demo"
        assert rig_rows["toy"] == "absorbed"

        # Shed cleanly removes the plugin from the overlay.
        assert cli_main(["--json", "shed", "homunculus-toy"]) == 0
        shed_out = json.loads(capsys.readouterr().out)
        assert shed_out["package"] == "homunculus-toy"

        # After shedding, the entry points are gone.
        with pytest.raises(StartupError, match="no rig named 'toy'"):
            rigs.find("toy")
        with pytest.raises(StartupError, match="--backend 'toy_real'"):
            load_backends("toy_real", {})
    finally:
        for name in list(sys.modules):
            if name == "homunculus_toy" or name.startswith("homunculus_toy."):
                del sys.modules[name]


def test_absorb_and_shed_declarative_urdf_body_with_cameras(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("mujoco")
    from homunculus.backends.mujoco import MujocoBackend
    from homunculus.studio_host import ManualClock

    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path / "home"))
    body_dir = tmp_path / "mini-arm"
    body_dir.mkdir()
    (body_dir / "mini.urdf").write_text(
        """<robot name="mini_arm">
  <link name="base_link"/>
  <link name="link1">
    <inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><box size="0.06 0.06 0.25"/></geometry></visual>
    <collision><geometry><box size="0.06 0.06 0.25"/></geometry></collision>
  </link>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/><child link="link1"/>
    <origin xyz="0 0 0.125"/><axis xyz="0 0 1"/>
    <limit lower="-1.5" upper="1.5" effort="20" velocity="2"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    (body_dir / "body.toml").write_text(
        """description = "Declarative URDF 1-DOF arm with wrist camera (zero Python)"
model = "mini.urdf"
arm = ["joint1"]
home = { joint1 = 0.2 }
smooth = true
tool_site = "link1"

[cameras.wrist_cam]
role = "robot"
parent_frame = "link1"
pos_m = [0.0, 0.05, 0.12]
euler_deg = [180.0, 0.0, 0.0]
resolution = [320, 240]
fovy_deg = 60.0
""",
        encoding="utf-8",
    )

    assert cli_main(["--json", "absorb", str(body_dir)]) == 0
    absorbed = json.loads(capsys.readouterr().out)
    assert absorbed["name"] == "mini-arm"
    assert absorbed["rigs"] == ["mini-arm"]
    assert absorbed["backends"] == []

    # Immediately discoverable in `homunculus rigs` and `homunculus absorb` listing.
    assert cli_main(["--json", "rigs"]) == 0
    listed_rigs = {r["name"]: r["source"] for r in json.loads(capsys.readouterr().out)["rigs"]}
    assert listed_rigs["mini-arm"] == "absorbed"
    assert cli_main(["--json", "absorb"]) == 0
    listed_bodies = {b["name"]: b["source"] for b in json.loads(capsys.readouterr().out)["bodies"]}
    assert listed_bodies["mini-arm"] == "body"

    # Compiles native URDF with synthesized servo + home keyframe + camera and renders cleanly.
    with MujocoBackend(ManualClock(), rigs.find("mini-arm"), clock_mode="stepped") as backend:
        fb = backend.advance()
        assert fb.samples["arm"].values["positions"]["joint1"] == pytest.approx(0.2, abs=1e-4)
        frames = backend.capture("wrist_cam")
        assert len(frames) == 1
        assert (frames[0].image.width, frames[0].image.height) == (320, 240)

    # Shed cleanly removes the data body.
    assert cli_main(["--json", "shed", "mini-arm"]) == 0
    capsys.readouterr()
    with pytest.raises(StartupError, match="no rig named 'mini-arm'"):
        rigs.find("mini-arm")
