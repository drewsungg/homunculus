"""Tests for embodiment plugin discovery, `homunculus absorb`, and `homunculus shed`."""

from __future__ import annotations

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


def test_catalog_aliases_and_unabsorbed_hints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path / "home"))
    assert "so101_real" not in BUILT_IN
    assert "lite6_real" not in BUILT_IN

    so101 = absorb_mod.find_catalog_entry("so-101")
    lite6 = absorb_mod.find_catalog_entry("ufactory-lite6")
    studio = absorb_mod.find_catalog_entry("oracle-studio")
    assert so101 is not None and so101.name == "so101" and so101.package == "homunculus-so101"
    assert lite6 is not None and lite6.name == "lite6" and lite6.package == "homunculus-lite6"
    assert studio is not None and studio.name == "studio" and studio.package == "homunculus-studio"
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path / "home"))
    orig_sys_path = list(sys.path)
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
        sys.path[:] = orig_sys_path
        for name in list(sys.modules):
            if name == "homunculus_toy" or name.startswith("homunculus_toy."):
                del sys.modules[name]
