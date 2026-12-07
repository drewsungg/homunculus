"""Direct `MjModel` scene packer tests (zero XML/OBJ parsing)."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest
from homunculus_studio.scene_pack import build_scene_pack

from homunculus import rigs
from homunculus.backends.mujoco import MujocoBackend
from homunculus.studio_host import ManualClock


@pytest.mark.parametrize("rig_name", ["panda", "ur5e"])
def test_pack_builtin_rig_directly_from_mjmodel(rig_name: str, tmp_path: Path) -> None:
    with MujocoBackend(ManualClock(), rigs.find(rig_name), authoring=True) as backend:
        model = backend.studio_model()
        pack = build_scene_pack(model, backend.studio_scene_sha256(), tmp_path / "cache")

        assert pack.meshes_bin_path.is_file()
        assert pack.scene_meta["n_visual"] > 0
        assert pack.scene_meta["n_geoms"] == pack.scene_meta["n_visual"] + pack.scene_meta["n_colliders"]
        assert len(pack.scene_meta["meshes"]) > 0
        assert len(pack.scene_meta["cameras"]) == model.ncam

        data = mujoco.MjData(model)
        backend.studio_copy_frame(data)
        frame = pack.pack_frame_bytes(data)
        expected_floats = (
            pack.scene_meta["n_geoms"] * 12
            + pack.scene_meta["n_flex_verts"] * 3
            + pack.scene_meta["n_cams"] * 12
        )
        assert len(frame) == expected_floats * 4

        # Second call hits disk cache cleanly.
        cached = build_scene_pack(model, backend.studio_scene_sha256(), tmp_path / "cache")
        assert cached.scene_meta == pack.scene_meta


def test_pack_procedural_uservert_mesh_without_disk_files(tmp_path: Path) -> None:
    spec = mujoco.MjSpec()
    verts = np.array([0, 0, 0, 0.1, 0, 0, 0, 0.1, 0, 0, 0, 0.1], dtype=float)
    spec.add_mesh(name="tetra", uservert=verts)
    body = spec.worldbody.add_body(name="obj", pos=[0.2, 0.0, 0.1])
    body.add_geom(name="tetra_vis", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="tetra", group=0)
    model = spec.compile()

    pack = build_scene_pack(model, "proc_sha_0001", tmp_path / "cache")
    assert pack.scene_meta["n_visual"] == 1
    assert len(pack.scene_meta["meshes"]) == 1
    mesh_info = next(iter(pack.scene_meta["meshes"].values()))
    assert mesh_info["verts"] > 0
