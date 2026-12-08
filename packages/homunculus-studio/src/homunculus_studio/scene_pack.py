"""Direct `MjModel` Three.js scene packer and per-frame binary pose extractor.

Owns one invariant:
  - Given any compiled `mujoco.MjModel` + `scene_sha256`, extracts visual geoms, collider geoms,
    triangulated mesh buffers, PBR materials/textures, flex deformables, and named cameras
    directly from `MjModel` memory (no XML/OBJ/STL file parsing) and caches them per digest.
  - Packs every live physics tick or kinematic preview into contiguous float32 bytes in < 0.3 ms.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image

from homunculus.cameras import camera_resolution_for_model, read_mujoco_intrinsics
from homunculus.studio_host import STUDIO_CAMERA_SLOT_PREFIX

PACKER_VERSION = "v4"
MAX_TEX_DIM = 1024
ENV_FACE_DIM = 256
TEXROLE_RGB = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
TEXROLE_OCCLUSION = int(mujoco.mjtTextureRole.mjTEXROLE_OCCLUSION)
TEXROLE_ROUGHNESS = int(mujoco.mjtTextureRole.mjTEXROLE_ROUGHNESS)
TEXROLE_METALLIC = int(mujoco.mjtTextureRole.mjTEXROLE_METALLIC)
TEXROLE_NORMAL = int(mujoco.mjtTextureRole.mjTEXROLE_NORMAL)
TEXROLE_ORM = int(mujoco.mjtTextureRole.mjTEXROLE_ORM)
PBR_TEX_ROLES: tuple[tuple[str, int], ...] = (
    ("texture_url", TEXROLE_RGB),
    ("roughness_url", TEXROLE_ROUGHNESS),
    ("metallic_url", TEXROLE_METALLIC),
    ("normal_url", TEXROLE_NORMAL),
    ("ao_url", TEXROLE_OCCLUSION),
    ("orm_url", TEXROLE_ORM),
)
TEX_2D = int(mujoco.mjtTexture.mjTEXTURE_2D)
TEX_CUBE_TYPES = frozenset({
    int(mujoco.mjtTexture.mjTEXTURE_CUBE),
    int(mujoco.mjtTexture.mjTEXTURE_SKYBOX),
})
GEOM_MESH = int(mujoco.mjtGeom.mjGEOM_MESH)
LIGHT_TYPE_NAMES = {
    int(mujoco.mjtLightType.mjLIGHT_SPOT): "spot",
    int(mujoco.mjtLightType.mjLIGHT_DIRECTIONAL): "directional",
    int(mujoco.mjtLightType.mjLIGHT_POINT): "point",
    int(mujoco.mjtLightType.mjLIGHT_IMAGE): "image",
}


def _flat_normals(pos: np.ndarray) -> np.ndarray:
    tris = pos.reshape(-1, 3, 3)
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lens = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.where(lens < 1e-12, 1.0, lens)
    return np.repeat(fn, 3, axis=0).astype(np.float32)


def _extract_mesh_buffers(
    model: mujoco.MjModel, mid: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Return `(pos, nrm, uv, indices)` with shared `(v, n, tc)` corners deduplicated for indexed WebGL draw."""
    v_adr, v_num = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
    f_adr, f_num = int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
    if f_num == 0 or v_num == 0:
        empty3 = np.zeros((0, 3), dtype=np.float32)
        return empty3, empty3, np.zeros((0, 2), dtype=np.float32), None

    verts = model.mesh_vert[v_adr : v_adr + v_num]
    faces_flat = model.mesh_face[f_adr : f_adr + f_num].reshape(-1)

    n_adr, n_num = int(model.mesh_normaladr[mid]), int(model.mesh_normalnum[mid])
    fn_flat = model.mesh_facenormal[f_adr : f_adr + f_num].reshape(-1)
    has_normals = n_num > 0 and int(fn_flat.min()) >= 0 and int(fn_flat.max()) < n_num

    tc_adr, tc_num = int(model.mesh_texcoordadr[mid]), int(model.mesh_texcoordnum[mid])
    ftc_flat = model.mesh_facetexcoord[f_adr : f_adr + f_num].reshape(-1)
    has_uvs = tc_num > 0 and int(ftc_flat.min()) >= 0 and int(ftc_flat.max()) < tc_num

    if not has_normals:
        pos = np.ascontiguousarray(verts[faces_flat], dtype=np.float32)
        nrm = _flat_normals(pos)
        if has_uvs:
            tcs = model.mesh_texcoord[tc_adr : tc_adr + tc_num]
            uv = np.ascontiguousarray(tcs[ftc_flat], dtype=np.float32)
            uv[:, 1] = 1.0 - uv[:, 1]
        else:
            uv = np.zeros((len(pos), 2), dtype=np.float32)
        return pos, nrm, uv, None

    # Deduplicate shared (vertex, normal, texcoord) corners into an indexed vertex buffer.
    tc_keys = ftc_flat if has_uvs else np.zeros_like(faces_flat)
    keys = np.ascontiguousarray(np.column_stack((faces_flat, fn_flat, tc_keys)), dtype=np.int32)
    key_view = keys.view(np.dtype((np.void, keys.dtype.itemsize * 3))).ravel()
    _, first_idx, inverse = np.unique(key_view, return_index=True, return_inverse=True)

    u_vi = faces_flat[first_idx]
    u_ni = fn_flat[first_idx]
    pos = np.ascontiguousarray(verts[u_vi], dtype=np.float32)
    normals = model.mesh_normal[n_adr : n_adr + n_num]
    nrm = np.ascontiguousarray(normals[u_ni], dtype=np.float32)
    if has_uvs:
        tcs = model.mesh_texcoord[tc_adr : tc_adr + tc_num]
        uv = np.ascontiguousarray(tcs[ftc_flat[first_idx]], dtype=np.float32)
        # MuJoCo stores mesh texcoords with V flipped (top-left origin); restore OpenGL/Three.js V-up.
        uv[:, 1] = 1.0 - uv[:, 1]
    else:
        uv = np.zeros((len(pos), 2), dtype=np.float32)

    idx_dtype = np.uint16 if len(pos) <= 65535 else np.uint32
    return pos, nrm, uv, np.ascontiguousarray(inverse, dtype=idx_dtype)


def _extract_flex_topology(model: mujoco.MjModel) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for fi in range(model.nflex):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, fi) or f"flex_{fi}"
        dim = int(model.flex_dim[fi])
        v_adr = int(model.flex_vertadr[fi])
        v_num = int(model.flex_vertnum[fi])
        e_num = int(model.flex_elemnum[fi])
        e_data_adr = int(model.flex_elemdataadr[fi])
        elems = model.flex_elem[e_data_adr : e_data_adr + e_num * (dim + 1)].astype(np.int32)
        entry: dict[str, Any] = {
            "name": name,
            "dim": dim,
            "vert_adr": v_adr,
            "vert_num": v_num,
            "radius": float(model.flex_radius[fi]),
            "rgba": [float(v) for v in model.flex_rgba[fi]],
        }
        if dim == 1:
            entry["edges"] = elems.tolist()
        elif dim == 2:
            entry["indices"] = elems.tolist()
        else:
            tets = elems.reshape(-1, 4)
            face_count: dict[tuple[int, int, int], tuple[int, tuple[int, int, int]]] = {}
            for a, b, c, d in tets:
                for tri in ((a, b, c), (a, c, d), (a, d, b), (b, d, c)):
                    key = tuple(sorted((int(tri[0]), int(tri[1]), int(tri[2]))))
                    cnt, _ = face_count.get(key, (0, (0, 0, 0)))
                    face_count[key] = (cnt + 1, (int(tri[0]), int(tri[1]), int(tri[2])))
            entry["indices"] = [i for cnt, orig in face_count.values() if cnt == 1 for i in orig]
        out.append(entry)
    return out


def _texture_array(model: mujoco.MjModel, tid: int) -> np.ndarray | None:
    w = int(model.tex_width[tid])
    h = int(model.tex_height[tid])
    ch = int(model.tex_nchannel[tid])
    adr = int(model.tex_adr[tid])
    if w <= 0 or h <= 0 or ch not in (1, 3, 4):
        return None
    raw = model.tex_data[adr : adr + w * h * ch]
    if raw.size != w * h * ch:
        return None
    return raw.reshape((h, w, ch)) if ch > 1 else raw.reshape((h, w))


def _save_webp(img: Image.Image, out_path: Path, *, quality: int) -> None:
    tmp = out_path.with_name(f".{out_path.name}.tmp")
    img.save(tmp, format="WEBP", quality=quality, method=4)
    tmp.replace(out_path)


def _extract_materials_and_textures(model: mujoco.MjModel, tex_dir: Path) -> list[dict[str, Any]]:
    """Extract PBR materials, fold constant roughness/metallic maps into scalars, and write WebP textures."""
    tex_dir.mkdir(parents=True, exist_ok=True)
    n_roles = model.mat_texid.shape[1]

    # Identify constant-valued textures (max - min <= 2) so scalar roughness/metallic maps don't waste GPU memory.
    const_scalars: dict[int, float] = {}
    rgb_tids: set[int] = set()
    needed_tids: set[int] = set()
    for mid in range(model.nmat):
        for role in (TEXROLE_ROUGHNESS, TEXROLE_METALLIC, TEXROLE_OCCLUSION):
            if role < n_roles:
                tid = int(model.mat_texid[mid, role])
                if 0 <= tid < model.ntex and tid not in const_scalars and int(model.tex_type[tid]) == TEX_2D:
                    arr = _texture_array(model, tid)
                    if arr is not None and arr.size > 0 and int(arr.max()) - int(arr.min()) <= 2:
                        const_scalars[tid] = float(arr.mean()) / 255.0

    mats_raw: list[tuple[dict[str, Any], dict[str, int | None]]] = []
    for mid in range(model.nmat):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, mid) or f"mat_{mid}"
        role_tids: dict[str, int | None] = {}
        for key, role in PBR_TEX_ROLES:
            tid = int(model.mat_texid[mid, role]) if role < n_roles else -1
            role_tids[key] = tid if (0 <= tid < model.ntex and int(model.tex_type[tid]) == TEX_2D) else None

        rough = float(model.mat_roughness[mid])
        metal = float(model.mat_metallic[mid])

        r_tid = role_tids["roughness_url"]
        if r_tid is not None and r_tid in const_scalars:
            rough = (rough if rough >= 0.0 else 1.0) * const_scalars[r_tid]
            role_tids["roughness_url"] = None

        m_tid = role_tids["metallic_url"]
        if m_tid is not None and m_tid in const_scalars:
            metal = (metal if metal >= 0.0 else 1.0) * const_scalars[m_tid]
            role_tids["metallic_url"] = None

        ao_tid = role_tids["ao_url"]
        if ao_tid is not None and const_scalars.get(ao_tid, 0.0) >= 0.98:
            role_tids["ao_url"] = None

        # MuJoCo sets roughness/metallic to -1 when unspecified; use 1.0 multiplier if a map still drives it.
        if rough < 0.0:
            has_rough_map = role_tids["roughness_url"] is not None or role_tids["orm_url"] is not None
            rough = 1.0 if has_rough_map else float(np.clip(1.0 - 0.7 * float(model.mat_shininess[mid]), 0.18, 0.92))
        if metal < 0.0:
            has_metal_map = role_tids["metallic_url"] is not None or role_tids["orm_url"] is not None
            metal = 1.0 if has_metal_map else float(np.clip(float(model.mat_reflectance[mid]) * 0.5, 0.0, 0.5))

        if role_tids["texture_url"] is not None:
            rgb_tids.add(role_tids["texture_url"])
        for tid in role_tids.values():
            if tid is not None:
                needed_tids.add(tid)

        mats_raw.append((
            {
                "id": mid,
                "name": name,
                "rgba": [round(float(v), 4) for v in model.mat_rgba[mid]],
                "roughness": round(rough, 4),
                "metallic": round(metal, 4),
                "emission": round(float(model.mat_emission[mid]), 4),
                "texrepeat": [float(v) for v in model.mat_texrepeat[mid]],
                "texuniform": bool(model.mat_texuniform[mid]),
            },
            role_tids,
        ))

    tex_urls: dict[int, str] = {}
    for tid in sorted(needed_tids):
        arr = _texture_array(model, tid)
        if arr is None:
            continue
        ch = 1 if arr.ndim == 2 else arr.shape[2]
        img = Image.fromarray(arr, mode={1: "L", 3: "RGB", 4: "RGBA"}[ch])
        w, h = img.size
        if max(w, h) > MAX_TEX_DIM:
            scale = MAX_TEX_DIM / float(max(w, h))
            img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
        fname = f"tex_{tid}.webp"
        _save_webp(img, tex_dir / fname, quality=88 if tid in rgb_tids else 92)
        tex_urls[tid] = f"/api/textures/{fname}"

    return [
        {**meta, **{key: (tex_urls.get(tid) if tid is not None else None) for key, tid in role_tids.items()}}
        for meta, role_tids in mats_raw
    ]


def _extract_environment_cubemap(model: mujoco.MjModel, tex_dir: Path) -> list[str] | None:
    """Extract the first MuJoCo skybox/cubemap texture into 6 WebP faces (`[+X, -X, +Y, -Y, +Z, -Z]`)."""
    for tid in range(model.ntex):
        if int(model.tex_type[tid]) not in TEX_CUBE_TYPES:
            continue
        arr = _texture_array(model, tid)
        if arr is None or arr.ndim != 3:
            continue
        h, w, ch = arr.shape
        if h != 6 * w or ch not in (3, 4):
            continue
        tex_dir.mkdir(parents=True, exist_ok=True)
        mode = "RGB" if ch == 3 else "RGBA"
        urls: list[str] = []
        for fi in range(6):
            face = Image.fromarray(arr[fi * w : (fi + 1) * w], mode=mode)
            if w > ENV_FACE_DIM:
                face = face.resize((ENV_FACE_DIM, ENV_FACE_DIM), Image.Resampling.LANCZOS)
            fname = f"env_{tid}_{fi}.webp"
            _save_webp(face, tex_dir / fname, quality=90)
            urls.append(f"/api/textures/{fname}")
        return urls
    return None


def _extract_lights(model: mujoco.MjModel) -> list[dict[str, Any]]:
    lights: list[dict[str, Any]] = []
    for lid in range(model.nlight):
        if not int(model.light_active[lid]):
            continue
        lights.append({
            "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_LIGHT, lid) or f"light_{lid}",
            "type": LIGHT_TYPE_NAMES.get(int(model.light_type[lid]), "spot"),
            "pos": [round(float(v), 4) for v in model.light_pos[lid]],
            "dir": [round(float(v), 4) for v in model.light_dir[lid]],
            "diffuse": [round(float(v), 4) for v in model.light_diffuse[lid]],
            "ambient": [round(float(v), 4) for v in model.light_ambient[lid]],
            "castshadow": bool(model.light_castshadow[lid]),
            "cutoff_deg": round(float(model.light_cutoff[lid]), 2),
        })
    return lights


@dataclass(frozen=True)
class ScenePack:
    """Packed static MuJoCo geometry + fast binary pose extractor for Three.js."""

    scene_sha256: str
    scene_meta: dict[str, Any]
    meshes_bin_path: Path
    textures_dir: Path
    tracked_gids: np.ndarray  # int32 array of all visual + collider geom IDs
    cam_ids: list[int]
    n_flex_verts: int

    def pack_frame_bytes(self, data: mujoco.MjData) -> bytes:
        """Pack `[geom_xpos (N*3), geom_xmat (N*9), flexvert_xpos (F*3), cams (C*12)]` as float32."""
        g_pos = np.ascontiguousarray(data.geom_xpos[self.tracked_gids], dtype=np.float32)
        g_mat = np.ascontiguousarray(data.geom_xmat[self.tracked_gids], dtype=np.float32)
        if self.n_flex_verts > 0:
            f_pos = np.ascontiguousarray(data.flexvert_xpos[: self.n_flex_verts], dtype=np.float32)
        else:
            f_pos = np.zeros((0, 3), dtype=np.float32)
        if self.cam_ids:
            cams = np.empty((len(self.cam_ids), 12), dtype=np.float32)
            for ci, cid in enumerate(self.cam_ids):
                cams[ci, :3] = data.cam_xpos[cid]
                cams[ci, 3:] = data.cam_xmat[cid]
        else:
            cams = np.zeros((0, 12), dtype=np.float32)
        return g_pos.tobytes() + g_mat.tobytes() + f_pos.tobytes() + cams.tobytes()


def build_scene_pack(model: mujoco.MjModel, scene_sha256: str, cache_dir: Path) -> ScenePack:
    """Build or load cached `scene.json` + `meshes.bin` + textures directly from `model`."""
    visual_gids = [gid for gid in range(model.ngeom) if int(model.geom_group[gid]) in (0, 1, 2)]
    collider_gids = [gid for gid in range(model.ngeom) if int(model.geom_group[gid]) == 3]
    tracked = visual_gids + collider_gids
    tracked_arr = np.asarray(tracked, dtype=np.int32)

    cam_ids = list(range(model.ncam))
    entry_dir = cache_dir / f"{scene_sha256[:16]}_{PACKER_VERSION}"
    meta_path = entry_dir / "scene.json"
    bin_path = entry_dir / "meshes.bin"
    tex_dir = entry_dir / "textures"

    if meta_path.is_file() and bin_path.is_file():
        scene_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return ScenePack(
            scene_sha256=scene_sha256,
            scene_meta=scene_meta,
            meshes_bin_path=bin_path,
            textures_dir=tex_dir,
            tracked_gids=tracked_arr,
            cam_ids=cam_ids,
            n_flex_verts=int(model.nflexvert),
        )

    entry_dir.mkdir(parents=True, exist_ok=True)
    materials = _extract_materials_and_textures(model, tex_dir)
    environment_faces = _extract_environment_cubemap(model, tex_dir)

    mesh_entries: dict[str, dict[str, Any]] = {}
    chunks: list[bytes] = []
    offset = 0
    geoms_out: list[dict[str, Any]] = []

    for gid in tracked:
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
        gtype = int(model.geom_type[gid])
        group = int(model.geom_group[gid])
        mat_id = int(model.geom_matid[gid])
        mesh_key = ""
        if gtype == GEOM_MESH:
            mid = int(model.geom_dataid[gid])
            if mid >= 0:
                mesh_key = f"m_{mid}"
                if mesh_key not in mesh_entries:
                    pos, nrm, uv, indices = _extract_mesh_buffers(model, mid)
                    pos_b, nrm_b, uv_b = pos.tobytes(), nrm.tobytes(), uv.tobytes()
                    entry: dict[str, Any] = {
                        "verts": len(pos),
                        "pos_offset": offset,
                        "nrm_offset": offset + len(pos_b),
                        "uv_offset": offset + len(pos_b) + len(nrm_b),
                    }
                    chunks.extend([pos_b, nrm_b, uv_b])
                    offset += len(pos_b) + len(nrm_b) + len(uv_b)
                    if indices is not None:
                        idx_b = indices.tobytes()
                        entry["indices_count"] = len(indices)
                        entry["index_type"] = "u16" if indices.dtype == np.uint16 else "u32"
                        entry["idx_offset"] = offset
                        chunks.append(idx_b)
                        offset += len(idx_b)
                        # Keep every subsequent Float32Array/Uint32Array buffer 4-byte aligned.
                        pad = (-offset) % 4
                        if pad:
                            chunks.append(b"\x00" * pad)
                            offset += pad
                    mesh_entries[mesh_key] = entry

        geoms_out.append({
            "gid": gid,
            "name": gname,
            "gtype": gtype,
            "is_collider": group == 3,
            "size": [float(v) for v in model.geom_size[gid]],
            "rgba": [round(float(v), 4) for v in model.geom_rgba[gid]],
            "mat_id": mat_id,
            "mesh_key": mesh_key,
        })

    cameras_out = []
    for cid in cam_ids:
        cname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cid) or f"cam_{cid}"
        w, h = camera_resolution_for_model(model, cid)
        focal_px, principal_px = read_mujoco_intrinsics(model, cid, w, h)
        cameras_out.append({
            "id": cid,
            "name": cname,
            "is_slot": cname.startswith(STUDIO_CAMERA_SLOT_PREFIX),
            "fovy": float(model.cam_fovy[cid]),
            "width": w,
            "height": h,
            "focal_px": [round(v, 3) for v in focal_px],
            "principal_px": [round(v, 3) for v in principal_px],
        })

    bin_tmp = bin_path.with_name(f".{bin_path.name}.tmp")
    bin_tmp.write_bytes(b"".join(chunks))
    bin_tmp.replace(bin_path)

    scene_meta = {
        "scene_sha256": scene_sha256,
        "n_geoms": len(tracked),
        "n_visual": len(visual_gids),
        "n_colliders": len(collider_gids),
        "n_flex_verts": int(model.nflexvert),
        "n_cams": len(cam_ids),
        "geoms": geoms_out,
        "meshes": mesh_entries,
        "materials": materials,
        "environment_faces": environment_faces,
        "lights": _extract_lights(model),
        "flex": _extract_flex_topology(model),
        "cameras": cameras_out,
    }
    meta_tmp = meta_path.with_name(f".{meta_path.name}.tmp")
    meta_tmp.write_text(json.dumps(scene_meta, separators=(",", ":")), encoding="utf-8")
    meta_tmp.replace(meta_path)

    return ScenePack(
        scene_sha256=scene_sha256,
        scene_meta=scene_meta,
        meshes_bin_path=bin_path,
        textures_dir=tex_dir,
        tracked_gids=tracked_arr,
        cam_ids=cam_ids,
        n_flex_verts=int(model.nflexvert),
    )
