import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';

const el = (id) => document.getElementById(id);

const TARGET_COLORS = [0x22d3ee, 0xf59e0b, 0xa855f7, 0x34d399, 0xf43f5e];

const state = {
  bootstrap: null,
  sceneMeta: null,
  nodes: [],
  activeNodeId: 'n_0000',
  poseBindings: [],
  activePoseTarget: null,
  jointBindingSmooth: null,
  jointBindingTraj: null,
  gripperBinding: null,
  graspBinding: null,
  handBinding: null,
  baseBinding: null,
  jointLimits: [],
  jointDraft: {},
  // Three.js objects
  geomMeshes: [],
  colliderMeshes: [],
  flexObjects: [],
  allMaterials: [],
  lastCams: null,
  targetMarkers: {},
  actualMarkers: {},
  sagLines: {},
  // Interaction state
  busy: false,
  previewTimer: null,
  cliTimer: null,
  camEditTimer: null,
  obsMeta: null,
  obsModality: 'rgb',
  lastClickWorld: null,
  // Camera rig workbench state
  camerasData: null,
  selectedCamera: null,
  gizmoMode: 'robot', // 'robot' | 'cam-pos' | 'cam-aim'
  camFrustums: {},
  camAimLine: null,
  showFrustums: true,
  goalsDone: new Set(),
  // Arrange scene: objects moved before teaching, saved into the scene file
  arrange: { bodies: [], selected: null, turn: false, drag: null, meshBody: new Map() },
};

function setStatus(msg) {
  el('status-toast').textContent = msg;
}

function decodeB64(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

async function apiJson(path, body = null) {
  const init = body === null
    ? { method: 'GET' }
    : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  const res = await fetch(path, init);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

// ---------------------------------------------------------------------------
// Three.js Viewport (MuJoCo +Z Up)
// ---------------------------------------------------------------------------
const canvas = el('gl-canvas');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0f17);

// Procedural neutral studio/workshop IBL so PBR metals (steel, chrome, aluminum) reflect realistically
// without requiring any external HDR file.
function buildStudioEnvironment(glRenderer) {
  const pmrem = new THREE.PMREMGenerator(glRenderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x1b2230);

  const boxGeo = new THREE.BoxGeometry(1, 1, 1);
  const tempMats = [];
  const addPanel = (pos, scale, colorHex, intensity) => {
    const mat = new THREE.MeshBasicMaterial({ color: new THREE.Color(colorHex).multiplyScalar(intensity) });
    tempMats.push(mat);
    const m = new THREE.Mesh(boxGeo, mat);
    m.position.set(pos[0], pos[1], pos[2]);
    m.scale.set(scale[0], scale[1], scale[2]);
    envScene.add(m);
  };
  // Bright overhead softboxes (Z-up)
  addPanel([-3.0, -2.5, 6.0], [3.5, 2.2, 0.2], 0xf0f6ff, 3.2);
  addPanel([3.0, 2.5, 6.0], [3.5, 2.2, 0.2], 0xf0f6ff, 2.8);
  addPanel([0.0, 0.0, 6.2], [4.0, 4.0, 0.2], 0xfff7ed, 2.2);
  // Warm/cool side fill strips for crisp metallic edge definition
  addPanel([-7.0, 0.0, 2.0], [0.2, 8.0, 3.5], 0xdbeafe, 1.5);
  addPanel([7.0, 0.0, 2.0], [0.2, 8.0, 3.5], 0xffe8cc, 1.3);
  addPanel([0.0, -7.0, 2.2], [8.0, 0.2, 3.0], 0xe2e8f0, 1.4);
  addPanel([0.0, 7.0, 2.2], [8.0, 0.2, 3.0], 0xcbd5e1, 1.1);
  // Subtle concrete floor bounce
  addPanel([0.0, 0.0, -4.0], [16.0, 16.0, 0.2], 0x333c4a, 0.8);

  const rt = pmrem.fromScene(envScene, 0.04);
  boxGeo.dispose();
  for (const mat of tempMats) mat.dispose();
  pmrem.dispose();
  return rt;
}

let activeEnvRT = buildStudioEnvironment(renderer);
let envLoadGen = 0;
scene.environment = activeEnvRT.texture;
if ('environmentIntensity' in scene) scene.environmentIntensity = 0.9;

const cubeLoader = new THREE.CubeTextureLoader();

function setSceneEnvironmentRT(rt, rotateZUp) {
  if (activeEnvRT) activeEnvRT.dispose();
  activeEnvRT = rt;
  scene.environment = rt.texture;
  if (scene.environmentRotation) {
    scene.environmentRotation.set(rotateZUp ? Math.PI / 2 : 0, 0, 0);
  }
}

function applyEnvironmentCubemap(faceUrls) {
  const gen = ++envLoadGen;
  if (!Array.isArray(faceUrls) || faceUrls.length !== 6) {
    setSceneEnvironmentRT(buildStudioEnvironment(renderer), false);
    return;
  }
  cubeLoader.load(
    faceUrls,
    (cubeTex) => {
      if (gen !== envLoadGen) {
        cubeTex.dispose();
        return;
      }
      cubeTex.colorSpace = THREE.SRGBColorSpace;
      const pmrem = new THREE.PMREMGenerator(renderer);
      const rt = pmrem.fromCubemap(cubeTex);
      cubeTex.dispose();
      pmrem.dispose();
      // MuJoCo cubemaps use OpenGL +Y-up faces; rotate +90 deg around X for our +Z-up world.
      setSceneEnvironmentRT(rt, true);
    },
    undefined,
    () => {
      if (gen === envLoadGen) setSceneEnvironmentRT(buildStudioEnvironment(renderer), false);
    }
  );
}

const camera = new THREE.PerspectiveCamera(45, 16 / 9, 0.02, 100);
camera.up.set(0, 0, 1);
camera.position.set(1.2, -1.2, 0.95);

const orbit = new OrbitControls(camera, renderer.domElement);
orbit.enableDamping = true;
orbit.dampingFactor = 0.08;
orbit.target.set(0.25, 0.0, 0.25);

const sceneLightsGroup = new THREE.Group();
scene.add(sceneLightsGroup);

function rebuildSceneLights(mjLights) {
  while (sceneLightsGroup.children.length > 0) {
    const child = sceneLightsGroup.children[0];
    sceneLightsGroup.remove(child);
    if (child.target && child.target.parent === sceneLightsGroup) sceneLightsGroup.remove(child.target);
    if (typeof child.dispose === 'function') child.dispose();
  }

  const hasImageLight = mjLights.some((l) => l.type === 'image');
  let ambSum = 0;
  for (const l of mjLights) {
    ambSum += (l.ambient[0] + l.ambient[1] + l.ambient[2]) / 3;
  }
  const hemiIntensity = Math.min(1.35, Math.max(0.75, (hasImageLight ? 0.95 : 0.80) + ambSum * 0.45));
  sceneLightsGroup.add(new THREE.HemisphereLight(0xe2eeff, 0x2a3342, hemiIntensity));
  if ('environmentIntensity' in scene) {
    scene.environmentIntensity = hasImageLight ? 1.05 : 0.85;
  }

  const realLights = mjLights.filter((l) => l.type !== 'image');
  if (realLights.length === 0) {
    const dirLight = new THREE.DirectionalLight(0xffffff, 1.8);
    dirLight.position.set(2.5, -2.5, 4.5);
    dirLight.castShadow = true;
    dirLight.shadow.mapSize.set(2048, 2048);
    dirLight.shadow.bias = -0.0004;
    dirLight.shadow.normalBias = 0.02;
    sceneLightsGroup.add(dirLight);
    const fillLight = new THREE.DirectionalLight(0xbae6fd, 0.75);
    fillLight.position.set(-2.0, 2.5, 2.5);
    sceneLightsGroup.add(fillLight);
    return;
  }

  let shadowCount = 0;
  let localCount = 0;
  for (const l of realLights) {
    const [dr, dg, db] = l.diffuse;
    const col = new THREE.Color(dr, dg, db);
    const lum = Math.max(0.15, 0.2126 * dr + 0.7152 * dg + 0.0722 * db);
    const [px, py, pz] = l.pos;
    const [dx, dy, dz] = l.dir;

    if (l.type === 'directional') {
      const dl = new THREE.DirectionalLight(col, Math.max(1.2, lum * 2.2));
      dl.position.set(px - dx * 6, py - dy * 6, Math.max(1.5, pz - dz * 6));
      if (l.castshadow && shadowCount < 1) {
        dl.castShadow = true;
        dl.shadow.mapSize.set(2048, 2048);
        dl.shadow.bias = -0.0004;
        dl.shadow.normalBias = 0.02;
        shadowCount += 1;
      }
      sceneLightsGroup.add(dl);
    } else if (localCount < 8) {
      localCount += 1;
      const height = Math.max(0.8, Math.abs(pz));
      const intensity = height < 2.2 ? lum * 6.5 : lum * (10.0 + height * 3.2);
      if (l.type === 'spot' && l.cutoff_deg < 75) {
        const angle = THREE.MathUtils.degToRad(Math.min(82, Math.max(25, l.cutoff_deg * 1.25)));
        const sl = new THREE.SpotLight(col, intensity * 1.5, 18, angle, 0.65, 1.5);
        sl.position.set(px, py, pz);
        const target = new THREE.Object3D();
        target.position.set(px + dx * 3.0, py + dy * 3.0, pz + dz * 3.0);
        sceneLightsGroup.add(target);
        sl.target = target;
        if (l.castshadow && shadowCount < 2) {
          sl.castShadow = true;
          sl.shadow.mapSize.set(1024, 1024);
          sl.shadow.bias = -0.0005;
          sl.shadow.normalBias = 0.025;
          shadowCount += 1;
        }
        sceneLightsGroup.add(sl);
      } else {
        const pl = new THREE.PointLight(col, intensity, 16, 1.6);
        pl.position.set(px, py, pz);
        sceneLightsGroup.add(pl);
      }
    }
  }
}

const axesHelper = new THREE.AxesHelper(0.35);
scene.add(axesHelper);

function makeMarker(color, radius, opacity = 0.9) {
  const mesh = new THREE.Mesh(
    new THREE.SphereGeometry(radius, 16, 12),
    new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthTest: false })
  );
  mesh.renderOrder = 10;
  scene.add(mesh);
  return mesh;
}

function makeLine(color) {
  const geo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
  const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color, depthTest: false }));
  line.renderOrder = 9;
  scene.add(line);
  return line;
}

const clickReticle = makeMarker(0xf43f5e, 0.015, 0.95);
clickReticle.visible = false;

const camPosMarker = makeMarker(0x38bdf8, 0.020, 0.92);
camPosMarker.visible = false;
const camAimMarker = makeMarker(0xfbbf24, 0.016, 0.95);
camAimMarker.visible = false;
state.camAimLine = makeLine(0xfbbf24);
state.camAimLine.visible = false;

const gizmo = new TransformControls(camera, renderer.domElement);
gizmo.setSize(0.7);
scene.add(gizmo.getHelper());
gizmo.addEventListener('dragging-changed', (ev) => {
  orbit.enabled = !ev.value;
});
gizmo.addEventListener('objectChange', () => {
  if (state.gizmoMode === 'robot') {
    syncPoseInputsFromGizmo();
    schedulePreview('pose');
    scheduleCliPreview('pose');
  } else if (state.gizmoMode === 'cam-pos' || state.gizmoMode === 'cam-aim') {
    syncCameraInputsFromGizmo();
    scheduleCameraCommit();
  } else if (state.gizmoMode === 'arrange') {
    onArrangeDrag();
  }
});
gizmo.addEventListener('dragging-changed', (ev) => {
  if (state.gizmoMode === 'arrange') onArrangeDragChanged(ev.value);
});

function resizeRenderer() {
  const rect = canvas.parentElement.getBoundingClientRect();
  const w = Math.max(1, Math.floor(rect.width));
  const h = Math.max(1, Math.floor(rect.height));
  if (canvas.width !== w || canvas.height !== h) {
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
}

function animate() {
  requestAnimationFrame(animate);
  resizeRenderer();
  orbit.update();
  renderer.render(scene, camera);
}
animate();

// ---------------------------------------------------------------------------
// Direct MjModel Scene Loading
// ---------------------------------------------------------------------------
const texLoader = new THREE.TextureLoader();
const texCache = new Map();

function loadPbrTex(url, srgb, repeat) {
  if (!url) return null;
  const rx = repeat && repeat.length === 2 && repeat[0] ? repeat[0] : 1;
  const ry = repeat && repeat.length === 2 && repeat[1] ? repeat[1] : 1;
  const key = `${url}|${srgb ? 1 : 0}|${rx}|${ry}`;
  if (texCache.has(key)) return texCache.get(key);
  const tex = texLoader.load(url);
  tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(rx, ry);
  tex.anisotropy = 4;
  texCache.set(key, tex);
  return tex;
}

function buildGeomMesh(g, meshesBin, sceneMeta, matById) {
  let geom = null;
  const s = g.size;
  if (g.gtype === 0) {
    const sx = s[0] > 0 ? s[0] * 2 : 12;
    const sy = s[1] > 0 ? s[1] * 2 : 12;
    geom = new THREE.PlaneGeometry(sx, sy);
  } else if (g.gtype === 2) {
    geom = new THREE.SphereGeometry(s[0], 20, 16);
  } else if (g.gtype === 3) {
    geom = new THREE.CapsuleGeometry(s[0], Math.max(1e-4, s[1] * 2), 8, 16);
    geom.rotateX(Math.PI / 2);
  } else if (g.gtype === 4) {
    geom = new THREE.SphereGeometry(1, 20, 16);
    geom.scale(s[0], s[1], s[2]);
  } else if (g.gtype === 5) {
    geom = new THREE.CylinderGeometry(s[0], s[0], Math.max(1e-4, s[1] * 2), 20);
    geom.rotateX(Math.PI / 2);
  } else if (g.gtype === 6) {
    geom = new THREE.BoxGeometry(s[0] * 2, s[1] * 2, s[2] * 2);
  } else if (g.gtype === 7 && g.mesh_key && sceneMeta.meshes[g.mesh_key]) {
    const entry = sceneMeta.meshes[g.mesh_key];
    geom = new THREE.BufferGeometry();
    const pos = new Float32Array(meshesBin, entry.pos_offset, entry.verts * 3);
    const nrm = new Float32Array(meshesBin, entry.nrm_offset, entry.verts * 3);
    const uv = new Float32Array(meshesBin, entry.uv_offset, entry.verts * 2);
    geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geom.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
    geom.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    if (entry.indices_count > 0) {
      const idx =
        entry.index_type === 'u16'
          ? new Uint16Array(meshesBin, entry.idx_offset, entry.indices_count)
          : new Uint32Array(meshesBin, entry.idx_offset, entry.indices_count);
      geom.setIndex(new THREE.BufferAttribute(idx, 1));
    }
  } else {
    geom = new THREE.BoxGeometry(0.02, 0.02, 0.02);
  }

  let mat;
  let castsShadow = !g.is_collider && g.gtype !== 0;
  if (g.is_collider) {
    mat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, wireframe: true, transparent: true, opacity: 0.35 });
  } else {
    const mSpec = g.mat_id >= 0 ? matById[g.mat_id] : null;
    const rgba = mSpec ? mSpec.rgba : g.rgba;
    const opts = {
      color: new THREE.Color(rgba[0], rgba[1], rgba[2]),
      roughness: mSpec ? mSpec.roughness : 0.48,
      metalness: mSpec ? mSpec.metallic : 0.12,
      transparent: rgba[3] < 0.99,
      opacity: rgba[3],
    };
    if (mSpec && mSpec.emission > 0) {
      opts.emissive = new THREE.Color(rgba[0], rgba[1], rgba[2]);
      opts.emissiveIntensity = Math.min(mSpec.emission, 3.0);
    }
    if (mSpec) {
      const rep = mSpec.texrepeat;
      const mapTex = loadPbrTex(mSpec.texture_url, true, rep);
      if (mapTex) opts.map = mapTex;
      const ormTex = loadPbrTex(mSpec.orm_url, false, rep);
      const roughTex = loadPbrTex(mSpec.roughness_url, false, rep) || ormTex;
      if (roughTex) opts.roughnessMap = roughTex;
      const metalTex = loadPbrTex(mSpec.metallic_url, false, rep) || ormTex;
      if (metalTex) opts.metalnessMap = metalTex;
      const normTex = loadPbrTex(mSpec.normal_url, false, rep);
      if (normTex) opts.normalMap = normTex;
      const aoTex = loadPbrTex(mSpec.ao_url, false, rep);
      if (aoTex && geom.getAttribute('uv')) {
        geom.setAttribute('uv1', geom.getAttribute('uv'));
        opts.aoMap = aoTex;
      }
    }
    if (rgba[3] < 0.95 || (mSpec && mSpec.emission > 0.5)) castsShadow = false;
    mat = new THREE.MeshStandardMaterial(opts);
    state.allMaterials.push(mat);
  }

  const mesh = new THREE.Mesh(geom, mat);
  mesh.castShadow = castsShadow;
  mesh.receiveShadow = !g.is_collider;
  mesh.visible = !g.is_collider;
  scene.add(mesh);
  return mesh;
}

async function load3DScene() {
  const [meta, binResp] = await Promise.all([apiJson('/api/scene'), fetch('/api/meshes.bin')]);
  const meshesBin = await binResp.arrayBuffer();
  state.sceneMeta = meta;
  rebuildSceneLights(meta.lights || []);
  applyEnvironmentCubemap(meta.environment_faces);

  const matById = {};
  for (const m of meta.materials || []) matById[m.id] = m;

  state.geomMeshes = [];
  state.colliderMeshes = [];
  for (const g of meta.geoms) {
    const mesh = buildGeomMesh(g, meshesBin, meta, matById);
    state.geomMeshes.push(mesh);
    if (g.is_collider) state.colliderMeshes.push(mesh);
  }

  state.flexObjects = [];
  for (const f of meta.flex || []) {
    const color = new THREE.Color(f.rgba[0], f.rgba[1], f.rgba[2]);
    if (f.dim === 1) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(f.edges.length * 3), 3));
      const obj = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color }));
      scene.add(obj);
      state.flexObjects.push({ spec: f, obj });
    } else {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(f.vert_num * 3), 3));
      geo.setIndex(f.indices);
      const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.4, metalness: 0.5, side: THREE.DoubleSide });
      state.allMaterials.push(mat);
      const obj = new THREE.Mesh(geo, mat);
      scene.add(obj);
      state.flexObjects.push({ spec: f, obj });
    }
  }

  const sel = el('sel-view-cam');
  sel.innerHTML = '<option value="__orbit__">Orbit (Free)</option>';
  for (const c of meta.cameras || []) {
    if (c.is_slot) continue;
    const opt = document.createElement('option');
    opt.value = String(c.id);
    opt.textContent = c.name;
    sel.appendChild(opt);
  }
}

function buildFrustumObject(camMeta, isSelected) {
  const group = new THREE.Group();
  const [w, h] = camMeta.resolution || [640, 480];
  const [fx, fy] = camMeta.focal_px || [520, 520];
  const [cx, cy] = camMeta.principal_px || [w / 2, h / 2];
  const dRange = camMeta.depth_range_m || [0.10, 5.0];
  const nearM = Math.max(0.04, Math.min(0.25, dRange[0]));
  const farM = Math.max(nearM + 0.15, Math.min(0.65, dRange[1]));

  const cornersPx = [[0, 0], [w, 0], [w, h], [0, h]];
  const nearPts = cornersPx.map(([u, v]) => new THREE.Vector3(((u - cx) / fx) * nearM, ((v - cy) / fy) * nearM, nearM));
  const farPts = cornersPx.map(([u, v]) => new THREE.Vector3(((u - cx) / fx) * farM, ((v - cy) / fy) * farM, farM));
  const origin = new THREE.Vector3(0, 0, 0);

  const color = isSelected ? 0xfbbf24 : (camMeta.role === 'robot' ? 0x38bdf8 : 0x64748b);
  const frustumPts = [];
  for (let i = 0; i < 4; i++) {
    const nxt = (i + 1) % 4;
    frustumPts.push(origin, farPts[i]);
    frustumPts.push(farPts[i], farPts[nxt]);
  }
  const fGeo = new THREE.BufferGeometry().setFromPoints(frustumPts);
  const fMat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: isSelected ? 0.95 : 0.58 });
  group.add(new THREE.LineSegments(fGeo, fMat));

  // Near-plane / minimum depth blind-zone quad
  const nearSegs = [];
  for (let i = 0; i < 4; i++) {
    nearSegs.push(nearPts[i], nearPts[(i + 1) % 4]);
  }
  const nGeo = new THREE.BufferGeometry().setFromPoints(nearSegs);
  const nColor = camMeta.depth ? 0xf43f5e : color;
  group.add(new THREE.LineSegments(nGeo, new THREE.LineBasicMaterial({ color: nColor, transparent: true, opacity: 0.75 })));

  // Small camera lens marker + optical +Z arrow (blue) and +Y down tick (green)
  const body = new THREE.Mesh(
    new THREE.BoxGeometry(0.028, 0.020, 0.032),
    new THREE.MeshBasicMaterial({ color, wireframe: !isSelected, transparent: true, opacity: 0.85 })
  );
  body.position.set(0, 0, -0.016);
  group.add(body);

  const axisGeo = new THREE.BufferGeometry().setFromPoints([
    origin, new THREE.Vector3(0.06, 0, 0),
    origin, new THREE.Vector3(0, 0.06, 0),
    origin, new THREE.Vector3(0, 0, 0.10),
  ]);
  const axisCols = new Float32Array([
    1, 0.3, 0.3, 1, 0.3, 0.3,
    0.2, 0.9, 0.4, 0.2, 0.9, 0.4,
    0.2, 0.7, 1, 0.2, 0.7, 1,
  ]);
  axisGeo.setAttribute('color', new THREE.BufferAttribute(axisCols, 3));
  group.add(new THREE.LineSegments(axisGeo, new THREE.LineBasicMaterial({ vertexColors: true })));
  return group;
}

function rebuildCameraFrustums() {
  for (const obj of Object.values(state.camFrustums)) {
    scene.remove(obj);
  }
  state.camFrustums = {};
  if (!state.camerasData || !state.bootstrap?.capabilities?.has_3d_scene) return;
  for (const camMeta of state.camerasData.cameras || []) {
    const grp = buildFrustumObject(camMeta, camMeta.name === state.selectedCamera);
    grp.visible = state.showFrustums;
    scene.add(grp);
    state.camFrustums[camMeta.name] = grp;
  }
  updateCameraFrustumTransforms();
}

const _camOptMat = new THREE.Matrix4();
function updateCameraFrustumTransforms() {
  if (!state.camerasData) return;
  for (const camMeta of state.camerasData.cameras || []) {
    const grp = state.camFrustums[camMeta.name];
    if (!grp) continue;
    grp.visible = state.showFrustums;
    const cid = camMeta.cam_id;
    if (state.lastCams && cid != null && (cid + 1) * 12 <= state.lastCams.length) {
      const o = cid * 12;
      const px = state.lastCams[o], py = state.lastCams[o + 1], pz = state.lastCams[o + 2];
      // MuJoCo cam_xmat columns -> optical columns = [+col0, -col1, -col2]
      _camOptMat.set(
        state.lastCams[o + 3], -state.lastCams[o + 4], -state.lastCams[o + 5], 0,
        state.lastCams[o + 6], -state.lastCams[o + 7], -state.lastCams[o + 8], 0,
        state.lastCams[o + 9], -state.lastCams[o + 10], -state.lastCams[o + 11], 0,
        0, 0, 0, 1
      );
      grp.position.set(px, py, pz);
      grp.quaternion.setFromRotationMatrix(_camOptMat);
    } else if (camMeta.world_position_m && camMeta.world_orientation_xyzw) {
      const p = camMeta.world_position_m;
      const q = camMeta.world_orientation_xyzw;
      grp.position.set(p[0], p[1], p[2]);
      grp.quaternion.set(q[0], q[1], q[2], q[3]);
    }
  }
  updateCameraGizmoHandles();
}

const _mat4 = new THREE.Matrix4();
function applyFrameBytes(b64) {
  if (!b64 || !state.sceneMeta) return;
  const buf = decodeB64(b64);
  const f32 = new Float32Array(buf);
  const nG = state.sceneMeta.n_geoms;
  const nF = state.sceneMeta.n_flex_verts;
  const nC = state.sceneMeta.n_cams;

  let off = 0;
  const gPos = f32.subarray(off, off + nG * 3); off += nG * 3;
  const gMat = f32.subarray(off, off + nG * 9); off += nG * 9;
  const fPos = f32.subarray(off, off + nF * 3); off += nF * 3;
  const cams = f32.subarray(off, off + nC * 12);

  for (let i = 0; i < nG; i++) {
    const mesh = state.geomMeshes[i];
    const p = i * 3;
    const m = i * 9;
    mesh.position.set(gPos[p], gPos[p + 1], gPos[p + 2]);
    _mat4.set(
      gMat[m], gMat[m + 1], gMat[m + 2], 0,
      gMat[m + 3], gMat[m + 4], gMat[m + 5], 0,
      gMat[m + 6], gMat[m + 7], gMat[m + 8], 0,
      0, 0, 0, 1
    );
    mesh.quaternion.setFromRotationMatrix(_mat4);
  }

  for (const item of state.flexObjects) {
    const f = item.spec;
    const attr = item.obj.geometry.getAttribute('position');
    const arr = attr.array;
    if (f.dim === 1) {
      for (let k = 0; k < f.edges.length; k++) {
        const vi = (f.vert_adr + f.edges[k]) * 3;
        arr[k * 3] = fPos[vi];
        arr[k * 3 + 1] = fPos[vi + 1];
        arr[k * 3 + 2] = fPos[vi + 2];
      }
    } else {
      for (let v = 0; v < f.vert_num; v++) {
        const vi = (f.vert_adr + v) * 3;
        arr[v * 3] = fPos[vi];
        arr[v * 3 + 1] = fPos[vi + 1];
        arr[v * 3 + 2] = fPos[vi + 2];
      }
      item.obj.geometry.computeVertexNormals();
    }
    attr.needsUpdate = true;
  }

  state.lastCams = cams;
  updateCameraFrustumTransforms();
  const viewCam = el('sel-view-cam').value;
  if (viewCam !== '__orbit__') applyCameraPreset(parseInt(viewCam, 10));
}

function applyCameraPreset(camIdx) {
  if (!state.lastCams || !state.sceneMeta) return;
  const activeMeta = (state.camerasData?.cameras || []).find((c) => c.cam_id === camIdx);
  const camSpec = activeMeta || state.sceneMeta.cameras[camIdx];
  if (!camSpec) return;
  const o = camIdx * 12;
  const cx = state.lastCams[o], cy = state.lastCams[o + 1], cz = state.lastCams[o + 2];
  // MuJoCo camera looks along -Z column of cam_xmat (cols 2,5,8), up is +Y column (cols 1,4,7).
  const look = new THREE.Vector3(-state.lastCams[o + 5], -state.lastCams[o + 8], -state.lastCams[o + 11]);
  const up = new THREE.Vector3(state.lastCams[o + 4], state.lastCams[o + 7], state.lastCams[o + 10]);
  camera.fov = camSpec.fovy_deg || camSpec.fovy || 45;
  camera.position.set(cx, cy, cz);
  camera.up.copy(up);
  orbit.target.set(cx + look.x * 0.8, cy + look.y * 0.8, cz + look.z * 0.8);
  camera.updateProjectionMatrix();
  orbit.update();
}

// ---------------------------------------------------------------------------
// Dynamic Embodiment Control Setup From RobotDescription
// ---------------------------------------------------------------------------
function setupDynamicControls(desc, caps) {
  el('robot-badge').textContent = `${desc.robot_id} (${desc.backend.kind})`;
  el('clock-badge').textContent = caps.clock_mode;

  const profiles = desc.profiles || [];
  state.poseBindings = profiles.filter((b) => b.profile === 'tool.pose.linear/1');
  state.jointBindingSmooth = profiles.find((b) => b.profile === 'joints.smooth/1') || null;
  state.jointBindingTraj = profiles.find((b) => b.profile === 'joints.trajectory/1') || null;
  state.gripperBinding = profiles.find((b) => b.profile === 'gripper.width/1') || null;
  state.graspBinding = profiles.find((b) => b.profile === 'gripper.grasp/1') || null;
  state.handBinding = profiles.find((b) => b.profile === 'hand.posture/1') || null;
  state.baseBinding = profiles.find((b) => b.profile === 'base.planar_velocity/1') || null;

  // 1. Point-Space section + N TransformControls gizmo markers
  if (state.poseBindings.length > 0) {
    el('sec-pose').hidden = false;
    const tabs = el('pose-target-tabs');
    tabs.innerHTML = '';
    state.poseBindings.forEach((b, idx) => {
      const col = TARGET_COLORS[idx % TARGET_COLORS.length];
      state.targetMarkers[b.target] = makeMarker(col, 0.018, 0.88);
      state.actualMarkers[b.target] = makeMarker(col, 0.010, 0.95);
      state.sagLines[b.target] = makeLine(col);

      const btn = document.createElement('button');
      btn.className = 'btn sm';
      btn.textContent = b.target;
      btn.dataset.target = b.target;
      btn.addEventListener('click', () => selectPoseTarget(b.target));
      tabs.appendChild(btn);
    });
    selectPoseTarget(state.poseBindings[0].target);
  } else {
    gizmo.detach();
  }

  // 2. Joint-Space section
  const jb = state.jointBindingSmooth || state.jointBindingTraj;
  if (jb) {
    el('sec-joints').hidden = false;
    const sel = el('joint-profile-mode');
    sel.innerHTML = '';
    if (state.jointBindingSmooth) sel.add(new Option('joints.smooth/1', 'smooth'));
    if (state.jointBindingTraj) sel.add(new Option('joints.trajectory/1', 'trajectory'));
    sel.addEventListener('change', () => {
      const isSmooth = sel.value === 'smooth';
      el('wrap-speed-scale').hidden = !isSmooth;
      el('wrap-duration').hidden = isSmooth;
      scheduleCliPreview('joints');
    });
    el('wrap-speed-scale').hidden = sel.value !== 'smooth';
    el('wrap-duration').hidden = sel.value === 'smooth';

    state.jointLimits = jb.limits.joints || [];
    const container = el('joint-sliders');
    container.innerHTML = '';
    for (const jl of state.jointLimits) {
      const row = document.createElement('div');
      row.className = 'slider-row';
      row.innerHTML = `
        <div class="slider-head">
          <span>${jl.name}</span>
          <span id="jval-${jl.name}">0.000 ${jl.unit}</span>
        </div>
        <input id="jsld-${jl.name}" type="range" min="${jl.min_position}" max="${jl.max_position}" step="0.005" value="0" />
      `;
      container.appendChild(row);
      const inp = row.querySelector('input');
      inp.addEventListener('input', () => {
        const val = parseFloat(inp.value);
        state.jointDraft[jl.name] = val;
        el(`jval-${jl.name}`).textContent = `${val.toFixed(3)} ${jl.unit}`;
        schedulePreview('joints');
        scheduleCliPreview('joints');
      });
    }
  }

  // 3. Gripper
  if (state.gripperBinding) {
    el('sec-gripper').hidden = false;
    const lim = state.gripperBinding.limits;
    const sld = el('gripper-slider');
    sld.min = lim.min_width_m;
    sld.max = lim.max_width_m;
    sld.value = lim.max_width_m;
    el('gripper-val').textContent = `${lim.max_width_m.toFixed(3)} m`;
    if (state.graspBinding) el('btn-exec-grasp').hidden = false;
  }

  // 4. Hand postures
  if (state.handBinding) {
    el('sec-hand').hidden = false;
    const wrap = el('hand-posture-btns');
    wrap.innerHTML = '';
    for (const posture of Object.keys(state.handBinding.limits.postures || {})) {
      const btn = document.createElement('button');
      btn.className = 'btn sm';
      btn.textContent = posture;
      btn.addEventListener('click', () => executeAction({
        profile: 'hand.posture/1',
        target: state.handBinding.target,
        posture,
      }, `hand:${posture}`));
      wrap.appendChild(btn);
    }
  }

  // 5. Mobile Base
  if (state.baseBinding) el('sec-base').hidden = false;

  // 6. Cameras & live workbench
  refreshCameraSelectors(desc);
  if (caps.has_cameras) {
    el('sec-camera-rig').hidden = false;
  }

  // 7. Task HUD & perturbations
  if (caps.has_grader) el('sec-task-hud').hidden = false;
  if (caps.has_perturbations && (state.bootstrap.perturbations || []).length > 0) {
    el('sec-perturb').hidden = false;
    const sel = el('sel-pert-kind');
    sel.innerHTML = '';
    for (const p of state.bootstrap.perturbations) sel.add(new Option(p.label || p.kind, p.kind));
    sel.addEventListener('change', renderPertParams);
    renderPertParams();
  }

  if (!caps.has_3d_scene) {
    el('remote-overlay').hidden = false;
    gizmo.detach();
  }
}

function selectPoseTarget(targetName) {
  state.activePoseTarget = targetName;
  for (const btn of el('pose-target-tabs').querySelectorAll('button')) {
    btn.classList.toggle('active', btn.dataset.target === targetName);
  }
  const binding = state.poseBindings.find((b) => b.target === targetName);
  if (!binding) return;
  const fSel = el('pose-frame');
  fSel.innerHTML = '';
  for (const f of binding.limits.frames || ['world']) fSel.add(new Option(f, f));
  const spd = el('pose-speed');
  spd.min = binding.limits.min_speed_m_s;
  spd.max = binding.limits.max_speed_m_s;
  spd.value = binding.limits.default_speed_m_s;

  if (state.bootstrap.capabilities.has_3d_scene && state.targetMarkers[targetName] && state.gizmoMode === 'robot') {
    gizmo.attach(state.targetMarkers[targetName]);
  }
  syncPoseInputsFromGizmo();
  scheduleCliPreview('pose');
}

// ---------------------------------------------------------------------------
// Unified Camera Workbench (3D Frustums, Gizmo Placement, Optics & Occlusion)
// ---------------------------------------------------------------------------
function refreshCameraSelectors(desc) {
  const allCams = (desc.sensors || []).filter((s) => s.kind === 'camera' || s.kind === 'spectator_camera');
  el('sec-cameras').hidden = allCams.length === 0;
  const obsSel = el('sel-obs-cam');
  const prevObs = obsSel.value;
  obsSel.innerHTML = '';
  for (const c of allCams) {
    const tag = c.kind === 'spectator_camera' ? `${c.id} (spectator)` : c.id;
    obsSel.add(new Option(tag, c.id));
  }
  if (prevObs && allCams.some((c) => c.id === prevObs)) obsSel.value = prevObs;

  // Refresh viewport camera dropdown from live camerasData
  if (state.camerasData) {
    const viewSel = el('sel-view-cam');
    const prevView = viewSel.value;
    viewSel.innerHTML = '<option value="__orbit__">Orbit (Free)</option>';
    for (const c of state.camerasData.cameras || []) {
      if (c.cam_id != null) viewSel.add(new Option(c.name, String(c.cam_id)));
    }
    if ([...viewSel.options].some((o) => o.value === prevView)) viewSel.value = prevView;
    renderViewChips();
  }

  // Refresh pose-frame dropdown with updated camera frames
  const poseBinding = (desc.profiles || []).find(
    (b) => b.profile === 'tool.pose.linear/1' && b.target === state.activePoseTarget
  );
  if (poseBinding) {
    const fSel = el('pose-frame');
    const prevFrame = fSel.value;
    fSel.innerHTML = '';
    for (const f of poseBinding.limits.frames || ['world']) fSel.add(new Option(f, f));
    if (prevFrame && (poseBinding.limits.frames || []).includes(prevFrame)) fSel.value = prevFrame;
  }
}

function getSelectedCamMeta() {
  if (!state.camerasData || !state.selectedCamera) return null;
  return (state.camerasData.cameras || []).find((c) => c.name === state.selectedCamera) || null;
}

function getParentWorldTransform(camMeta) {
  // Compute world_T_parent = world_T_cam * inv(parent_T_cam) from live camera pose.
  const pPos = new THREE.Vector3(0, 0, 0);
  const pQuat = new THREE.Quaternion(0, 0, 0, 1);
  if (!camMeta || camMeta.parent_frame === 'world') return { pos: pPos, quat: pQuat };
  const grp = state.camFrustums[camMeta.name];
  const wPos = grp ? grp.position.clone() : new THREE.Vector3(...(camMeta.world_position_m || [0, 0, 0]));
  const wQuat = grp ? grp.quaternion.clone() : new THREE.Quaternion(...(camMeta.world_orientation_xyzw || [0, 0, 0, 1]));
  const lPos = new THREE.Vector3(...(camMeta.position_m || [0, 0, 0]));
  const lQuat = new THREE.Quaternion(...(camMeta.orientation_xyzw || [0, 0, 0, 1]));
  const invLQuat = lQuat.clone().invert();
  pQuat.copy(wQuat).multiply(invLQuat);
  pPos.copy(wPos).sub(lPos.clone().applyQuaternion(pQuat));
  return { pos: pPos, quat: pQuat };
}

function setGizmoMode(mode) {
  if (state.gizmoMode === 'arrange' && mode !== 'arrange') {
    // Arranging narrows the shared gizmo; give the other modes all of its axes back.
    state.arrange.drag = null;
    gizmo.showX = true; gizmo.showY = true; gizmo.showZ = true;
    gizmo.setMode('translate');
    el('btn-gizmo-translate').classList.add('active');
    el('btn-gizmo-rotate').classList.remove('active');
  }
  state.gizmoMode = mode;
  el('btn-mode-robot').classList.toggle('active', mode === 'robot');
  el('btn-mode-cam-pos').classList.toggle('active', mode === 'cam-pos');
  el('btn-mode-cam-aim').classList.toggle('active', mode === 'cam-aim');
  el('arrange-tools').hidden = mode !== 'arrange';
  el('btn-arrange').setAttribute('aria-pressed', String(mode === 'arrange'));
  el('btn-arrange').textContent = mode === 'arrange' ? 'Done' : 'Arrange';
  if (!state.bootstrap?.capabilities?.has_3d_scene) return;
  if (mode === 'arrange') {
    camPosMarker.visible = false;
    camAimMarker.visible = false;
    state.camAimLine.visible = false;
    placeArrangeHandle();
    return;
  }
  if (mode === 'robot') {
    camPosMarker.visible = false;
    camAimMarker.visible = false;
    state.camAimLine.visible = false;
    if (state.activePoseTarget && state.targetMarkers[state.activePoseTarget]) {
      gizmo.attach(state.targetMarkers[state.activePoseTarget]);
    } else {
      gizmo.detach();
    }
  } else {
    updateCameraGizmoHandles();
    const camMeta = getSelectedCamMeta();
    if (!camMeta) {
      gizmo.detach();
      return;
    }
    camPosMarker.visible = true;
    camAimMarker.visible = true;
    state.camAimLine.visible = true;
    gizmo.attach(mode === 'cam-pos' ? camPosMarker : camAimMarker);
  }
}

function updateCameraGizmoHandles() {
  const camMeta = getSelectedCamMeta();
  if (!camMeta || state.gizmoMode === 'robot') return;
  const grp = state.camFrustums[camMeta.name];
  const wPos = grp ? grp.position.clone() : new THREE.Vector3(...(camMeta.world_position_m || [0, 0, 0]));
  const wQuat = grp ? grp.quaternion.clone() : new THREE.Quaternion(...(camMeta.world_orientation_xyzw || [0, 0, 0, 1]));
  if (state.gizmoMode !== 'cam-pos' || !gizmo.dragging) {
    camPosMarker.position.copy(wPos);
    camPosMarker.quaternion.copy(wQuat);
  }
  const { pos: parPos, quat: parQuat } = getParentWorldTransform(camMeta);
  let aimWorld;
  if (camMeta.look_at_m) {
    aimWorld = new THREE.Vector3(...camMeta.look_at_m).applyQuaternion(parQuat).add(parPos);
  } else {
    aimWorld = new THREE.Vector3(0, 0, 0.55).applyQuaternion(wQuat).add(wPos);
  }
  if (state.gizmoMode !== 'cam-aim' || !gizmo.dragging) {
    camAimMarker.position.copy(aimWorld);
  }
  state.camAimLine.geometry.setFromPoints([camPosMarker.position, camAimMarker.position]);
}

function syncCameraInputsFromGizmo() {
  const camMeta = getSelectedCamMeta();
  if (!camMeta) return;
  const { pos: parPos, quat: parQuat } = getParentWorldTransform(camMeta);
  const invParQuat = parQuat.clone().invert();
  const localPos = camPosMarker.position.clone().sub(parPos).applyQuaternion(invParQuat);
  const localAim = camAimMarker.position.clone().sub(parPos).applyQuaternion(invParQuat);
  el('cam-px').value = localPos.x.toFixed(4);
  el('cam-py').value = localPos.y.toFixed(4);
  el('cam-pz').value = localPos.z.toFixed(4);
  el('cam-ax').value = localAim.x.toFixed(4);
  el('cam-ay').value = localAim.y.toFixed(4);
  el('cam-az').value = localAim.z.toFixed(4);
  state.camAimLine.geometry.setFromPoints([camPosMarker.position, camAimMarker.position]);
}

function syncCameraEditorPanel() {
  if (!state.camerasData) return;
  const cams = state.camerasData.cameras || [];
  const tabs = el('cam-tabs');
  tabs.innerHTML = '';
  for (const c of cams) {
    const btn = document.createElement('button');
    btn.className = 'btn sm' + (c.name === state.selectedCamera ? ' active' : '');
    btn.textContent = c.role === 'spectator' ? `${c.name} (spectator)` : c.name;
    btn.addEventListener('click', () => {
      state.selectedCamera = c.name;
      syncCameraEditorPanel();
      rebuildCameraFrustums();
      if (state.gizmoMode !== 'robot') setGizmoMode(state.gizmoMode);
      el('sel-obs-cam').value = c.name;
    });
    tabs.appendChild(btn);
  }

  const parSel = el('cam-parent');
  parSel.innerHTML = '';
  for (const f of state.camerasData.parent_frames || ['world']) parSel.add(new Option(f, f));

  const preSel = el('cam-preset');
  preSel.innerHTML = '<option value="">Custom FOV / Pinhole</option>';
  for (const p of state.camerasData.presets || []) {
    preSel.add(new Option(`${p.name} (${p.native_fovx_deg.toFixed(0)}x${p.native_fovy_deg.toFixed(0)})`, p.name));
  }

  const cam = getSelectedCamMeta();
  el('btn-cam-remove').disabled = !cam;
  if (!cam) return;

  el('cam-role').value = cam.role || 'robot';
  el('cam-parent').value = cam.parent_frame || 'world';
  el('cam-px').value = Number(cam.position_m[0]).toFixed(4);
  el('cam-py').value = Number(cam.position_m[1]).toFixed(4);
  el('cam-pz').value = Number(cam.position_m[2]).toFixed(4);

  let aim = cam.look_at_m;
  if (!aim) {
    const q = new THREE.Quaternion(...cam.orientation_xyzw);
    const fwd = new THREE.Vector3(0, 0, 0.55).applyQuaternion(q);
    aim = [cam.position_m[0] + fwd.x, cam.position_m[1] + fwd.y, cam.position_m[2] + fwd.z];
  }
  el('cam-ax').value = Number(aim[0]).toFixed(4);
  el('cam-ay').value = Number(aim[1]).toFixed(4);
  el('cam-az').value = Number(aim[2]).toFixed(4);
  el('cam-roll').value = String(cam.roll_deg ?? 0);

  el('cam-preset').value = cam.preset || '';
  const [w, h] = cam.resolution || [640, 480];
  el('cam-w').value = String(w);
  el('cam-h').value = String(h);
  el('cam-dmin').value = String(cam.depth_range_m?.[0] ?? 0.10);
  el('cam-dmax').value = String(cam.depth_range_m?.[1] ?? 5.0);
  el('cam-depth').checked = Boolean(cam.depth);

  const [fx, fy] = cam.focal_px || [520, 520];
  const [cx, cy] = cam.principal_px || [w / 2, h / 2];
  el('cam-fx').value = Number(fx).toFixed(1);
  el('cam-fy').value = Number(fy).toFixed(1);
  el('cam-cx').value = Number(cx).toFixed(1);
  el('cam-cy').value = Number(cy).toFixed(1);

  const isCustomPinhole = !cam.preset && (
    cam.calibration === 'calibrated'
    || Math.abs(fx - fy) > 0.5
    || Math.abs(cx - w / 2) > 0.5
    || Math.abs(cy - h / 2) > 0.5
  );
  el('cam-fov-mode').value = isCustomPinhole ? 'pinhole' : 'fovy_deg';
  el('cam-fov-val').value = Number(cam.fovy_deg).toFixed(1);
  updateCameraOpticsVisibility();
  el('cam-optics-badge').textContent = `${cam.fovx_deg}x${cam.fovy_deg} (D ${cam.fovd_deg}) deg`;
}

function updateCameraOpticsVisibility() {
  const hasPreset = Boolean(el('cam-preset').value);
  const mode = el('cam-fov-mode').value;
  el('wrap-cam-fov').hidden = hasPreset || mode === 'pinhole';
  el('wrap-cam-pinhole').hidden = hasPreset || mode !== 'pinhole';
  el('cam-fov-mode').disabled = hasPreset;
}

function buildCameraSpecFromInputs() {
  const pos = [parseFloat(el('cam-px').value), parseFloat(el('cam-py').value), parseFloat(el('cam-pz').value)];
  const aim = [parseFloat(el('cam-ax').value), parseFloat(el('cam-ay').value), parseFloat(el('cam-az').value)];
  const w = Math.max(64, Math.round(parseFloat(el('cam-w').value) || 640));
  const h = Math.max(64, Math.round(parseFloat(el('cam-h').value) || 480));
  const dmin = Math.max(0.01, parseFloat(el('cam-dmin').value) || 0.10);
  const dmax = Math.max(dmin + 0.1, parseFloat(el('cam-dmax').value) || 5.0);
  const spec = {
    enabled: true,
    role: el('cam-role').value,
    parent_frame: el('cam-parent').value || 'world',
    pos_m: pos,
    look_at_m: aim,
    roll_deg: parseFloat(el('cam-roll').value) || 0,
    resolution: [w, h],
    depth: el('cam-depth').checked,
    depth_range_m: [dmin, dmax],
  };
  const preset = el('cam-preset').value;
  if (preset) {
    spec.preset = preset;
  } else {
    const mode = el('cam-fov-mode').value;
    if (mode === 'pinhole') {
      spec.focal_px = [parseFloat(el('cam-fx').value) || 520, parseFloat(el('cam-fy').value) || 520];
      spec.principal_px = [parseFloat(el('cam-cx').value) || w / 2, parseFloat(el('cam-cy').value) || h / 2];
    } else {
      spec.fovy_deg = Math.min(175, Math.max(5, parseFloat(el('cam-fov-val').value) || 58));
    }
  }
  return spec;
}

function scheduleCameraCommit() {
  clearTimeout(state.camEditTimer);
  state.camEditTimer = setTimeout(() => commitCameraEdit(), 80);
}

async function commitCameraEdit() {
  if (!state.selectedCamera || !state.bootstrap?.capabilities?.has_cameras || state.busy) return;
  const name = state.selectedCamera;
  try {
    const spec = buildCameraSpecFromInputs();
    const res = await apiJson('/api/cameras/set', { name, spec });
    state.camerasData = res.cameras;
    state.bootstrap.description = res.description;
    refreshCameraSelectors(res.description);
    if (res.frame_b64) applyFrameBytes(res.frame_b64);
    rebuildCameraFrustums();
    const cam = getSelectedCamMeta();
    if (cam) el('cam-optics-badge').textContent = `${cam.fovx_deg}x${cam.fovy_deg} (D ${cam.fovd_deg}) deg`;
    if (el('sel-obs-cam').value === name && !el('obs-img').hidden) {
      await captureSelectedCamera(false);
    }
    await refreshVisibilityHud();
    setStatus(`Updated camera ${name}`);
  } catch (err) {
    setStatus(`Camera edit: ${err.message}`);
  }
}

function renderVisibilityHud(reports) {
  const hud = el('vis-hud');
  if (!reports || reports.length === 0) {
    hud.hidden = true;
    return;
  }
  hud.hidden = false;
  hud.innerHTML = '<span class="hint">Robot cameras on the target:</span>';
  for (const r of reports) {
    if (r.role === 'spectator') continue;
    const span = document.createElement('span');
    let cls = 'pill ok';
    let text = `${r.camera} sees it`;
    if (r.visible) {
      text = `${r.camera} sees it, ${Number(r.depth_m).toFixed(2)} m away`;
    } else if (r.occluded) {
      cls = 'pill err';
      text = `${r.camera}: ${r.reason}`.replace("occluded by", "view blocked by");
    } else {
      cls = 'pill warn';
      text = `${r.camera}: ${r.reason}`.replace("out of FOV", "outside the picture");
    }
    span.className = cls;
    span.textContent = text;
    hud.appendChild(span);
  }
}

async function refreshVisibilityHud(pointWorld = null, usePreview = false) {
  if (!state.bootstrap?.capabilities?.has_cameras || state.busy) return;
  let pt = pointWorld || state.lastClickWorld;
  if (!pt && state.activePoseTarget && state.targetMarkers[state.activePoseTarget]) {
    const p = state.targetMarkers[state.activePoseTarget].position;
    pt = [p.x, p.y, p.z];
  }
  if (!pt) return;
  try {
    const res = await apiJson('/api/cameras/visibility', { point_world_m: pt, use_preview: usePreview });
    renderVisibilityHud(res.reports || []);
  } catch {
    // Non-fatal HUD update
  }
}

function renderObsImage() {
  if (!state.obsMeta) return;
  const img = el('obs-img');
  const modGroup = el('obs-modality-group');
  modGroup.hidden = !state.obsMeta.has_depth;
  if (state.obsModality === 'depth' && state.obsMeta.depth_b64) {
    img.src = `data:image/png;base64,${state.obsMeta.depth_b64}`;
  } else {
    state.obsModality = 'rgb';
    img.src = `data:${state.obsMeta.media_type};base64,${state.obsMeta.rgb_b64}`;
  }
  el('btn-obs-rgb').classList.toggle('active', state.obsModality === 'rgb');
  el('btn-obs-depth').classList.toggle('active', state.obsModality === 'depth');
  img.hidden = false;
  el('obs-placeholder').hidden = true;
}

async function captureSelectedCamera(recordStep = false) {
  const cam = el('sel-obs-cam').value;
  if (!cam) return;
  const res = await apiJson('/api/observe', { camera: cam, record_step: recordStep });
  state.obsMeta = res;
  renderObsImage();
  if (res.node) {
    state.nodes.push(res.node);
    state.activeNodeId = res.node.node_id;
    renderDAG();
  }
  setStatus(`Captured ${cam} (${res.width}x${res.height}${res.has_depth ? ' RGB-D' : ''})`);
}

function getToolPoseFromSamples(samples, binding) {
  for (const rid of binding.resources || []) {
    const s = samples[rid];
    if (s && s.tool) return s.tool;
  }
  const first = Object.values(samples || {}).find((s) => s && s.tool);
  return first ? first.tool : null;
}

function obsTimeSec(obs) {
  if (typeof obs.sim_time_s === 'number') return obs.sim_time_s;
  for (const s of Object.values(obs.samples || {})) {
    if (s && s.capture_time_ns != null) return Number(s.capture_time_ns) / 1e9;
  }
  return 0;
}

function syncFromObservation(obs, snapTargets = true) {
  if (!obs) return;
  el('sim-time-pill').textContent = `t = ${obsTimeSec(obs).toFixed(3)} s`;
  const rawSamples = obs.samples || {};
  const samples = {};
  for (const [k, s] of Object.entries(rawSamples)) {
    samples[k] = s && s.values ? s.values : s;
  }

  // Sync joints
  for (const jl of state.jointLimits) {
    for (const s of Object.values(samples)) {
      if (s && s.positions && jl.name in s.positions) {
        const val = Number(s.positions[jl.name]);
        state.jointDraft[jl.name] = val;
        const sld = el(`jsld-${jl.name}`);
        if (sld) sld.value = String(val);
        const lbl = el(`jval-${jl.name}`);
        if (lbl) lbl.textContent = `${val.toFixed(3)} ${jl.unit}`;
        break;
      }
    }
  }

  // Sync gripper
  if (state.gripperBinding) {
    for (const rid of state.gripperBinding.resources || []) {
      const s = samples[rid];
      if (s && typeof s.width_m === 'number') {
        el('gripper-slider').value = String(s.width_m);
        el('gripper-val').textContent = `${s.width_m.toFixed(3)} m`;
      }
    }
  }

  // Sync pose markers
  for (const b of state.poseBindings) {
    const tool = getToolPoseFromSamples(samples, b);
    if (!tool) continue;
    const p = tool.position_m;
    const q = tool.orientation_xyzw;
    if (state.actualMarkers[b.target]) {
      state.actualMarkers[b.target].position.set(p[0], p[1], p[2]);
      state.actualMarkers[b.target].quaternion.set(q[0], q[1], q[2], q[3]);
    }
    if (snapTargets && state.targetMarkers[b.target]) {
      state.targetMarkers[b.target].position.set(p[0], p[1], p[2]);
      state.targetMarkers[b.target].quaternion.set(q[0], q[1], q[2], q[3]);
    }
  }
  updateSagLines();
  if (snapTargets) syncPoseInputsFromGizmo();
}

function updateSagLines() {
  for (const b of state.poseBindings) {
    const line = state.sagLines[b.target];
    const act = state.actualMarkers[b.target];
    const tgt = state.targetMarkers[b.target];
    if (line && act && tgt) {
      line.geometry.setFromPoints([act.position, tgt.position]);
    }
  }
}

function syncPoseInputsFromGizmo() {
  const tgt = state.targetMarkers[state.activePoseTarget];
  if (!tgt) return;
  const isDelta = el('pose-mode').value === 'delta';
  const act = state.actualMarkers[state.activePoseTarget];
  if (isDelta && act) {
    el('pos-x').value = (tgt.position.x - act.position.x).toFixed(4);
    el('pos-y').value = (tgt.position.y - act.position.y).toFixed(4);
    el('pos-z').value = (tgt.position.z - act.position.z).toFixed(4);
    el('quat-x').value = '0.0000';
    el('quat-y').value = '0.0000';
    el('quat-z').value = '0.0000';
    el('quat-w').value = '1.0000';
  } else {
    el('pos-x').value = tgt.position.x.toFixed(4);
    el('pos-y').value = tgt.position.y.toFixed(4);
    el('pos-z').value = tgt.position.z.toFixed(4);
    el('quat-x').value = tgt.quaternion.x.toFixed(4);
    el('quat-y').value = tgt.quaternion.y.toFixed(4);
    el('quat-z').value = tgt.quaternion.z.toFixed(4);
    el('quat-w').value = tgt.quaternion.w.toFixed(4);
  }
  updateSagLines();
}

function syncGizmoFromPoseInputs() {
  const tgt = state.targetMarkers[state.activePoseTarget];
  if (!tgt) return;
  const x = parseFloat(el('pos-x').value);
  const y = parseFloat(el('pos-y').value);
  const z = parseFloat(el('pos-z').value);
  const qx = parseFloat(el('quat-x').value);
  const qy = parseFloat(el('quat-y').value);
  const qz = parseFloat(el('quat-z').value);
  const qw = parseFloat(el('quat-w').value);
  if ([x, y, z].every(Number.isFinite)) {
    if (el('pose-mode').value === 'delta' && state.actualMarkers[state.activePoseTarget]) {
      const a = state.actualMarkers[state.activePoseTarget].position;
      tgt.position.set(a.x + x, a.y + y, a.z + z);
    } else {
      tgt.position.set(x, y, z);
    }
  }
  if ([qx, qy, qz, qw].every(Number.isFinite)) {
    const q = new THREE.Quaternion(qx, qy, qz, qw);
    if (q.lengthSq() > 1e-6) tgt.quaternion.copy(q.normalize());
  }
  updateSagLines();
}

// ---------------------------------------------------------------------------
// Action Builders + Live homunculus CLI Preview
// ---------------------------------------------------------------------------
function buildPoseAction() {
  const isDelta = el('pose-mode').value === 'delta';
  const frameId = el('pose-frame').value || 'world';
  const speed = parseFloat(el('pose-speed').value);
  const pos = [parseFloat(el('pos-x').value), parseFloat(el('pos-y').value), parseFloat(el('pos-z').value)];
  const q = new THREE.Quaternion(
    parseFloat(el('quat-x').value),
    parseFloat(el('quat-y').value),
    parseFloat(el('quat-z').value),
    parseFloat(el('quat-w').value)
  ).normalize();
  const ori = [q.x, q.y, q.z, q.w];

  const action = {
    profile: 'tool.pose.linear/1',
    target: state.activePoseTarget,
    frame_id: frameId,
    speed_m_s: Number.isFinite(speed) ? speed : undefined,
  };
  if (isDelta) {
    action.delta_pose = { position_m: pos, orientation_xyzw: ori };
  } else {
    action.position_m = pos;
    action.orientation_xyzw = ori;
  }
  return action;
}

function buildJointAction() {
  const mode = el('joint-profile-mode').value;
  const joints = state.jointLimits.map((j) => j.name);
  const posMap = Object.fromEntries(joints.map((name) => [name, Number(state.jointDraft[name] ?? 0)]));
  const positions = joints.map((name) => posMap[name]);
  const binding = mode === 'smooth' ? state.jointBindingSmooth : state.jointBindingTraj;
  if (mode === 'smooth') {
    const scale = parseFloat(el('joint-speed-scale').value);
    return {
      profile: 'joints.smooth/1',
      target: binding.target,
      positions: posMap,
      speed_scale: Number.isFinite(scale) ? scale : 1.0,
    };
  }
  const dur = parseFloat(el('joint-duration').value) || 1.5;
  return {
    profile: 'joints.trajectory/1',
    target: binding.target,
    joints,
    points: [{ time_s: dur, positions, velocities: joints.map(() => 0.0) }],
  };
}

function scheduleCliPreview(kind) {
  clearTimeout(state.cliTimer);
  state.cliTimer = setTimeout(async () => {
    try {
      let action = null;
      if (kind === 'pose' && state.activePoseTarget) action = buildPoseAction();
      else if (kind === 'joints' && state.jointLimits.length) action = buildJointAction();
      else if (kind === 'gripper' && state.gripperBinding) {
        action = {
          profile: 'gripper.width/1',
          target: state.gripperBinding.target,
          width_m: parseFloat(el('gripper-slider').value),
        };
      }
      if (!action) return;
      const res = await apiJson('/api/format-cli', { action });
      el('next-cli-code').textContent = res.display;
    } catch {
      // Incomplete numeric edit while typing
    }
  }, 60);
}

// ---------------------------------------------------------------------------
// Live 60 FPS Kinematic Preview
// ---------------------------------------------------------------------------
function schedulePreview(kind) {
  if (!state.bootstrap || !state.bootstrap.capabilities.has_preview_ik || state.busy) return;
  clearTimeout(state.previewTimer);
  state.previewTimer = setTimeout(async () => {
    try {
      let payload;
      if (kind === 'pose') {
        const tgt = state.targetMarkers[state.activePoseTarget];
        if (!tgt) return;
        payload = {
          target: state.activePoseTarget,
          position_m: [tgt.position.x, tgt.position.y, tgt.position.z],
          orientation_xyzw: [tgt.quaternion.x, tgt.quaternion.y, tgt.quaternion.z, tgt.quaternion.w],
        };
      } else {
        payload = { joint_positions: state.jointDraft };
      }
      const res = await apiJson('/api/preview', payload);
      if (res.frame_b64) applyFrameBytes(res.frame_b64);
      if (res.visibility) renderVisibilityHud(res.visibility);
      const badge = el('ik-badge');
      if (res.preview.reachable) {
        badge.className = 'pill ok';
        badge.textContent = res.preview.position_error_m != null
          ? `Reachable, ${(res.preview.position_error_m * 1000).toFixed(1)} mm off`
          : 'Reachable';
      } else {
        badge.className = 'pill warn';
        badge.textContent = res.preview.detail ? `Out of reach: ${res.preview.detail}` : 'Out of reach';
      }
    } catch (err) {
      setStatus(`Preview: ${err.message}`);
    }
  }, 35);
}

// ---------------------------------------------------------------------------
// Execute Real homunculus Goal (NDJSON Stream)
// ---------------------------------------------------------------------------
async function executeAction(action, label = '') {
  if (state.busy) return;
  state.busy = true;
  el('btn-stop').disabled = false;
  setStatus(`${PROFILE_WORDS[action.profile] || action.profile}: moving`);
  try {
    const res = await fetch('/api/execute', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, label }),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop() || '';
      for (const line of lines) {
        if (!line.trim()) continue;
        const ev = JSON.parse(line);
        if (ev.type === 'frame') {
          if (ev.frame_b64) applyFrameBytes(ev.frame_b64);
          syncFromObservation({ sim_time_s: ev.sim_time_s, samples: ev.samples }, false);
        } else if (ev.type === 'done') {
          if (ev.frame_b64) applyFrameBytes(ev.frame_b64);
          state.nodes.push(ev.node);
          state.activeNodeId = ev.node.node_id;
          syncFromObservation({ sim_time_s: ev.node.sim_time_s, samples: ev.node.samples }, true);
          renderDAG();
          renderTaskHud(ev.node);
          const gState = ev.goal ? ev.goal.state : 'done';
          const stepNo = traceBranch(ev.node.node_id).length - 1;
          if (action.profile === 'tool.pose.linear/1') markGoal('move');
          if (action.profile.startsWith('gripper.')) markGoal('grip');
          if (gState === 'succeeded' || gState === 'done') {
            setStatus(`Step ${stepNo} saved`);
          } else {
            setStatus(`Step ${stepNo} saved, but the move ${gState}: ${failureText(ev.node)}`);
          }
        } else if (ev.type === 'error') {
          setStatus(`Error [${ev.code}]: ${ev.detail}`);
        }
      }
    }
  } catch (err) {
    setStatus(`Execute failed: ${err.message}`);
  } finally {
    state.busy = false;
    el('btn-stop').disabled = true;
    refreshPictureIfShown();
  }
}

// Keep the picture on Teach in step with the scene after anything moves.
function refreshPictureIfShown() {
  if (state.obsMeta) captureSelectedCamera(false).catch(() => {});
}

function failureText(node) {
  const res = node?.edge?.goal_result || {};
  return res.detail || String(res.reason || node?.edge?.goal_state || 'unknown reason').replace(/_/g, ' ');
}

// ---------------------------------------------------------------------------
// Checkpoint DAG + Branch CLI Rendering
// ---------------------------------------------------------------------------
function traceBranch(leafId) {
  const byId = Object.fromEntries(state.nodes.map((n) => [n.node_id, n]));
  const chain = [];
  let cur = leafId;
  const seen = new Set();
  while (cur && byId[cur] && !seen.has(cur)) {
    seen.add(cur);
    chain.push(byId[cur]);
    cur = byId[cur].parent_id;
  }
  chain.reverse();
  return chain;
}

function renderTaskHud(node) {
  if (!state.bootstrap.capabilities.has_grader) return;
  el('task-hud-json').textContent = JSON.stringify({
    grade: node.grade_preview || {},
    telemetry: node.telemetry || {},
  }, null, 2);
}

const PROFILE_WORDS = {
  'tool.pose.linear/1': 'Move hand',
  'joints.smooth/1': 'Move joints',
  'joints.trajectory/1': 'Move joints',
  'gripper.width/1': 'Set gripper',
  'gripper.grasp/1': 'Grasp',
  'hand.posture/1': 'Hand posture',
  'base.planar_velocity/1': 'Drive base',
};

// Plain-language title and detail for a recorded step.
function describeStep(n) {
  if (!n.parent_id) return { title: 'Start', detail: 'Scene as loaded' };
  const edge = n.edge || {};
  if (edge.kind === 'goal') {
    const words = PROFILE_WORDS[edge.profile] || edge.profile;
    const act = edge.action || {};
    let detail = words;
    if (edge.profile === 'tool.pose.linear/1' && act.position_m) {
      detail = `Hand to ${act.position_m.map((v) => Number(v).toFixed(2)).join(', ')}`;
    } else if (edge.profile === 'gripper.width/1' && act.width_m != null) {
      detail = `Gripper to ${(act.width_m * 1000).toFixed(0)} mm`;
    } else if (edge.profile === 'hand.posture/1' && act.posture) {
      detail = `Hand: ${act.posture}`;
    }
    const auto = /^[a-z_.]+\/\d+:|^gripper:|^hand:|^grasp$|^base_move$/.test(n.label);
    return { title: auto ? detail : n.label.replace(/ \([a-z_]+\)$/, ''), detail: auto ? '' : detail };
  }
  if (edge.kind === 'observe') return { title: `Picture from ${n.label.replace(/^observe:/, '')}`, detail: '' };
  if (String(edge.kind || '').startsWith('precarious:')) {
    return { title: `Disturbed: ${edge.kind.slice('precarious:'.length).replace(/_/g, ' ')}`, detail: '' };
  }
  return { title: n.label, detail: '' };
}

function renderDAG() {
  const list = el('dag-list');
  list.innerHTML = '';
  const steps = state.nodes.length - 1;
  el('dag-count').textContent = `${steps} step${steps === 1 ? '' : 's'}`;

  const children = {};
  for (const n of state.nodes) {
    const p = n.parent_id || '__root__';
    (children[p] = children[p] || []).push(n);
  }

  function walk(parentId, depth, altLevel) {
    (children[parentId] || []).forEach((n, idx) => {
      const isAlt = idx > 0;
      const level = altLevel + (isAlt ? 1 : 0);
      const { title, detail } = describeStep(n);
      const li = document.createElement('li');
      li.className = 'step' + (n.node_id === state.activeNodeId ? ' active' : '') + (isAlt ? ' alt' : '');
      li.style.marginLeft = `${Math.min(level, 6) * 14}px`;
      li.tabIndex = 0;
      li.title = n.edge?.cli_display || 'Initial state';
      const goalState = n.edge?.goal_state;
      const flags = [];
      if (isAlt) flags.push('<span class="flag">alternate take</span>');
      if (n.is_precarious_root) flags.push('<span class="flag">disturbed</span>');
      if (n.parent_id && !n.is_playable) {
        const word = goalState && goalState !== 'succeeded' ? goalState : 'not replayable';
        flags.push(`<span class="bad" title="${failureText(n).replace(/"/g, '&quot;')}">${word}</span>`);
      }
      li.innerHTML = `
        <span class="n">${depth === 0 ? '' : depth}</span>
        <span class="what"></span>
        <span class="meta"><span>t ${Number(n.sim_time_s || 0).toFixed(2)} s</span>${detail ? '<span class="detail"></span>' : ''}${flags.join('')}</span>
      `;
      li.querySelector('.what').textContent = title;
      if (detail) li.querySelector('.detail').textContent = detail;
      const open = () => restoreNode(n.node_id);
      li.addEventListener('click', open);
      li.addEventListener('keydown', (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); open(); } });
      list.appendChild(li);
      walk(n.node_id, depth + 1, level);
    });
  }
  walk('__root__', 0, 0);
  list.querySelector('.step.active')?.scrollIntoView({ block: 'nearest' });

  const chain = traceBranch(state.activeNodeId).slice(1);
  if (chain.length === 0) {
    el('branch-cli-code').textContent = 'No steps yet. Make a move on Teach.';
  } else {
    el('branch-cli-code').textContent = chain
      .map((n, i) => `# ${i + 1}. ${describeStep(n).title}\n${n.edge?.cli_display || '# (not replayable)'}`)
      .join('\n\n');
  }
}

async function restoreNode(nodeId) {
  if (!state.bootstrap.capabilities.has_checkpoints) {
    state.activeNodeId = nodeId;
    renderDAG();
    setStatus(`Selected ${nodeId} (checkpoints unavailable on this target)`);
    return;
  }
  if (state.busy) return;
  try {
    const res = await apiJson('/api/restore', { node_id: nodeId });
    state.activeNodeId = nodeId;
    if (res.frame_b64) applyFrameBytes(res.frame_b64);
    syncFromObservation(res.observation, true);
    renderDAG();
    renderTaskHud(res.node);
    setStatus(`Back at step ${traceBranch(nodeId).length - 1}`);
    refreshPictureIfShown();
  } catch (err) {
    setStatus(`Restore failed: ${err.message}`);
  }
}

// ---------------------------------------------------------------------------
// Perturbations
// ---------------------------------------------------------------------------
function renderPertParams() {
  const kind = el('sel-pert-kind').value;
  const spec = (state.bootstrap.perturbations || []).find((p) => p.kind === kind);
  const wrap = el('pert-params');
  wrap.innerHTML = '';
  if (!spec) return;
  for (const p of spec.params || []) {
    const lbl = document.createElement('label');
    lbl.className = 'field';
    lbl.textContent = p.label || p.key;
    const inp = document.createElement('input');
    inp.dataset.key = p.key;
    inp.dataset.kind = p.kind;
    inp.type = p.kind === 'number' ? 'number' : 'text';
    if (p.step != null) inp.step = String(p.step);
    inp.value = String(p.default ?? '');
    lbl.appendChild(inp);
    wrap.appendChild(lbl);
  }
}

// ---------------------------------------------------------------------------
// Event Listeners & Boot
// ---------------------------------------------------------------------------
function applyViewChoice(value) {
  const sel = el('sel-view-cam');
  sel.value = value;
  if (value === '__orbit__') {
    camera.up.set(0, 0, 1);
    camera.fov = 45;
    camera.updateProjectionMatrix();
  } else {
    applyCameraPreset(parseInt(value, 10));
    const cam = (state.camerasData?.cameras || []).find((c) => String(c.cam_id) === value);
    if (cam && cam.role === 'robot') markGoal('look');
  }
  renderViewChips();
}

function renderViewChips() {
  const wrap = el('view-chips');
  const sel = el('sel-view-cam');
  wrap.innerHTML = '';
  [...sel.options].forEach((opt, idx) => {
    if (idx === 1) {
      const sep = document.createElement('span');
      sep.className = 'sep';
      wrap.appendChild(sep);
    }
    const cam = (state.camerasData?.cameras || []).find((c) => String(c.cam_id) === opt.value);
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = opt.value === '__orbit__' ? 'Free view' : opt.textContent;
    btn.title = opt.value === '__orbit__'
      ? 'Orbit freely with the mouse'
      : `Look through ${opt.textContent}${cam?.role === 'spectator' ? ' (spectator, not seen by the robot)' : ' (a robot camera)'}`;
    btn.setAttribute('aria-pressed', String(sel.value === opt.value));
    btn.addEventListener('click', () => applyViewChoice(opt.value));
    wrap.appendChild(btn);
  });
}

el('chk-frustums').addEventListener('change', (ev) => {
  state.showFrustums = ev.target.checked;
  updateCameraFrustumTransforms();
});

el('btn-mode-robot').addEventListener('click', () => setGizmoMode('robot'));
el('btn-mode-cam-pos').addEventListener('click', () => setGizmoMode('cam-pos'));
el('btn-mode-cam-aim').addEventListener('click', () => setGizmoMode('cam-aim'));

for (const id of ['cam-role', 'cam-parent', 'cam-preset', 'cam-fov-mode', 'cam-depth']) {
  el(id).addEventListener('change', () => {
    if (id === 'cam-preset' && el('cam-preset').value) {
      const p = (state.camerasData?.presets || []).find((x) => x.name === el('cam-preset').value);
      if (p) {
        el('cam-depth').checked = Boolean(p.default_depth);
        el('cam-dmin').value = String(p.depth_range_m[0]);
        el('cam-dmax').value = String(p.depth_range_m[1]);
      }
    }
    updateCameraOpticsVisibility();
    scheduleCameraCommit();
  });
}
for (const id of ['cam-px', 'cam-py', 'cam-pz', 'cam-ax', 'cam-ay', 'cam-az', 'cam-roll', 'cam-fov-val', 'cam-fx', 'cam-fy', 'cam-cx', 'cam-cy', 'cam-w', 'cam-h', 'cam-dmin', 'cam-dmax']) {
  el(id).addEventListener('input', () => scheduleCameraCommit());
}

el('btn-cam-add').addEventListener('click', async () => {
  if (!state.bootstrap?.capabilities?.has_cameras || state.busy) return;
  const existing = new Set((state.camerasData?.cameras || []).map((c) => c.name));
  let idx = 1;
  while (existing.has(`cam_${idx}`)) idx += 1;
  const name = window.prompt('New camera name (no spaces):', `cam_${idx}`);
  if (!name || !name.trim()) return;
  const clean = name.trim().replace(/\s+/g, '_');
  try {
    const res = await apiJson('/api/cameras/set', {
      name: clean,
      spec: {
        enabled: true,
        role: 'robot',
        parent_frame: 'world',
        pos_m: [0.65, -0.45, 0.55],
        look_at_m: [0.25, 0.0, 0.10],
        resolution: [640, 480],
        fovy_deg: 58.0,
      },
    });
    state.camerasData = res.cameras;
    state.bootstrap.description = res.description;
    state.selectedCamera = clean;
    refreshCameraSelectors(res.description);
    if (res.frame_b64) applyFrameBytes(res.frame_b64);
    syncCameraEditorPanel();
    rebuildCameraFrustums();
    el('sel-obs-cam').value = clean;
    setGizmoMode('cam-pos');
    await captureSelectedCamera(false);
    setStatus(`Added camera ${clean}`);
  } catch (err) {
    setStatus(`Add camera failed: ${err.message}`);
  }
});

el('btn-cam-remove').addEventListener('click', async () => {
  if (!state.selectedCamera || !state.bootstrap?.capabilities?.has_cameras || state.busy) return;
  const name = state.selectedCamera;
  if (!window.confirm(`Delete camera "${name}"? It stays deleted until Studio restarts.`)) return;
  try {
    const res = await apiJson('/api/cameras/remove', { name });
    state.camerasData = res.cameras;
    state.bootstrap.description = res.description;
    const remaining = res.cameras.cameras || [];
    state.selectedCamera = remaining.length > 0 ? remaining[0].name : null;
    refreshCameraSelectors(res.description);
    if (res.frame_b64) applyFrameBytes(res.frame_b64);
    syncCameraEditorPanel();
    rebuildCameraFrustums();
    if (!state.selectedCamera && state.gizmoMode !== 'robot') setGizmoMode('robot');
    setStatus(`Removed camera ${name}`);
  } catch (err) {
    setStatus(`Remove camera failed: ${err.message}`);
  }
});

el('btn-export-cameras').addEventListener('click', async () => {
  try {
    const res = await apiJson('/api/cameras/export', { replace: el('chk-cam-replace').checked });
    const box = el('cam-export-code');
    box.textContent = res.toml_text;
    box.hidden = false;
    setStatus(`Saved ${res.camera_count} cameras to ${res.path}`);
  } catch (err) {
    setStatus(`Export cameras failed: ${err.message}`);
  }
});

el('btn-copy-cameras').addEventListener('click', async () => {
  const box = el('cam-export-code');
  if (box.hidden || !box.textContent) {
    el('btn-export-cameras').click();
    return;
  }
  await navigator.clipboard.writeText(box.textContent);
  setStatus('Copied cameras.toml to clipboard');
});

el('btn-obs-rgb').addEventListener('click', () => { state.obsModality = 'rgb'; renderObsImage(); });
el('btn-obs-depth').addEventListener('click', () => { state.obsModality = 'depth'; renderObsImage(); });

el('chk-colliders').addEventListener('change', (ev) => {
  for (const m of state.colliderMeshes) m.visible = ev.target.checked;
});
el('chk-wireframe').addEventListener('change', (ev) => {
  for (const m of state.allMaterials) m.wireframe = ev.target.checked;
});
el('chk-axes').addEventListener('change', (ev) => {
  axesHelper.visible = ev.target.checked;
});

el('pose-mode').addEventListener('change', () => { syncPoseInputsFromGizmo(); scheduleCliPreview('pose'); });
el('pose-frame').addEventListener('change', () => scheduleCliPreview('pose'));
el('pose-speed').addEventListener('input', () => scheduleCliPreview('pose'));
for (const id of ['pos-x', 'pos-y', 'pos-z', 'quat-x', 'quat-y', 'quat-z', 'quat-w']) {
  el(id).addEventListener('input', () => {
    syncGizmoFromPoseInputs();
    schedulePreview('pose');
    scheduleCliPreview('pose');
  });
}

el('btn-gizmo-translate').addEventListener('click', () => {
  gizmo.setMode('translate');
  el('btn-gizmo-translate').classList.add('active');
  el('btn-gizmo-rotate').classList.remove('active');
});
el('btn-gizmo-rotate').addEventListener('click', () => {
  gizmo.setMode('rotate');
  el('btn-gizmo-rotate').classList.add('active');
  el('btn-gizmo-translate').classList.remove('active');
});
el('btn-gizmo-snap-cur').addEventListener('click', () => {
  const act = state.actualMarkers[state.activePoseTarget];
  const tgt = state.targetMarkers[state.activePoseTarget];
  if (act && tgt) {
    tgt.position.copy(act.position);
    tgt.quaternion.copy(act.quaternion);
    syncPoseInputsFromGizmo();
    scheduleCliPreview('pose');
  }
});

el('btn-exec-pose').addEventListener('click', () => {
  executeAction(buildPoseAction(), el('pose-label').value);
  el('pose-label').value = '';
});

el('joint-speed-scale').addEventListener('input', () => scheduleCliPreview('joints'));
el('joint-duration').addEventListener('input', () => scheduleCliPreview('joints'));
el('btn-exec-joints').addEventListener('click', () => {
  executeAction(buildJointAction(), el('joint-label').value);
  el('joint-label').value = '';
});

el('gripper-slider').addEventListener('input', () => {
  el('gripper-val').textContent = `${parseFloat(el('gripper-slider').value).toFixed(3)} m`;
  scheduleCliPreview('gripper');
});
el('btn-grip-open').addEventListener('click', () => {
  el('gripper-slider').value = el('gripper-slider').max;
  el('gripper-slider').dispatchEvent(new Event('input'));
});
el('btn-grip-half').addEventListener('click', () => {
  const lo = parseFloat(el('gripper-slider').min);
  const hi = parseFloat(el('gripper-slider').max);
  el('gripper-slider').value = String((lo + hi) / 2);
  el('gripper-slider').dispatchEvent(new Event('input'));
});
el('btn-grip-close').addEventListener('click', () => {
  el('gripper-slider').value = el('gripper-slider').min;
  el('gripper-slider').dispatchEvent(new Event('input'));
});
el('btn-exec-gripper').addEventListener('click', () => {
  const w = parseFloat(el('gripper-slider').value);
  executeAction({ profile: 'gripper.width/1', target: state.gripperBinding.target, width_m: w }, `gripper:${w.toFixed(3)}m`);
});
el('btn-exec-grasp').addEventListener('click', () => {
  executeAction({ profile: 'gripper.grasp/1', target: state.graspBinding.target }, 'grasp');
});

el('btn-exec-base').addEventListener('click', () => {
  executeAction({
    profile: 'base.planar_velocity/1',
    target: state.baseBinding.target,
    forward_m_s: parseFloat(el('base-fwd').value) || 0,
    left_m_s: parseFloat(el('base-left').value) || 0,
    yaw_rate_rad_s: parseFloat(el('base-yaw').value) || 0,
    duration_s: parseFloat(el('base-dur').value) || 1.0,
  }, 'base_move');
});

el('btn-stop').addEventListener('click', async () => {
  await apiJson('/api/stop', {});
  setStatus('Stop requested...');
});

async function startOver() {
  const res = await apiJson('/api/session/reset', {});
  if (state.gizmoMode === 'arrange') setGizmoMode('robot');
  state.arrange.bodies = []; // the reset put every object back where its file has it
  state.bootstrap = res;
  state.nodes = res.nodes;
  state.activeNodeId = res.active_node_id;
  if (res.frame_b64) applyFrameBytes(res.frame_b64);
  syncFromObservation(res.observation, true);
  renderDAG();
  return res;
}

el('btn-reset').addEventListener('click', async () => {
  if (state.busy) return;
  if (state.nodes.length > 1 && !window.confirm('Start over? The scene resets and Program starts empty. The old steps stay saved on disk.')) return;
  try {
    const res = await startOver();
    setStatus(`New session ${res.session.session_id}`);
  } catch (err) {
    setStatus(`Reset failed: ${err.message}`);
  }
});

el('btn-observe').addEventListener('click', async () => {
  try {
    await captureSelectedCamera(el('chk-record-obs').checked);
  } catch (err) {
    setStatus(`Observe failed: ${err.message}`);
  }
});

el('obs-img').addEventListener('click', async (ev) => {
  if (!state.obsMeta) return;
  const img = el('obs-img');
  const rect = img.getBoundingClientRect();
  const u = ((ev.clientX - rect.left) / rect.width) * state.obsMeta.width;
  const v = ((ev.clientY - rect.top) / rect.height) * state.obsMeta.height;
  const planeZ = parseFloat(el('inp-plane-z').value);
  try {
    const res = await apiJson('/api/unproject', {
      camera: state.obsMeta.camera,
      u,
      v,
      plane_z: Number.isFinite(planeZ) ? planeZ : null,
    });
    if (!res.is_valid) {
      el('click-readout').textContent = 'Nothing there to aim at. Click on an object or the table.';
      el('click-readout').classList.remove('set');
      return;
    }
    state.lastClickWorld = res.world_xyz;
    clickReticle.position.set(res.world_xyz[0], res.world_xyz[1], res.world_xyz[2]);
    clickReticle.visible = true;
    el('btn-snap-click').disabled = !state.activePoseTarget;
    const where = res.hit_geom ? `on ${res.hit_geom}` : 'on the table plane';
    el('click-readout').textContent = `Picked ${res.world_xyz.map((v) => Number(v).toFixed(3)).join(', ')} m ${where}. Next: Put target here.`;
    el('click-readout').classList.add('set');
    markGoal('pick');
    refreshVisibilityHud(res.world_xyz, false);
  } catch (err) {
    setStatus(`Unproject failed: ${err.message}`);
  }
});

el('btn-snap-click').addEventListener('click', () => {
  if (!state.lastClickWorld || !state.activePoseTarget) return;
  const tgt = state.targetMarkers[state.activePoseTarget];
  const dz = parseFloat(el('inp-snap-dz').value) || 0;
  tgt.position.set(state.lastClickWorld[0], state.lastClickWorld[1], state.lastClickWorld[2] + dz);
  syncPoseInputsFromGizmo();
  schedulePreview('pose');
  scheduleCliPreview('pose');
});

el('btn-fork').addEventListener('click', async () => {
  const kind = el('sel-pert-kind').value;
  const params = {};
  for (const inp of el('pert-params').querySelectorAll('input')) {
    params[inp.dataset.key] = inp.dataset.kind === 'number' ? parseFloat(inp.value) : inp.value;
  }
  try {
    const res = await apiJson('/api/fork', { parent_node_id: state.activeNodeId, kind, params });
    state.nodes = res.nodes;
    state.activeNodeId = res.node.node_id;
    if (res.frame_b64) applyFrameBytes(res.frame_b64);
    syncFromObservation(res.observation, true);
    renderDAG();
    setStatus(`Forked precarious root ${res.node.node_id}`);
  } catch (err) {
    setStatus(`Fork failed: ${err.message}`);
  }
});

async function runExport(target) {
  if (state.arrange.bodies.some((b) => b.moved)
    && !window.confirm('Some objects were moved but not saved to the scene file, so a replay will start from the old layout. Save anyway?')) return;
  try {
    const res = await apiJson('/api/export', { target, leaf_node_id: state.activeNodeId });
    el('export-status').textContent = `Saved to ${(res.artifact_paths || []).join(', ')}`;
    el('export-status').classList.add('set');
    if (res.script_text) el('branch-cli-code').textContent = res.script_text;
    setStatus(`Saved ${target === 'oracle' ? 'oracle.sh' : 'dataset'} (${res.step_count ?? res.trajectory_steps ?? 0} steps)`);
    if (target === 'oracle') markGoal('export');
  } catch (err) {
    setStatus(`Export failed: ${err.message}`);
  }
}

el('btn-export-oracle').addEventListener('click', () => runExport('oracle'));
el('btn-export-dataset').addEventListener('click', () => runExport('dataset'));
el('btn-copy-next-cli').addEventListener('click', () => {
  navigator.clipboard.writeText(el('next-cli-code').textContent);
  setStatus('Copied next CLI command');
});
el('btn-copy-branch-cli').addEventListener('click', () => {
  navigator.clipboard.writeText(el('branch-cli-code').textContent);
  setStatus('Copied branch CLI script');
});

window.addEventListener('keydown', (ev) => {
  if (ev.target.tagName === 'INPUT' || ev.target.tagName === 'SELECT') return;
  if (state.gizmoMode === 'arrange' && (ev.key === 'w' || ev.key === 'W')) el('btn-arr-move').click();
  else if (state.gizmoMode === 'arrange' && (ev.key === 'e' || ev.key === 'E')) el('btn-arr-turn').click();
  else if (ev.key === 'w' || ev.key === 'W') el('btn-gizmo-translate').click();
  else if (ev.key === 'e' || ev.key === 'E') el('btn-gizmo-rotate').click();
  else if (ev.key === 'q' || ev.key === 'Q') gizmo.setSpace(gizmo.space === 'world' ? 'local' : 'world');
  else if (ev.key === 'Escape' && state.busy) el('btn-stop').click();
});

// ---------------------------------------------------------------------------
// Pages, Guide checklist, and launch info
// ---------------------------------------------------------------------------
const PAGE_KEY = 'homunculus-studio.page';

function showPage(name) {
  if (state.gizmoMode === 'arrange' && name !== 'setup') {
    setGizmoMode('robot');
    if (state.arrange.bodies.some((b) => b.moved)) setStatus('Object moves are not saved yet. Save them on Set up so replays start from them.');
  }
  for (const tab of document.querySelectorAll('.tab')) {
    tab.setAttribute('aria-selected', String(tab.dataset.page === name));
  }
  for (const page of document.querySelectorAll('.page')) {
    page.hidden = page.dataset.page !== name;
  }
  el('panel').scrollTop = 0;
  try { localStorage.setItem(PAGE_KEY, name); } catch { /* storage unavailable */ }
}

for (const tab of document.querySelectorAll('.tab')) {
  tab.addEventListener('click', () => showPage(tab.dataset.page));
}

function markGoal(key) {
  if (state.goalsDone.has(key)) return;
  state.goalsDone.add(key);
  document.querySelector(`#guide-checklist [data-goal="${key}"]`)?.classList.add('done');
}

for (const btn of document.querySelectorAll('[data-show]')) {
  btn.addEventListener('click', () => {
    showPage(btn.dataset.pageTo);
    const target = el(btn.dataset.show);
    if (!target) return;
    target.closest('details')?.setAttribute('open', '');
    target.scrollIntoView({ block: 'center', behavior: 'smooth' });
    target.classList.remove('flash');
    void target.offsetWidth;
    target.classList.add('flash');
  });
}

for (const btn of document.querySelectorAll('[data-copy]')) {
  btn.addEventListener('click', async () => {
    await navigator.clipboard.writeText(el(btn.dataset.copy).textContent);
    setStatus('Copied command');
  });
}

function fillLaunchInfo(launch, desc) {
  const fact = (id, text, missing = false) => {
    el(id).textContent = text;
    el(id).classList.toggle('missing', missing);
  };
  fact('setup-robot', `${desc.robot_id} (${desc.backend.kind})`);
  if (!launch || launch.kind === 'remote') {
    fact('setup-scene', launch?.target ? `Running service at ${launch.target}` : 'Running service');
    fact('setup-hooks', 'Set by the service', true);
    return;
  }
  fact('setup-scene', launch.scene || 'The rig’s own scene', !launch.scene);
  if (launch.hooks) {
    fact('setup-hooks', launch.hooks);
  } else {
    const dd = el('setup-hooks');
    dd.classList.add('missing');
    dd.replaceChildren('None. Add ', Object.assign(document.createElement('code'), { textContent: '--hooks' }), ' to grade the task.');
  }
  const who = launch.rig || `--backend ${launch.backend}`;
  const sceneCmd = `homunculus studio ${who} --scene path/to/scene.xml`;
  el('setup-cmd').textContent = sceneCmd;
  el('guide-cmd-scene').textContent = sceneCmd;
}

// ---------------------------------------------------------------------------
// Arrange scene: move objects before teaching and save them into the scene file
// ---------------------------------------------------------------------------
const arrangeHandle = new THREE.Object3D();
scene.add(arrangeHandle);
const FLASH_KEY = 'homunculus-studio.flash';
const _arrM = new THREE.Matrix4();
const _arrScale = new THREE.Vector3();
const Z_AXIS = new THREE.Vector3(0, 0, 1);

function yawOf(q) {
  return Math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z));
}

function arrangeBody() {
  return state.arrange.bodies.find((b) => b.body === state.arrange.selected) || null;
}

function rebuildArrangeMeshMap() {
  const map = new Map();
  const byGid = new Map();
  state.sceneMeta.geoms.forEach((g, i) => byGid.set(g.gid, state.geomMeshes[i]));
  for (const b of state.arrange.bodies) {
    for (const gid of b.geom_ids) {
      const mesh = byGid.get(gid);
      if (mesh) map.set(mesh, b.body);
    }
  }
  state.arrange.meshBody = map;
}

function meshesOf(bodyName) {
  return [...state.arrange.meshBody].filter(([, name]) => name === bodyName).map(([mesh]) => mesh);
}

function applyArrangeAxes() {
  gizmo.setSpace('world');
  if (state.arrange.turn) {
    gizmo.setMode('rotate');
    gizmo.showX = false; gizmo.showY = false; gizmo.showZ = true;
  } else {
    gizmo.setMode('translate');
    gizmo.showX = true; gizmo.showY = true; gizmo.showZ = el('chk-arr-lift').checked;
  }
  el('btn-arr-move').classList.toggle('active', !state.arrange.turn);
  el('btn-arr-turn').classList.toggle('active', state.arrange.turn);
}

function syncArrangeInputs() {
  const p = arrangeHandle.position;
  el('arr-x').value = p.x.toFixed(3);
  el('arr-y').value = p.y.toFixed(3);
  el('arr-z').value = p.z.toFixed(3);
  el('arr-yaw').value = (yawOf(arrangeHandle.quaternion) * 180 / Math.PI).toFixed(0);
}

function placeArrangeHandle() {
  const b = arrangeBody();
  if (!b) { gizmo.detach(); return; }
  arrangeHandle.position.set(...b.position_m);
  arrangeHandle.quaternion.set(...b.orientation_xyzw);
  arrangeHandle.updateMatrixWorld(true);
  el('arrange-body').value = b.body;
  gizmo.attach(arrangeHandle);
  applyArrangeAxes();
  syncArrangeInputs();
}

function renderArrangeState() {
  const moved = state.arrange.bodies.filter((b) => b.moved);
  el('arrange-moved').textContent = moved.length
    ? `Moved ${moved.map((b) => b.xml_name).join(', ')}. Not saved yet.`
    : 'Nothing moved yet.';
  el('btn-arr-save').disabled = moved.length === 0;
  el('btn-arr-discard').disabled = moved.length === 0;
}

function onArrangeDragChanged(dragging) {
  if (dragging) {
    const b = arrangeBody();
    if (!b) return;
    arrangeHandle.updateMatrix();
    state.arrange.drag = {
      inv: arrangeHandle.matrix.clone().invert(),
      q0: arrangeHandle.quaternion.clone(),
      yaw0: yawOf(arrangeHandle.quaternion),
      meshes: meshesOf(b.body).map((m) => ({ m, start: new THREE.Matrix4().compose(m.position, m.quaternion, m.scale) })),
    };
  } else if (state.arrange.drag) {
    state.arrange.drag = null;
    commitArrangePose();
  }
}

function onArrangeDrag() {
  const drag = state.arrange.drag;
  if (!drag) return;
  if (state.arrange.turn) {
    // Only turn about the vertical axis, whatever handle was grabbed, so objects stay upright.
    const turn = new THREE.Quaternion().setFromAxisAngle(Z_AXIS, yawOf(arrangeHandle.quaternion) - drag.yaw0);
    arrangeHandle.quaternion.copy(turn.multiply(drag.q0));
  }
  arrangeHandle.updateMatrix();
  const delta = arrangeHandle.matrix.clone().multiply(drag.inv);
  for (const { m, start } of drag.meshes) {
    _arrM.multiplyMatrices(delta, start).decompose(m.position, m.quaternion, _arrScale);
  }
  syncArrangeInputs();
}

async function commitArrangePose() {
  const b = arrangeBody();
  if (!b) return;
  const p = arrangeHandle.position;
  const q = arrangeHandle.quaternion;
  try {
    const res = await apiJson('/api/arrange/set', {
      body: b.body, position_m: [p.x, p.y, p.z], orientation_xyzw: [q.x, q.y, q.z, q.w],
    });
    state.arrange.bodies = res.bodies;
    if (res.frame_b64) applyFrameBytes(res.frame_b64);
    renderArrangeState();
    setStatus(`Moved ${b.xml_name}. Save to keep it.`);
  } catch (err) {
    setStatus(`Move failed: ${err.message}`);
    placeArrangeHandle();
  }
}

async function enterArrange() {
  if (state.busy) return;
  const steps = state.nodes.length - 1;
  if (steps > 0) {
    if (!window.confirm(`Arranging changes where the task starts, so the ${steps} recorded steps no longer fit. Start over and arrange? The old steps stay saved on disk.`)) return;
    try {
      await startOver();
    } catch (err) {
      setStatus(`Start over failed: ${err.message}`);
      return;
    }
  }
  try {
    state.arrange.bodies = (await apiJson('/api/arrange')).bodies;
  } catch (err) {
    setStatus(`Cannot list objects: ${err.message}`);
    return;
  }
  if (!state.arrange.bodies.length) {
    setStatus('This scene has no objects that can be moved.');
    return;
  }
  rebuildArrangeMeshMap();
  const sel = el('arrange-body');
  sel.innerHTML = '';
  for (const b of state.arrange.bodies) {
    const opt = document.createElement('option');
    opt.value = b.body;
    opt.textContent = b.free ? b.xml_name : `${b.xml_name} (fixed)`;
    sel.appendChild(opt);
  }
  if (!arrangeBody()) state.arrange.selected = (state.arrange.bodies.find((b) => b.free) || state.arrange.bodies[0]).body;
  setGizmoMode('arrange');
  renderArrangeState();
  setStatus('Arranging. Drag the arrows to move the object.');
}

el('btn-arrange').addEventListener('click', () => (state.gizmoMode === 'arrange' ? setGizmoMode('robot') : enterArrange()));
el('arrange-body').addEventListener('change', (ev) => {
  state.arrange.selected = ev.target.value;
  placeArrangeHandle();
});
el('btn-arr-move').addEventListener('click', () => { state.arrange.turn = false; applyArrangeAxes(); });
el('btn-arr-turn').addEventListener('click', () => { state.arrange.turn = true; applyArrangeAxes(); });
el('chk-arr-lift').addEventListener('change', applyArrangeAxes);
for (const id of ['arr-x', 'arr-y', 'arr-z', 'arr-yaw']) {
  el(id).addEventListener('change', () => {
    if (state.gizmoMode !== 'arrange') return;
    const v = (k) => parseFloat(el(k).value);
    if (![v('arr-x'), v('arr-y'), v('arr-z'), v('arr-yaw')].every(Number.isFinite)) return;
    const yaw0 = yawOf(arrangeHandle.quaternion);
    const turn = new THREE.Quaternion().setFromAxisAngle(Z_AXIS, v('arr-yaw') * Math.PI / 180 - yaw0);
    arrangeHandle.quaternion.premultiply(turn);
    arrangeHandle.position.set(v('arr-x'), v('arr-y'), v('arr-z'));
    commitArrangePose();
  });
}

el('btn-arr-save').addEventListener('click', async () => {
  const moved = state.arrange.bodies.filter((b) => b.moved);
  const files = [...new Set(moved.map((b) => b.file))];
  if (!window.confirm(`Write the new positions of ${moved.map((b) => b.xml_name).join(', ')} into ${files.join(', ')}? Studio reloads the scene and starts a new recording. A backup of the file is kept.`)) return;
  setStatus('Saving and reloading the scene...');
  try {
    const res = await apiJson('/api/arrange/save', {});
    try {
      sessionStorage.setItem(FLASH_KEY, `Saved ${res.bodies.join(', ')} into ${res.files.join(', ')}. Backup in ${res.backup_dir}`);
    } catch { /* storage unavailable */ }
    location.reload();
  } catch (err) {
    setStatus(`Save failed: ${err.message}`);
  }
});

el('btn-arr-discard').addEventListener('click', async () => {
  if (!window.confirm('Put every object back where the scene file has it?')) return;
  setStatus('Reloading the scene...');
  try {
    await apiJson('/api/arrange/discard', {});
    try { sessionStorage.setItem(FLASH_KEY, 'Object moves discarded.'); } catch { /* storage unavailable */ }
    location.reload();
  } catch (err) {
    setStatus(`Discard failed: ${err.message}`);
  }
});

// Click an object in the 3D view to pick it while arranging.
const _arrRay = new THREE.Raycaster();
let _arrDown = null;
renderer.domElement.addEventListener('pointerdown', (ev) => { _arrDown = [ev.clientX, ev.clientY]; });
renderer.domElement.addEventListener('pointerup', (ev) => {
  if (state.gizmoMode !== 'arrange' || !_arrDown || gizmo.dragging || gizmo.axis) return;
  if (Math.hypot(ev.clientX - _arrDown[0], ev.clientY - _arrDown[1]) > 4) return;
  const rect = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(((ev.clientX - rect.left) / rect.width) * 2 - 1, -((ev.clientY - rect.top) / rect.height) * 2 + 1);
  _arrRay.setFromCamera(ndc, camera);
  const hits = _arrRay.intersectObjects(state.geomMeshes.filter((m) => m.visible), false);
  for (const hit of hits) {
    const name = state.arrange.meshBody.get(hit.object);
    if (name) {
      state.arrange.selected = name;
      placeArrangeHandle();
      return;
    }
  }
});

function setupArrange(caps) {
  if (!caps.has_3d_scene || !caps.has_arrange) {
    el('arrange-hint').textContent = caps.has_3d_scene
      ? 'This environment places its objects in its own code, for example from a random seed, so they cannot be moved here. Change the placement in the environment\'s code or config.'
      : 'Arranging needs the 3D view, which this target does not provide.';
    return;
  }
  el('btn-arrange').hidden = false;
}

function autoFrameOrbitCamera() {
  const markers = Object.values(state.actualMarkers);
  const center = new THREE.Vector3(0.2, 0.0, 0.4);
  if (markers.length > 0) {
    center.set(0, 0, 0);
    for (const m of markers) center.add(m.position);
    center.divideScalar(markers.length);
  }
  const overview = (state.camerasData?.cameras || []).find(
    (c) => c.role === 'spectator' && c.world_position_m && /overview/i.test(c.name)
  );
  if (overview) {
    const [x, y, z] = overview.world_position_m;
    camera.position.set(x, y, z);
  } else if (center.z > 0.65) {
    camera.position.set(center.x - 1.9, center.y - 1.8, center.z + 1.0);
  } else {
    camera.position.set(center.x + 1.0, center.y - 1.1, center.z + 0.65);
  }
  orbit.target.copy(center);
  orbit.update();
}

async function boot() {
  let startPage = 'guide';
  try { startPage = localStorage.getItem(PAGE_KEY) || 'guide'; } catch { /* storage unavailable */ }
  showPage(document.querySelector(`.tab[data-page="${startPage}"]`) ? startPage : 'guide');
  try {
    const bootData = await apiJson('/api/bootstrap');
    state.bootstrap = bootData;
    state.nodes = bootData.nodes;
    state.activeNodeId = bootData.active_node_id;
    state.camerasData = bootData.cameras || null;
    if (state.camerasData?.cameras?.length > 0) {
      state.selectedCamera = state.camerasData.cameras[0].name;
    }

    if (bootData.capabilities.has_3d_scene) {
      await load3DScene();
    }
    setupDynamicControls(bootData.description, bootData.capabilities);
    fillLaunchInfo(bootData.launch, bootData.description);
    renderViewChips();
    setupArrange(bootData.capabilities);
    syncCameraEditorPanel();
    rebuildCameraFrustums();
    if (bootData.frame_b64) applyFrameBytes(bootData.frame_b64);
    syncFromObservation(bootData.observation, true);
    if (bootData.capabilities.has_3d_scene) autoFrameOrbitCamera();
    renderDAG();
    if (state.nodes[0]) renderTaskHud(state.nodes[0]);
    refreshVisibilityHud();
    let flash = null;
    try { flash = sessionStorage.getItem(FLASH_KEY); sessionStorage.removeItem(FLASH_KEY); } catch { /* storage unavailable */ }
    setStatus(flash || `Ready. Session ${bootData.session.session_id}`);
  } catch (err) {
    setStatus(`Boot error: ${err.message}`);
  }
}

boot();
