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
  obsMeta: null,
  lastClickWorld: null,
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
renderer.toneMappingExposure = 1.1;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0f17);

const camera = new THREE.PerspectiveCamera(45, 16 / 9, 0.02, 100);
camera.up.set(0, 0, 1);
camera.position.set(1.2, -1.2, 0.95);

const orbit = new OrbitControls(camera, renderer.domElement);
orbit.enableDamping = true;
orbit.dampingFactor = 0.08;
orbit.target.set(0.25, 0.0, 0.25);

scene.add(new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.95));
const dirLight = new THREE.DirectionalLight(0xffffff, 1.8);
dirLight.position.set(2.5, -2.5, 4.5);
dirLight.castShadow = true;
dirLight.shadow.mapSize.set(2048, 2048);
scene.add(dirLight);
const fillLight = new THREE.DirectionalLight(0xbae6fd, 0.65);
fillLight.position.set(-2.0, 2.5, 2.5);
scene.add(fillLight);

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

const gizmo = new TransformControls(camera, renderer.domElement);
gizmo.setSize(0.7);
scene.add(gizmo.getHelper());
gizmo.addEventListener('dragging-changed', (ev) => {
  orbit.enabled = !ev.value;
});
gizmo.addEventListener('objectChange', () => {
  syncPoseInputsFromGizmo();
  schedulePreview('pose');
  scheduleCliPreview('pose');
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
  } else {
    geom = new THREE.BoxGeometry(0.02, 0.02, 0.02);
  }

  let mat;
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
      opts.emissiveIntensity = mSpec.emission;
    }
    if (mSpec && mSpec.texture_url) {
      const tex = texLoader.load(mSpec.texture_url);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      if (mSpec.texrepeat && mSpec.texrepeat.length === 2) {
        tex.repeat.set(mSpec.texrepeat[0] || 1, mSpec.texrepeat[1] || 1);
      }
      opts.map = tex;
    }
    mat = new THREE.MeshStandardMaterial(opts);
    state.allMaterials.push(mat);
  }

  const mesh = new THREE.Mesh(geom, mat);
  mesh.castShadow = !g.is_collider && g.gtype !== 0;
  mesh.receiveShadow = !g.is_collider;
  mesh.visible = !g.is_collider;
  scene.add(mesh);
  return mesh;
}

async function load3DScene() {
  const [meta, binResp] = await Promise.all([apiJson('/api/scene'), fetch('/api/meshes.bin')]);
  const meshesBin = await binResp.arrayBuffer();
  state.sceneMeta = meta;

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
    const opt = document.createElement('option');
    opt.value = String(c.id);
    opt.textContent = c.name;
    sel.appendChild(opt);
  }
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
  const viewCam = el('sel-view-cam').value;
  if (viewCam !== '__orbit__') applyCameraPreset(parseInt(viewCam, 10));
}

function applyCameraPreset(camIdx) {
  if (!state.lastCams || !state.sceneMeta) return;
  const camSpec = state.sceneMeta.cameras[camIdx];
  if (!camSpec) return;
  const o = camIdx * 12;
  const cx = state.lastCams[o], cy = state.lastCams[o + 1], cz = state.lastCams[o + 2];
  // MuJoCo camera looks along -Z column of cam_xmat (cols 2,5,8), up is +Y column (cols 1,4,7).
  const look = new THREE.Vector3(-state.lastCams[o + 5], -state.lastCams[o + 8], -state.lastCams[o + 11]);
  const up = new THREE.Vector3(state.lastCams[o + 4], state.lastCams[o + 7], state.lastCams[o + 10]);
  camera.fov = camSpec.fovy || 45;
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

  // 6. Cameras
  const cams = (desc.sensors || []).filter((s) => s.kind === 'camera');
  if (cams.length > 0) {
    el('sec-cameras').hidden = false;
    const sel = el('sel-obs-cam');
    sel.innerHTML = '';
    for (const c of cams) sel.add(new Option(c.id, c.id));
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

  if (state.bootstrap.capabilities.has_3d_scene && state.targetMarkers[targetName]) {
    gizmo.attach(state.targetMarkers[targetName]);
  }
  syncPoseInputsFromGizmo();
  scheduleCliPreview('pose');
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
      const badge = el('ik-badge');
      if (res.preview.reachable) {
        badge.className = 'pill ok';
        badge.textContent = res.preview.position_error_m != null
          ? `IK ${(res.preview.position_error_m * 1000).toFixed(1)}mm`
          : 'FK ok';
      } else {
        badge.className = 'pill warn';
        badge.textContent = res.preview.detail || 'unreachable';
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
  setStatus(`Executing ${action.profile}...`);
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
          syncFromObservation({ execution_time_s: ev.sim_time_s, samples: ev.samples }, false);
        } else if (ev.type === 'done') {
          if (ev.frame_b64) applyFrameBytes(ev.frame_b64);
          state.nodes.push(ev.node);
          state.activeNodeId = ev.node.node_id;
          syncFromObservation({ execution_time_s: ev.node.sim_time_s, samples: ev.node.samples }, true);
          renderDAG();
          renderTaskHud(ev.node);
          const gState = ev.goal ? ev.goal.state : 'done';
          setStatus(`Committed ${ev.node.node_id}: ${gState}`);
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
  }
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

function renderDAG() {
  const list = el('dag-list');
  list.innerHTML = '';
  el('dag-count').textContent = `${state.nodes.length} node${state.nodes.length === 1 ? '' : 's'}`;

  const children = {};
  for (const n of state.nodes) {
    const p = n.parent_id || '__root__';
    (children[p] = children[p] || []).push(n);
  }

  function walk(parentId, depth) {
    for (const n of children[parentId] || []) {
      const div = document.createElement('div');
      div.className = 'dag-item' + (n.node_id === state.activeNodeId ? ' active' : '');
      div.style.marginLeft = `${Math.min(depth, 8) * 12}px`;
      const badgeCls = n.is_precarious_root ? 'warn' : n.is_playable ? 'ok' : 'err';
      const cliText = n.edge && n.edge.cli_display ? n.edge.cli_display : (n.parent_id ? n.edge?.kind || '' : 'initial state');
      div.innerHTML = `
        <div class="dag-top">
          <span><strong>${n.node_id}</strong> ${n.label}</span>
          <span class="pill ${badgeCls}">t=${Number(n.sim_time_s || 0).toFixed(2)}s</span>
        </div>
        <div class="dag-cli">${cliText}</div>
      `;
      div.addEventListener('click', () => restoreNode(n.node_id));
      list.appendChild(div);
      walk(n.node_id, depth + 1);
    }
  }
  walk('__root__', 0);

  const chain = traceBranch(state.activeNodeId).slice(1);
  if (chain.length === 0) {
    el('branch-cli-code').textContent = '# Execute steps to build an oracle...';
  } else {
    el('branch-cli-code').textContent = chain
      .map((n, i) => `# [${i + 1} | ${n.node_id}] ${n.label}\n${n.edge?.cli_display || '# (non-playable step)'}`)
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
    setStatus(`Restored checkpoint ${nodeId}`);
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
el('sel-view-cam').addEventListener('change', (ev) => {
  if (ev.target.value === '__orbit__') {
    camera.up.set(0, 0, 1);
    camera.fov = 45;
    camera.updateProjectionMatrix();
  } else {
    applyCameraPreset(parseInt(ev.target.value, 10));
  }
});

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

el('btn-reset').addEventListener('click', async () => {
  if (state.busy) return;
  try {
    const res = await apiJson('/api/session/reset', {});
    state.bootstrap = res;
    state.nodes = res.nodes;
    state.activeNodeId = res.active_node_id;
    if (res.frame_b64) applyFrameBytes(res.frame_b64);
    syncFromObservation(res.observation, true);
    renderDAG();
    setStatus(`New session ${res.session.session_id}`);
  } catch (err) {
    setStatus(`Reset failed: ${err.message}`);
  }
});

el('btn-observe').addEventListener('click', async () => {
  const cam = el('sel-obs-cam').value;
  if (!cam) return;
  try {
    const res = await apiJson('/api/observe', { camera: cam, record_step: el('chk-record-obs').checked });
    state.obsMeta = res;
    const img = el('obs-img');
    img.src = `data:${res.media_type};base64,${res.rgb_b64}`;
    img.hidden = false;
    el('obs-placeholder').hidden = true;
    if (res.node) {
      state.nodes.push(res.node);
      state.activeNodeId = res.node.node_id;
      renderDAG();
    }
    setStatus(`Captured ${cam} (${res.width}x${res.height})`);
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
      el('click-readout').textContent = 'No surface intersection at clicked pixel';
      return;
    }
    state.lastClickWorld = res.world_xyz;
    clickReticle.position.set(res.world_xyz[0], res.world_xyz[1], res.world_xyz[2]);
    clickReticle.visible = true;
    el('btn-snap-click').disabled = !state.activePoseTarget;
    const geomInfo = res.hit_geom ? ` (${res.hit_geom})` : '';
    el('click-readout').textContent = `[${res.world_xyz.join(', ')}] via ${res.method}${geomInfo}`;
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
  try {
    const res = await apiJson('/api/export', { target, leaf_node_id: state.activeNodeId });
    el('export-status').textContent = `Saved: ${(res.artifact_paths || []).join(' , ')}`;
    if (res.script_text) el('branch-cli-code').textContent = res.script_text;
    setStatus(`Exported ${target} (${res.step_count ?? res.trajectory_steps ?? 0} steps)`);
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
  if (ev.key === 'w' || ev.key === 'W') el('btn-gizmo-translate').click();
  else if (ev.key === 'e' || ev.key === 'E') el('btn-gizmo-rotate').click();
  else if (ev.key === 'q' || ev.key === 'Q') gizmo.setSpace(gizmo.space === 'world' ? 'local' : 'world');
  else if (ev.key === 'Escape' && state.busy) el('btn-stop').click();
});

async function boot() {
  try {
    const bootData = await apiJson('/api/bootstrap');
    state.bootstrap = bootData;
    state.nodes = bootData.nodes;
    state.activeNodeId = bootData.active_node_id;

    if (bootData.capabilities.has_3d_scene) {
      await load3DScene();
    }
    setupDynamicControls(bootData.description, bootData.capabilities);
    if (bootData.frame_b64) applyFrameBytes(bootData.frame_b64);
    syncFromObservation(bootData.observation, true);
    renderDAG();
    if (state.nodes[0]) renderTaskHud(state.nodes[0]);
    setStatus(`Connected: ${bootData.session.session_id}`);
  } catch (err) {
    setStatus(`Boot error: ${err.message}`);
  }
}

boot();
