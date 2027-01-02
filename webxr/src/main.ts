import "./style.css";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { ARButton } from "three/examples/jsm/webxr/ARButton.js";
import { SafetyAudio } from "./audio";
import { StandaloneBrowserEngine } from "./standaloneEngine";
import type { NavFramePacket, SceneGeometry, ScenarioId, SlicePayload } from "./types";

const params = new URLSearchParams(window.location.search);
const isLocalHost =
  window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1";
const WS_URL = params.get("ws") || (isLocalHost ? `ws://${window.location.hostname}:8765/ws` : "");

// --- Three.js Scene Setup ---
const viewport = document.getElementById("viewport")!;
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.xr.enabled = true;
viewport.appendChild(renderer.domElement);

// WebXR Enter AR button
const xrSlot = document.getElementById("xr-slot")!;
const arBtn = ARButton.createButton(renderer, { optionalFeatures: ["hit-test"] });
arBtn.style.position = "static";
arBtn.style.padding = "6px 12px";
arBtn.style.borderRadius = "8px";
arBtn.style.fontSize = "12px";
arBtn.style.opacity = "0.95";
xrSlot.appendChild(arBtn);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x070c14);

const camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.5, 500);
camera.position.set(42, 26, 48);

// Secondary synchronized 6DoF camera for Dual-Surgeon Split-Screen (Assistant opposite-bed view)
const assistantCamera = new THREE.PerspectiveCamera(48, (window.innerWidth * 0.5) / window.innerHeight, 0.5, 500);
assistantCamera.position.set(-46, 24, -44);
assistantCamera.lookAt(-4, -15, 0);
let splitScreenSync = false;

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.target.set(-4, -15, 0);

// Lighting
scene.add(new THREE.AmbientLight(0xcbe2ff, 0.7));
const keyLight = new THREE.DirectionalLight(0xffffff, 1.15);
keyLight.position.set(35, 60, 45);
scene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.65);
rimLight.position.set(-45, 20, -35);
scene.add(rimLight);

// Root container in world mm (in WebXR AR mode, scaled down to physical meters)
const worldRoot = new THREE.Group();
scene.add(worldRoot);

renderer.xr.addEventListener("sessionstart", () => {
  scene.background = null;
  worldRoot.scale.setScalar(0.0025);
  worldRoot.position.set(0, -0.15, -0.45);
});
renderer.xr.addEventListener("sessionend", () => {
  scene.background = new THREE.Color(0x070c14);
  worldRoot.scale.setScalar(1);
  worldRoot.position.set(0, 0, 0);
});

// --- Skin Cutaway Portal & Depth Reference Box ---
const skinFrame = new THREE.Group();
const roiBox = new THREE.Box3Helper(
  new THREE.Box3(new THREE.Vector3(-35, -40, -35), new THREE.Vector3(35, 0, 35)),
  0x264166
);
skinFrame.add(roiBox);

// Translucent skin rim with cutaway viewing window
const skinShape = new THREE.Shape();
skinShape.moveTo(-40, -40);
skinShape.lineTo(40, -40);
skinShape.lineTo(40, 40);
skinShape.lineTo(-40, 40);
skinShape.closePath();

const hole = new THREE.Path();
hole.moveTo(-28, -26);
hole.lineTo(28, -26);
hole.lineTo(28, 26);
hole.lineTo(-28, 26);
hole.closePath();
skinShape.holes.push(hole);

const skinGeo = new THREE.ShapeGeometry(skinShape);
skinGeo.rotateX(-Math.PI / 2);
const skinMat = new THREE.MeshStandardMaterial({
  color: 0x3b6e8c,
  transparent: true,
  opacity: 0.22,
  side: THREE.DoubleSide,
});
skinFrame.add(new THREE.Mesh(skinGeo, skinMat));

const skinGrid = new THREE.GridHelper(70, 14, 0x38bdf8, 0x162944);
skinGrid.position.y = 0.05;
skinFrame.add(skinGrid);
worldRoot.add(skinFrame);

// --- Dynamic Anatomy Group ---
const anatomyGroup = new THREE.Group();
worldRoot.add(anatomyGroup);
let aberrantMesh: THREE.Mesh | null = null;
const pulsingMeshes: THREE.Mesh[] = [];
const nerveMeshes: THREE.Mesh[] = [];

// OOD Conflict Beacon
const conflictBeacon = new THREE.Mesh(
  new THREE.SphereGeometry(4.2, 24, 24),
  new THREE.MeshBasicMaterial({
    color: 0xff19b9,
    transparent: true,
    opacity: 0.42,
    wireframe: true,
  })
);
conflictBeacon.visible = false;
worldRoot.add(conflictBeacon);

// Real-time 2D-to-3D Reconstructed Doppler & Conflict Voxel Point Cloud
const voxelGeo = new THREE.BufferGeometry();
const voxelMat = new THREE.PointsMaterial({
  size: 1.85,
  vertexColors: true,
  transparent: true,
  opacity: 0.9,
});
const voxelPoints = new THREE.Points(voxelGeo, voxelMat);
worldRoot.add(voxelPoints);

function updateReconstructedVoxels(payload: {
  vessel_mm: [number, number, number][];
  conflict_mm: [number, number, number][];
}): void {
  const total = payload.vessel_mm.length + payload.conflict_mm.length;
  const positions = new Float32Array(total * 3);
  const colors = new Float32Array(total * 3);
  let ptr = 0;
  for (const [x, y, z] of payload.vessel_mm) {
    positions[ptr * 3] = x;
    positions[ptr * 3 + 1] = y;
    positions[ptr * 3 + 2] = z;
    colors[ptr * 3] = 1.0;
    colors[ptr * 3 + 1] = 0.25;
    colors[ptr * 3 + 2] = 0.32;
    ptr++;
  }
  for (const [x, y, z] of payload.conflict_mm) {
    positions[ptr * 3] = x;
    positions[ptr * 3 + 1] = y;
    positions[ptr * 3 + 2] = z;
    colors[ptr * 3] = 1.0;
    colors[ptr * 3 + 1] = 0.1;
    colors[ptr * 3 + 2] = 0.78;
    ptr++;
  }
  voxelGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  voxelGeo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  voxelGeo.computeBoundingSphere();
}

// Target C6 Bullseye Ring
const targetRing = new THREE.Mesh(
  new THREE.RingGeometry(3.2, 4.0, 32),
  new THREE.MeshBasicMaterial({ color: 0xfacc15, side: THREE.DoubleSide, transparent: true, opacity: 0.85 })
);
targetRing.position.set(0, -16, 0);
worldRoot.add(targetRing);

// --- Live 2D Ultrasound Oblique Slice in 3D ---
// Use dynamic CanvasTexture so both 96x64 simulator, 160x120 real .igs.mha, and local PNG/MP4 videos render crisply!
const usCanvas = document.getElementById("us-canvas") as HTMLCanvasElement;
const usCtx = usCanvas.getContext("2d")!;
const sliceTex = new THREE.CanvasTexture(usCanvas);
sliceTex.colorSpace = THREE.SRGBColorSpace;
sliceTex.needsUpdate = true;

const offscreen = document.createElement("canvas");
const offCtx = offscreen.getContext("2d")!;

const sliceGroup = new THREE.Group();
const slicePlane = new THREE.Mesh(
  new THREE.PlaneGeometry(60, 36),
  new THREE.MeshBasicMaterial({
    map: sliceTex,
    transparent: true,
    opacity: 0.85,
    side: THREE.DoubleSide,
    depthWrite: false,
  })
);
slicePlane.position.set(0, -18, 0);
sliceGroup.add(slicePlane);

// Ultrasound Linear Probe Housing above skin
const probeBody = new THREE.Mesh(
  new THREE.BoxGeometry(36, 9, 8),
  new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.35, metalness: 0.5 })
);
probeBody.position.set(0, 5.5, 0);
const probeFoot = new THREE.Mesh(
  new THREE.BoxGeometry(38, 2, 7),
  new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0c4a6e })
);
probeFoot.position.set(0, 1.0, 0);
sliceGroup.add(probeBody, probeFoot);
worldRoot.add(sliceGroup);

// --- 3D Puncture Needle, Lookahead Ray & Perpendicular Vessel Drop-Line ---
const needleShaftMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, metalness: 0.85, roughness: 0.2 });
const needleShaft = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.42, 1, 16), needleShaftMat);
worldRoot.add(needleShaft);

const needleTipMat = new THREE.MeshBasicMaterial({ color: 0x22c55e });
const needleTip = new THREE.Mesh(new THREE.SphereGeometry(0.95, 16, 16), needleTipMat);
worldRoot.add(needleTip);

// EKF Uncompensated Rigid Ghost Tip (shows deflection residual when needle bends in fascia)
const rigidGhostTip = new THREE.Mesh(
  new THREE.SphereGeometry(0.75, 12, 12),
  new THREE.MeshBasicMaterial({ color: 0x94a3b8, wireframe: true, transparent: true, opacity: 0.65 })
);
rigidGhostTip.visible = false;
worldRoot.add(rigidGhostTip);

// 3D Uncertainty Cone (expands when steep angle >45 deg or out-of-plane triggers 6DoF_FALLBACK)
const uncertaintyConeMat = new THREE.MeshBasicMaterial({
  color: 0x38bdf8,
  transparent: true,
  opacity: 0.22,
  side: THREE.DoubleSide,
  depthWrite: false,
});
const uncertaintyCone = new THREE.Mesh(new THREE.ConeGeometry(1.0, 5.5, 24, 1, true), uncertaintyConeMat);
worldRoot.add(uncertaintyCone);

const lookaheadGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
const lookaheadMat = new THREE.LineBasicMaterial({ color: 0x22c55e });
const lookaheadLine = new THREE.Line(lookaheadGeo, lookaheadMat);
worldRoot.add(lookaheadLine);

const dropGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
const dropMat = new THREE.LineDashedMaterial({ color: 0xf59e0b, dashSize: 1.2, gapSize: 0.8 });
const dropLine = new THREE.Line(dropGeo, dropMat);
worldRoot.add(dropLine);

function rebuildAnatomy(geom: SceneGeometry): void {
  while (anatomyGroup.children.length > 0) {
    anatomyGroup.remove(anatomyGroup.children[0]);
  }
  pulsingMeshes.length = 0;
  nerveMeshes.length = 0;
  aberrantMesh = null;

  for (const prim of geom.primitives) {
    const pts = prim.points.map(([x, y, z]) => new THREE.Vector3(x, y, z));
    const curve = new THREE.CatmullRomCurve3(pts);
    const tubeGeo = new THREE.TubeGeometry(curve, 44, prim.radius_mm, 18, false);

    let color = 0xfacc15;
    let opacity = 0.9;
    if (prim.kind === "artery") color = 0xef4444;
    else if (prim.kind === "aberrant_artery") color = 0xff2255;
    else if (prim.kind === "vein") {
      color = 0x2563eb;
      opacity = 0.78;
    } else if (prim.kind === "pleura") {
      color = 0xa855f7;
      opacity = 0.52;
    }

    const mat = new THREE.MeshStandardMaterial({
      color,
      roughness: 0.35,
      metalness: 0.12,
      transparent: opacity < 1,
      opacity,
      emissive: prim.kind === "aberrant_artery" ? 0x660022 : 0x000000,
    });
    const mesh = new THREE.Mesh(tubeGeo, mat);
    anatomyGroup.add(mesh);

    if (prim.pulsatile) pulsingMeshes.push(mesh);
    if (prim.kind === "nerve") nerveMeshes.push(mesh);
    if (prim.kind === "aberrant_artery") aberrantMesh = mesh;
  }

  targetRing.position.set(...geom.target_mm);
}

// --- Local Real Ultrasound Image / Video Import State (Direction 2) ---
let localMediaMode: "none" | "image" | "video" = "none";
let localImgEl: HTMLImageElement | null = null;
let localVideoEl: HTMLVideoElement | null = null;
const localUsHint = document.getElementById("local-us-hint")!;
const btnClearLocal = document.getElementById("btn-clear-local") as HTMLButtonElement;

function renderLocalMediaWithDoppler(): void {
  const src = localMediaMode === "video" ? localVideoEl : localImgEl;
  if (!src) return;
  if (localMediaMode === "video" && localVideoEl && localVideoEl.readyState < 2) return;

  usCtx.drawImage(src, 0, 0, usCanvas.width, usCanvas.height);
  // Real-time browser-side HSV Color Doppler detection overlay
  const imgData = usCtx.getImageData(0, 0, usCanvas.width, usCanvas.height);
  const d = imgData.data;
  let artPx = 0;
  let veinPx = 0;
  for (let i = 0; i < d.length; i += 4) {
    const r = d[i], g = d[i + 1], b = d[i + 2];
    const cmax = Math.max(r, g, b);
    const cmin = Math.min(r, g, b);
    const sat = cmax > 0 ? ((cmax - cmin) / cmax) * 255 : 0;
    if (sat >= 90 && cmax >= 70) {
      if (r >= b) {
        artPx++;
      } else {
        veinPx++;
      }
    }
  }
  const totalPx = usCanvas.width * usCanvas.height;
  const dopPct = (((artPx + veinPx) / totalPx) * 100).toFixed(1);
  localUsHint.textContent = `已加载本地真实超声 · 实时 HSV 检出彩色多普勒血流占比 ${dopPct}% (动脉 ${artPx}px / 静脉 ${veinPx}px)`;
  sliceTex.needsUpdate = true;
}

function updateSliceVisuals(sl: SlicePayload): void {
  if (localMediaMode !== "none") {
    renderLocalMediaWithDoppler();
    return;
  }
  if (offscreen.width !== sl.width || offscreen.height !== sl.height) {
    offscreen.width = sl.width;
    offscreen.height = sl.height;
  }
  const imgData = offCtx.createImageData(sl.width, sl.height);
  const bin = atob(sl.rgba_b64);
  for (let i = 0; i < bin.length; i++) {
    imgData.data[i] = bin.charCodeAt(i);
  }
  offCtx.putImageData(imgData, 0, 0);
  usCtx.clearRect(0, 0, usCanvas.width, usCanvas.height);
  usCtx.drawImage(offscreen, 0, 0, usCanvas.width, usCanvas.height);
  sliceTex.needsUpdate = true;
}

// --- UI DOM Handles ---
const connDot = document.getElementById("conn-dot")!;
const topBar = document.getElementById("top-bar")!;
const oodBadge = document.getElementById("ood-badge")!;
const oodMessage = document.getElementById("ood-message")!;
const usMonitorSec = document.getElementById("us-monitor-sec")!;
const valGated = document.getElementById("val-gated")!;

const cardDcurr = document.getElementById("card-dcurr")!;
const cardDpred = document.getElementById("card-dpred")!;
const valDcurr = document.getElementById("val-dcurr")!;
const valDpred = document.getElementById("val-dpred")!;
const valTarget = document.getElementById("val-target")!;
const valSafety = document.getElementById("val-safety")!;
const valMaha = document.getElementById("val-maha")!;
const valEntropy = document.getElementById("val-entropy")!;
const valConflict = document.getElementById("val-conflict")!;
const valLatency = document.getElementById("val-latency")!;
const valEkfMode = document.getElementById("val-ekf-mode")!;
const valEkfBend = document.getElementById("val-ekf-bend")!;

const audio = new SafetyAudio();
const btnAudio = document.getElementById("btn-audio")!;
btnAudio.addEventListener("click", () => {
  const on = audio.toggle();
  btnAudio.textContent = on ? "🔊 空间预警音: 开" : "🔇 空间预警音: 关";
  btnAudio.classList.toggle("active", on);
});

function updateHUDAnd3D(pkt: NavFramePacket): void {
  // 1. Probe & oblique slice transform
  sliceGroup.position.set(0, 0, pkt.probe.z_mm);
  sliceGroup.rotation.x = THREE.MathUtils.degToRad(pkt.probe.tilt_deg);

  // 2. Needle geometry & safety coloring
  const entry = new THREE.Vector3(...pkt.needle.entry_mm);
  const tip = new THREE.Vector3(...pkt.needle.tip_mm);
  const dir = new THREE.Vector3(...pkt.needle.dir_vec).normalize();
  const shaftTail = entry.clone().addScaledVector(dir, -16);
  const shaftLen = shaftTail.distanceTo(tip);
  needleShaft.scale.set(1, Math.max(shaftLen, 0.5), 1);
  needleShaft.position.copy(shaftTail).add(tip).multiplyScalar(0.5);
  needleShaft.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
  needleTip.position.copy(tip);

  const safetyColor =
    pkt.needle.safety_level === "DANGER"
      ? 0xef4444
      : pkt.needle.safety_level === "WARN"
        ? 0xf59e0b
        : 0x22c55e;
  needleTipMat.color.setHex(safetyColor);
  lookaheadMat.color.setHex(safetyColor);

  // Hide recommended lookahead ray during OOD_LOCKOUT (Fail-Safe rule)
  lookaheadLine.visible = pkt.ood_state.mode !== "OOD_LOCKOUT";
  const lookEnd = tip.clone().addScaledVector(dir, 8.0);
  lookaheadGeo.setFromPoints([tip, lookEnd]);

  // Perpendicular drop line from tip to nearest vessel
  const nearest = new THREE.Vector3(...pkt.needle.nearest_vessel_mm);
  dropGeo.setFromPoints([tip, nearest]);
  dropLine.computeLineDistances();

  // EKF Deflection Ghost & Steep-Angle Uncertainty Cone
  const bendMm = pkt.needle.deflection_mm ?? 0;
  const uncR = pkt.needle.uncertainty_radius_mm ?? 0.5;
  const snr = pkt.needle.echo_snr ?? 0.95;
  const tMode = pkt.needle.tracking_mode ?? "IMAGE+6DoF";

  if (pkt.needle.rigid_tip_mm && bendMm > 0.2) {
    rigidGhostTip.visible = true;
    rigidGhostTip.position.set(...pkt.needle.rigid_tip_mm);
  } else {
    rigidGhostTip.visible = false;
  }

  uncertaintyCone.visible = pkt.needle.insertion_mm > 1.0;
  uncertaintyCone.position.copy(tip).addScaledVector(dir, 2.2);
  uncertaintyCone.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), dir);
  uncertaintyCone.scale.set(uncR, 1.0, uncR);
  uncertaintyConeMat.color.setHex(tMode === "6DoF_FALLBACK" ? 0xf59e0b : 0x38bdf8);
  uncertaintyConeMat.opacity = tMode === "6DoF_FALLBACK" ? 0.34 : 0.16;

  valEkfMode.textContent = `${snr.toFixed(2)} · ${tMode}`;
  valEkfMode.style.color = tMode === "6DoF_FALLBACK" ? "#fbbf24" : "#4ade80";
  valEkfBend.textContent = `${bendMm.toFixed(2)} mm / ±${uncR.toFixed(2)} mm`;

  // 3. Aberrant vessel visibility: Pure AI misses it, Hard Veto exposes it!
  if (aberrantMesh) {
    const mat = aberrantMesh.material as THREE.MeshStandardMaterial;
    if (pkt.hard_veto_enabled) {
      aberrantMesh.visible = true;
      mat.opacity = 0.96;
      mat.wireframe = false;
    } else {
      // Faint ghost so user understands the hidden clinical hazard pure AI missed
      aberrantMesh.visible = true;
      mat.opacity = 0.16;
      mat.wireframe = true;
    }
  }

  // 4. OOD State Machine visual feedback
  topBar.classList.remove("mode-normal", "mode-caution", "mode-lockout");
  oodBadge.classList.remove("caution", "lockout");
  usMonitorSec.classList.remove("highlight");

  if (pkt.ood_state.mode === "OOD_LOCKOUT") {
    topBar.classList.add("mode-lockout");
    oodBadge.classList.add("lockout");
    usMonitorSec.classList.add("highlight");
  } else if (pkt.ood_state.mode === "CAUTION_REVIEW") {
    topBar.classList.add("mode-caution");
    oodBadge.classList.add("caution");
  } else {
    topBar.classList.add("mode-normal");
  }
  oodBadge.textContent = pkt.ood_state.mode;
  oodMessage.textContent = pkt.ood_state.message;

  // Nerve wireframe downgrade under CAUTION_REVIEW
  for (const nm of nerveMeshes) {
    const mat = nm.material as THREE.MeshStandardMaterial;
    mat.wireframe = pkt.ood_state.mode === "CAUTION_REVIEW";
  }

  if (pkt.ood_state.conflict_center_mm && pkt.ood_state.mode !== "NORMAL") {
    conflictBeacon.visible = true;
    conflictBeacon.position.set(...pkt.ood_state.conflict_center_mm);
  } else {
    conflictBeacon.visible = false;
  }

  // 5. Telemetry readouts
  valDcurr.textContent = `${pkt.needle.d_curr_mm.toFixed(1)} mm`;
  valDpred.textContent = `${pkt.needle.d_pred_mm.toFixed(1)} mm`;
  valTarget.textContent = `${pkt.needle.target_dist_mm.toFixed(1)} mm`;
  valSafety.textContent = pkt.needle.safety_level;

  cardDcurr.className = `metric-card ${pkt.needle.d_curr_mm < 1.5 ? "danger" : pkt.needle.d_curr_mm < 3.0 ? "warn" : ""}`;
  cardDpred.className = `metric-card ${pkt.needle.d_pred_mm < 1.5 ? "danger" : pkt.needle.d_pred_mm < 3.0 ? "warn" : ""}`;

  valGated.textContent = pkt.probe.motion_gated ? "运动门控已拦截" : "多普勒稳定";
  valGated.classList.toggle("gated", pkt.probe.motion_gated);

  valMaha.textContent = pkt.ood_state.mahalanobis_sq.toFixed(2);
  valEntropy.textContent = pkt.ood_state.ai_entropy.toFixed(3);
  valConflict.textContent = `${pkt.ood_state.conflict_voxels} vox`;
  valLatency.textContent = `${pkt.metrics.edge_latency_ms.toFixed(1)} ms / ${pkt.metrics.tre_budget_mm} mm`;

  audio.tick(pkt.needle.safety_level, pkt.ood_state.mode);
}

// --- Transport: Auto-select Edge WebSocket (local/custom) or Pure-Browser Standalone Engine (GitHub Pages) ---
let ws: WebSocket | null = null;
let useStandalone = !WS_URL;
const standalone = new StandaloneBrowserEngine();
let standaloneTimer: number | null = null;
let standaloneTick = 0;

function startStandaloneLoop(): void {
  if (standaloneTimer !== null) return;
  useStandalone = true;
  connDot.classList.add("online");
  rebuildAnatomy(standalone.getSceneGeometry());
  updateReconstructedVoxels(standalone.getVoxels());
  standaloneTimer = window.setInterval(() => {
    const { packet, slice } = standalone.step();
    updateHUDAnd3D(packet);
    updateSliceVisuals(slice);
    if (standaloneTick % 8 === 0) {
      updateReconstructedVoxels(standalone.getVoxels());
    }
    standaloneTick++;
  }, 55);
}

function sendCmd(payload: Record<string, unknown>): void {
  if (!useStandalone && ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
    return;
  }
  const cmd = payload.cmd as string;
  if (cmd === "set_scenario") {
    rebuildAnatomy(standalone.setScenario(payload.scenario as ScenarioId));
    updateReconstructedVoxels(standalone.getVoxels());
  } else if (cmd === "set_source") {
    const src = payload.source as "real_mha_nwire" | "real_mha_fcal";
    oodMessage.textContent = "正在加载云端 PlusLibData 真实 6DoF 超声序列...";
    void standalone.setRealMhaSource(src).then(({ scene, voxels }) => {
      rebuildAnatomy(scene);
      updateReconstructedVoxels(voxels);
    });
  } else if (cmd === "set_hard_veto") {
    standalone.setHardVeto(Boolean(payload.enabled));
  } else if (cmd === "set_ekf_comp") {
    standalone.setEkfComp(Boolean(payload.enabled));
  } else if (cmd === "set_unc_map") {
    standalone.setUncertaintyHeatmap(Boolean(payload.enabled));
  } else if (cmd === "set_probe") {
    standalone.setProbe(Number(payload.z_mm), Number(payload.tilt_deg));
  } else if (cmd === "set_needle") {
    standalone.setNeedle(
      payload.insertion_mm as number | undefined,
      payload.angle_deg as number | undefined,
      payload.yaw_deg as number | undefined
    );
  } else if (cmd === "trigger_flash") {
    standalone.triggerFlash();
  } else if (cmd === "reset_scan") {
    standalone.resetScan();
    updateReconstructedVoxels(standalone.getVoxels());
  }
}

function initTransport(): void {
  if (!WS_URL) {
    startStandaloneLoop();
    return;
  }
  let opened = false;
  const fallbackTimer = window.setTimeout(() => {
    if (!opened) {
      ws?.close();
      startStandaloneLoop();
    }
  }, 800);

  ws = new WebSocket(WS_URL);
  ws.onopen = () => {
    opened = true;
    window.clearTimeout(fallbackTimer);
    useStandalone = false;
    connDot.classList.add("online");
  };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data as string);
    if (msg.type === "scene") {
      rebuildAnatomy(msg.payload as SceneGeometry);
    } else if (msg.type === "frame") {
      updateHUDAnd3D(msg.packet as NavFramePacket);
      updateSliceVisuals(msg.slice as SlicePayload);
    } else if (msg.type === "voxels") {
      updateReconstructedVoxels(msg.payload);
    }
  };
  ws.onerror = () => {
    if (!opened) startStandaloneLoop();
  };
  ws.onclose = () => {
    if (!opened) {
      startStandaloneLoop();
    } else {
      connDot.classList.remove("online");
      oodMessage.textContent = "边缘服务连接断开，已自动切换为纯浏览器引擎模式。";
      startStandaloneLoop();
    }
  };
}
initTransport();

// --- Interactive Controls ---
document.querySelectorAll<HTMLButtonElement>(".seg-btn[data-scenario]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const scenario = btn.dataset.scenario as ScenarioId;
    sendCmd({ cmd: "set_scenario", scenario });
  });
});

// Real PlusLibData tracked .igs.mha playback triggers
const btnMhaNwire = document.getElementById("btn-mha-nwire")!;
const btnMhaFcal = document.getElementById("btn-mha-fcal")!;
btnMhaNwire.addEventListener("click", () => {
  document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
  btnMhaNwire.classList.add("active");
  localMediaMode = "none";
  btnClearLocal.style.display = "none";
  sendCmd({ cmd: "set_source", source: "real_mha_nwire" });
});
btnMhaFcal.addEventListener("click", () => {
  document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
  btnMhaFcal.classList.add("active");
  localMediaMode = "none";
  btnClearLocal.style.display = "none";
  sendCmd({ cmd: "set_source", source: "real_mha_fcal" });
});

// Local real ultrasound PNG/JPG/MP4 upload handler
const inpLocalUs = document.getElementById("inp-local-us") as HTMLInputElement;
inpLocalUs.addEventListener("change", () => {
  const file = inpLocalUs.files?.[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  if (file.type.startsWith("video/")) {
    const vid = document.createElement("video");
    vid.src = url;
    vid.loop = true;
    vid.muted = true;
    vid.playsInline = true;
    void vid.play();
    localVideoEl = vid;
    localImgEl = null;
    localMediaMode = "video";
  } else {
    const img = new Image();
    img.onload = () => {
      localImgEl = img;
      localVideoEl = null;
      localMediaMode = "image";
      renderLocalMediaWithDoppler();
    };
    img.src = url;
  }
  btnClearLocal.style.display = "inline-block";
});

btnClearLocal.addEventListener("click", () => {
  localMediaMode = "none";
  if (localVideoEl) {
    localVideoEl.pause();
    localVideoEl = null;
  }
  localImgEl = null;
  inpLocalUs.value = "";
  btnClearLocal.style.display = "none";
  localUsHint.textContent = "支持任意真实临床 PNG/JPG/MP4，浏览器端实时剥离 HSV 彩色多普勒并投影至 3D 切面。";
});

const chkHardVeto = document.getElementById("chk-hard-veto") as HTMLInputElement;
const vetoHint = document.getElementById("veto-hint")!;
chkHardVeto.addEventListener("change", () => {
  const on = chkHardVeto.checked;
  sendCmd({ cmd: "set_hard_veto", enabled: on });
  vetoHint.textContent = on
    ? "开启：物理血流强制覆写 VESSEL_NO_GO，主动拦截 OOD 变异。"
    : "关闭（纯统计 AI 对比模式）：模拟传统 AI 漏检罕见穿行血管的高危场景！";
});

document.getElementById("btn-flash")!.addEventListener("click", () => {
  sendCmd({ cmd: "trigger_flash" });
});

const chkVoxels = document.getElementById("chk-voxels") as HTMLInputElement;
chkVoxels.addEventListener("change", () => {
  voxelPoints.visible = chkVoxels.checked;
});

document.getElementById("btn-reset-scan")!.addEventListener("click", () => {
  sendCmd({ cmd: "reset_scan" });
});

const rngProbeZ = document.getElementById("rng-probe-z") as HTMLInputElement;
const rngProbeTilt = document.getElementById("rng-probe-tilt") as HTMLInputElement;
const valProbeZ = document.getElementById("val-probe-z")!;
const valProbeTilt = document.getElementById("val-probe-tilt")!;
const emitProbe = () => {
  const z = parseFloat(rngProbeZ.value);
  const t = parseFloat(rngProbeTilt.value);
  valProbeZ.textContent = `${z.toFixed(1)} mm`;
  valProbeTilt.textContent = `${t.toFixed(1)}°`;
  sendCmd({ cmd: "set_probe", z_mm: z, tilt_deg: t });
};
rngProbeZ.addEventListener("input", emitProbe);
rngProbeTilt.addEventListener("input", emitProbe);

const rngNeedleIns = document.getElementById("rng-needle-ins") as HTMLInputElement;
const rngNeedleAng = document.getElementById("rng-needle-ang") as HTMLInputElement;
const rngNeedleYaw = document.getElementById("rng-needle-yaw") as HTMLInputElement;
const valNeedleIns = document.getElementById("val-needle-ins")!;
const valNeedleAng = document.getElementById("val-needle-ang")!;
const valNeedleYaw = document.getElementById("val-needle-yaw")!;
const emitNeedle = () => {
  const ins = parseFloat(rngNeedleIns.value);
  const ang = parseFloat(rngNeedleAng.value);
  const yaw = parseFloat(rngNeedleYaw.value);
  valNeedleIns.textContent = `${ins.toFixed(1)} mm`;
  valNeedleAng.textContent = `${ang.toFixed(1)}°`;
  valNeedleYaw.textContent = `${yaw.toFixed(1)}°`;
  sendCmd({ cmd: "set_needle", insertion_mm: ins, angle_deg: ang, yaw_deg: yaw });
};
rngNeedleIns.addEventListener("input", emitNeedle);
rngNeedleAng.addEventListener("input", emitNeedle);
rngNeedleYaw.addEventListener("input", emitNeedle);

const chkEkfComp = document.getElementById("chk-ekf-comp") as HTMLInputElement;
chkEkfComp.addEventListener("change", () => {
  sendCmd({ cmd: "set_ekf_comp", enabled: chkEkfComp.checked });
});

const chkUncMap = document.getElementById("chk-unc-map") as HTMLInputElement;
chkUncMap.addEventListener("change", () => {
  sendCmd({ cmd: "set_unc_map", enabled: chkUncMap.checked });
});

// Dual-Surgeon 6DoF Split-Screen Sync Toggle
const btnSplitSync = document.getElementById("btn-split-sync")!;
const splitOverlay = document.getElementById("split-overlay")!;
btnSplitSync.addEventListener("click", () => {
  splitScreenSync = !splitScreenSync;
  btnSplitSync.classList.toggle("active", splitScreenSync);
  splitOverlay.classList.toggle("hidden", !splitScreenSync);
  if (!splitScreenSync) {
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, window.innerWidth, window.innerHeight);
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
  }
});

// Multi-perspective 6DoF camera presets
const CAM_PRESETS: Record<string, { pos: [number, number, number]; target: [number, number, number] }> = {
  operator: { pos: [42, 26, 48], target: [-4, -15, 0] },
  assistant: { pos: [-46, 24, -44], target: [-4, -15, 0] },
  inplane: { pos: [2, -14, 62], target: [-4, -16, 0] },
  top: { pos: [-4, 66, 0.1], target: [-4, -16, 0] },
};

document.querySelectorAll<HTMLButtonElement>(".cam-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".cam-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const preset = CAM_PRESETS[btn.dataset.cam!];
    if (preset) {
      camera.position.set(...preset.pos);
      controls.target.set(...preset.target);
      controls.update();
    }
  });
});

// --- Render Loop ---
window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

renderer.setAnimationLoop((timeMs) => {
  const t = timeMs * 0.001;
  // Subtle physiological arterial pulsation
  const pulse = 1.0 + 0.045 * Math.sin(t * 2.0 * Math.PI * 1.15);
  for (const m of pulsingMeshes) {
    m.scale.set(pulse, pulse, 1.0);
  }
  if (conflictBeacon.visible) {
    const s = 1.0 + 0.22 * Math.sin(t * 8.0);
    conflictBeacon.scale.setScalar(s);
    conflictBeacon.rotation.y = t * 1.6;
  }
  targetRing.lookAt(camera.position);
  controls.update();

  if (splitScreenSync && !renderer.xr.isPresenting) {
    const w = window.innerWidth;
    const h = window.innerHeight;
    const halfW = Math.floor(w / 2);

    renderer.setScissorTest(true);

    // Left viewport: Operator 6DoF view
    camera.aspect = halfW / h;
    camera.updateProjectionMatrix();
    renderer.setViewport(0, 0, halfW, h);
    renderer.setScissor(0, 0, halfW, h);
    renderer.render(scene, camera);

    // Right viewport: Synchronized Opposite-Side Assistant 6DoF view
    assistantCamera.aspect = (w - halfW) / h;
    assistantCamera.updateProjectionMatrix();
    assistantCamera.lookAt(controls.target);
    renderer.setViewport(halfW, 0, w - halfW, h);
    renderer.setScissor(halfW, 0, w - halfW, h);
    renderer.render(scene, assistantCamera);

    renderer.setScissorTest(false);
  } else {
    renderer.render(scene, camera);
  }
});
