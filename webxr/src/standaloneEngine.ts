import type {
  NavFramePacket,
  OodMode,
  SafetyLevel,
  SceneGeometry,
  ScenarioId,
  SlicePayload,
  TubePrimitive,
} from "./types";

interface RealMhaBundle {
  file: string;
  total_frames: number;
  width: number;
  height: number;
  frames: { index: number; z_mm: number; tilt_deg: number; gray_b64: string }[];
  echo_cloud: { vessel_mm: [number, number, number][]; conflict_mm: [number, number, number][] };
}

type Vec3 = [number, number, number];

function makeStraightTube(x: number, y: number, waveX = 0, n = 25): Vec3[] {
  const pts: Vec3[] = [];
  for (let i = 0; i < n; i++) {
    const z = -30 + (60 * i) / (n - 1);
    pts.push([Number((x + waveX * Math.sin(z * 0.08)).toFixed(2)), y, Number(z.toFixed(2))]);
  }
  return pts;
}

function makePiercingArtery(cx = 0, cy = -16, spanX = 13, spanZ = 20, n = 29): Vec3[] {
  const pts: Vec3[] = [];
  for (let i = 0; i < n; i++) {
    const t = -1 + (2 * i) / (n - 1);
    pts.push([
      Number((cx + spanX * t).toFixed(2)),
      Number((cy - 2.2 * Math.sin(t * Math.PI * 0.5)).toFixed(2)),
      Number((spanZ * t).toFixed(2)),
    ]);
  }
  return pts;
}

function distPointToPolyline(p: Vec3, pts: Vec3[]): { dist: number; nearest: Vec3 } {
  let bestD2 = Infinity;
  let bestPt: Vec3 = pts[0];
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    const abx = b[0] - a[0];
    const aby = b[1] - a[1];
    const abz = b[2] - a[2];
    const ab2 = abx * abx + aby * aby + abz * abz + 1e-8;
    const t = Math.max(
      0,
      Math.min(1, ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby + (p[2] - a[2]) * abz) / ab2)
    );
    const qx = a[0] + t * abx;
    const qy = a[1] + t * aby;
    const qz = a[2] + t * abz;
    const dx = p[0] - qx;
    const dy = p[1] - qy;
    const dz = p[2] - qz;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < bestD2) {
      bestD2 = d2;
      bestPt = [qx, qy, qz];
    }
  }
  return { dist: Math.sqrt(bestD2), nearest: bestPt };
}

function uint8ToBase64(bytes: Uint8Array): string {
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

/**
 * Pure-browser zero-backend engine for GitHub Pages static deployment.
 * Mirrors the Edge Python engine's 5 clinical scenarios, Color Doppler Hard Veto,
 * Topological OOD state machine, 3D SDF needle proximity alerts, and real PlusLibData playback.
 */
export class StandaloneBrowserEngine {
  private scenario: ScenarioId = "normal";
  private source: "simulator" | "real_mha_nwire" | "real_mha_fcal" = "simulator";
  private hardVeto = true;
  private primitives: TubePrimitive[] = [];
  private targetMm: Vec3 = [0, -16, 0];

  private probeZ = 0;
  private probeTilt = 0;
  private prevProbeZ = 0;
  private prevTs = performance.now();

  private needleEntry: Vec3 = [22, 0, 0];
  private needleIns = 12;
  private needleAng = 36;
  private needleYaw = 0;
  private ekfCompEnabled = true;
  private uncertaintyHeatmap = false;

  private flashUntil = 0;
  private scannedZs = new Set<number>([-8, -4, 0, 4, 8]);
  private speckle: Float32Array;
  private mhaCache = new Map<string, RealMhaBundle>();
  private mhaFrameIdx = 0;

  constructor() {
    // Deterministic B-mode speckle for 96x64 slice
    this.speckle = new Float32Array(96 * 64);
    let seed = 42;
    for (let i = 0; i < this.speckle.length; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      this.speckle[i] = (seed / 0xffffffff - 0.5) * 2.0;
    }
    this.setScenario("normal");
  }

  setScenario(scen: ScenarioId): SceneGeometry {
    this.source = "simulator";
    this.scenario = scen;
    this.scannedZs = new Set<number>([-8, -4, 0, 4, 8]);

    if (scen === "femoral_vessel_piercing") {
      this.targetMm = [10, -14.5, 0];
      this.primitives = [
        { id: "carotid_artery", kind: "artery", label: "股动脉", radius_mm: 4.2, pulsatile: true, ai_visible: true, points: makeStraightTube(-6, -15.5, 0.3) },
        { id: "jugular_vein", kind: "vein", label: "股静脉", radius_mm: 4.8, pulsatile: false, ai_visible: true, points: makeStraightTube(-17.5, -16.5, -0.3) },
        { id: "femoral_nerve", kind: "nerve", label: "股神经干", radius_mm: 3.1, pulsatile: false, ai_visible: true, points: makeStraightTube(10, -14.5, 0.4) },
        { id: "aberrant_piercing_artery", kind: "aberrant_artery", label: "旋股外侧动脉穿支", radius_mm: 1.5, pulsatile: true, ai_visible: false, points: makePiercingArtery(10, -14.5, 14, 18) },
      ];
    } else if (scen === "supraclavicular_pleura") {
      this.targetMm = [2, -18, 0];
      this.primitives = [
        { id: "carotid_artery", kind: "artery", label: "锁骨下动脉", radius_mm: 4.4, pulsatile: true, ai_visible: true, points: makeStraightTube(-7.5, -17.5, 0.3) },
        { id: "plexus_sup", kind: "nerve", label: "臂丛上干", radius_mm: 2.5, pulsatile: false, ai_visible: true, points: makeStraightTube(4.5, -13, 0.3) },
        { id: "plexus_inf", kind: "nerve", label: "臂丛下干", radius_mm: 2.4, pulsatile: false, ai_visible: true, points: makeStraightTube(2, -18, 0.3) },
        { id: "lung_pleura", kind: "pleura", label: "肺胸膜禁区", radius_mm: 3.2, pulsatile: false, ai_visible: true, points: makeStraightTube(3, -25.5, 0) },
      ];
    } else if (scen === "adductor_canal") {
      this.targetMm = [5.5, -15.0, 0];
      this.primitives = [
        { id: "carotid_artery", kind: "artery", label: "股浅动脉 (SFA)", radius_mm: 3.9, pulsatile: true, ai_visible: true, points: makeStraightTube(-2.0, -19.5, 0.25) },
        { id: "jugular_vein", kind: "vein", label: "股浅静脉 (SFV)", radius_mm: 4.4, pulsatile: false, ai_visible: true, points: makeStraightTube(-4.5, -26.0, -0.25) },
        { id: "saphenous_nerve", kind: "nerve", label: "隐神经 (Saphenous Nerve)", radius_mm: 1.9, pulsatile: false, ai_visible: true, points: makeStraightTube(5.5, -15.0, 0.3) },
        { id: "aberrant_piercing_artery", kind: "aberrant_artery", label: "膝降动脉变异支 (Aberrant DGA)", radius_mm: 1.3, pulsatile: true, ai_visible: false, points: makePiercingArtery(5.5, -15.0, 11, 16) },
      ];
    } else if (scen === "popliteal_sciatic") {
      this.targetMm = [2.5, -14.5, 0];
      // Bifurcating tibial + common peroneal nerve branches along Z
      const tibialPts: Vec3[] = [];
      const peronealPts: Vec3[] = [];
      for (let i = 0; i < 25; i++) {
        const z = -30 + (60 * i) / 24;
        const split = Math.max(0, (z + 4) / 34) * 5.2;
        tibialPts.push([Number((2.5 - split * 0.7).toFixed(2)), -15.0, Number(z.toFixed(2))]);
        peronealPts.push([Number((2.5 + split * 1.1).toFixed(2)), Number((-14.0 + split * 0.3).toFixed(2)), Number(z.toFixed(2))]);
      }
      this.primitives = [
        { id: "carotid_artery", kind: "artery", label: "腘动脉 (Popliteal Artery)", radius_mm: 4.1, pulsatile: true, ai_visible: true, points: makeStraightTube(-4.0, -24.5, 0.2) },
        { id: "jugular_vein", kind: "vein", label: "腘静脉 (Popliteal Vein)", radius_mm: 4.6, pulsatile: false, ai_visible: true, points: makeStraightTube(-2.0, -20.0, -0.2) },
        { id: "tibial_nerve", kind: "nerve", label: "胫神经 (Tibial Nerve)", radius_mm: 2.6, pulsatile: false, ai_visible: true, points: tibialPts },
        { id: "peroneal_nerve", kind: "nerve", label: "腓总神经 (Common Peroneal)", radius_mm: 2.2, pulsatile: false, ai_visible: true, points: peronealPts },
      ];
    } else {
      this.targetMm = [0, -16, 0];
      const carotid: TubePrimitive = { id: "carotid_artery", kind: "artery", label: "颈总动脉", radius_mm: 3.5, pulsatile: true, ai_visible: true, points: makeStraightTube(-15, -19, 0.6) };
      const jugular: TubePrimitive = { id: "jugular_vein", kind: "vein", label: "颈内静脉", radius_mm: 4.3, pulsatile: false, ai_visible: true, points: makeStraightTube(-22.5, -13.5, -0.5) };
      const c6: TubePrimitive = { id: "nerve_c6", kind: "nerve", label: "C6 神经根", radius_mm: 2.4, pulsatile: false, ai_visible: true, points: makeStraightTube(0, -16, 0.4) };
      const c7: TubePrimitive = { id: "nerve_c7", kind: "nerve", label: "C7 神经根", radius_mm: 2.2, pulsatile: false, ai_visible: true, points: makeStraightTube(1.2, -21.2, 0.3) };
      if (scen === "ectopic_nerve") {
        const c5: TubePrimitive = { id: "nerve_c5_ectopic", kind: "nerve", label: "C5 异位漂浮神经根", radius_mm: 2.2, pulsatile: false, ai_visible: true, points: makeStraightTube(-7.5, -7.8, 1.2) };
        this.primitives = [carotid, jugular, c5, c6, c7];
      } else if (scen === "vessel_piercing") {
        const c5: TubePrimitive = { id: "nerve_c5", kind: "nerve", label: "C5 神经根", radius_mm: 2.2, pulsatile: false, ai_visible: true, points: makeStraightTube(-0.5, -11, 0.4) };
        const aberrant: TubePrimitive = { id: "aberrant_piercing_artery", kind: "aberrant_artery", label: "变异穿行小动脉", radius_mm: 1.45, pulsatile: true, ai_visible: false, points: makePiercingArtery(0, -16, 13, 20) };
        this.primitives = [carotid, jugular, c5, c6, c7, aberrant];
      } else {
        const c5: TubePrimitive = { id: "nerve_c5", kind: "nerve", label: "C5 神经根", radius_mm: 2.2, pulsatile: false, ai_visible: true, points: makeStraightTube(-0.5, -11, 0.4) };
        this.primitives = [carotid, jugular, c5, c6, c7];
      }
    }

    return this.getSceneGeometry();
  }

  async setRealMhaSource(key: "real_mha_nwire" | "real_mha_fcal"): Promise<{
    scene: SceneGeometry;
    voxels: { vessel_mm: Vec3[]; conflict_mm: Vec3[] };
  }> {
    if (!this.mhaCache.has(key)) {
      const resp = await fetch(`./${key}.json`);
      if (!resp.ok) throw new Error(`Failed to load ${key}.json`);
      const data = (await resp.json()) as RealMhaBundle;
      this.mhaCache.set(key, data);
    }
    this.source = key;
    this.mhaFrameIdx = 0;
    const bundle = this.mhaCache.get(key)!;
    return {
      scene: {
        scenario: "normal",
        roi_mm: { x: [-35, 35], y: [-40, 0], z: [-35, 35] },
        target_mm: [0, -16, 0],
        primitives: [],
      },
      voxels: bundle.echo_cloud,
    };
  }

  getSceneGeometry(): SceneGeometry {
    return {
      scenario: this.scenario,
      roi_mm: { x: [-35, 35], y: [-40, 0], z: [-35, 35] },
      target_mm: this.targetMm,
      primitives: this.primitives,
    };
  }

  setHardVeto(enabled: boolean): void {
    this.hardVeto = enabled;
  }

  setEkfComp(enabled: boolean): void {
    this.ekfCompEnabled = enabled;
  }

  setUncertaintyHeatmap(enabled: boolean): void {
    this.uncertaintyHeatmap = enabled;
  }

  setProbe(z: number, tilt: number): void {
    this.probeZ = Math.max(-24, Math.min(24, z));
    this.probeTilt = Math.max(-20, Math.min(20, tilt));
  }

  setNeedle(ins?: number, ang?: number, yaw?: number): void {
    if (ins !== undefined) this.needleIns = Math.max(0, Math.min(42, ins));
    if (ang !== undefined) this.needleAng = Math.max(15, Math.min(62, ang));
    if (yaw !== undefined) this.needleYaw = Math.max(-35, Math.min(35, yaw));
  }

  triggerFlash(): void {
    this.flashUntil = performance.now() + 1800;
  }

  resetScan(): void {
    this.scannedZs.clear();
    this.scannedZs.add(Math.round(this.probeZ / 2) * 2);
  }

  getVoxels(): { vessel_mm: Vec3[]; conflict_mm: Vec3[] } {
    if (this.source !== "simulator") {
      const b = this.mhaCache.get(this.source);
      return b ? b.echo_cloud : { vessel_mm: [], conflict_mm: [] };
    }
    const vessel_mm: Vec3[] = [];
    const conflict_mm: Vec3[] = [];
    const nerves = this.primitives.filter((p) => p.kind === "nerve");
    const vessels = this.primitives.filter(
      (p) => p.kind === "artery" || p.kind === "vein" || p.kind === "aberrant_artery"
    );

    for (const v of vessels) {
      for (const pt of v.points) {
        const zBin = Math.round(pt[2] / 2) * 2;
        let nearScanned = false;
        for (const sz of this.scannedZs) {
          if (Math.abs(sz - zBin) <= 3) {
            nearScanned = true;
            break;
          }
        }
        if (!nearScanned) continue;
        let inNerve = false;
        for (const n of nerves) {
          if (distPointToPolyline(pt, n.points).dist < n.radius_mm + v.radius_mm * 0.55) {
            inNerve = true;
            break;
          }
        }
        if (inNerve && this.hardVeto) {
          conflict_mm.push(pt);
        } else {
          vessel_mm.push(pt);
        }
      }
    }
    return { vessel_mm, conflict_mm };
  }

  step(): { packet: NavFramePacket; slice: SlicePayload } {
    const t0 = performance.now();
    const dt = Math.max((t0 - this.prevTs) / 1000, 1e-3);
    const speed = Math.abs(this.probeZ - this.prevProbeZ) / dt;
    this.prevProbeZ = this.probeZ;
    this.prevTs = t0;

    // Real PlusLibData static web bundle playback
    if (this.source !== "simulator") {
      const bundle = this.mhaCache.get(this.source);
      if (bundle && bundle.frames.length > 0) {
        const fr = bundle.frames[this.mhaFrameIdx % bundle.frames.length];
        this.mhaFrameIdx = (this.mhaFrameIdx + 1) % bundle.frames.length;
        this.probeZ = fr.z_mm;
        this.probeTilt = fr.tilt_deg;

        const grayBin = atob(fr.gray_b64);
        const rgba = new Uint8Array(bundle.width * bundle.height * 4);
        for (let i = 0; i < grayBin.length; i++) {
          const g = grayBin.charCodeAt(i);
          rgba[i * 4] = g > 205 ? Math.min(g, 180) : g;
          rgba[i * 4 + 1] = g > 205 ? 245 : g;
          rgba[i * 4 + 2] = g > 205 ? 255 : g;
          rgba[i * 4 + 3] = 255;
        }
        const needle = this.computeNeedle();
        return {
          packet: {
            ts_ms: t0,
            scenario: "normal",
            hard_veto_enabled: this.hardVeto,
            probe: { z_mm: fr.z_mm, tilt_deg: fr.tilt_deg, speed_mm_s: 0, motion_gated: false },
            needle,
            ood_state: {
              mode: "NORMAL",
              triggers: [],
              conflict_center_mm: null,
              message: `【云端纯浏览器 · 真实 6DoF 超声回放】${bundle.file} · 关键帧 ${fr.index + 1}/${bundle.total_frames} · Z=${fr.z_mm.toFixed(1)}mm / Tilt=${fr.tilt_deg.toFixed(1)}°`,
              ai_entropy: 0.14,
              mahalanobis_sq: 0,
              conflict_voxels: 0,
            },
            metrics: {
              reconstructed_slices: bundle.total_frames,
              vetoed_voxels: bundle.echo_cloud.vessel_mm.length,
              edge_latency_ms: Number((performance.now() - t0).toFixed(2)),
              tre_budget_mm: 1.4,
            },
          },
          slice: { width: bundle.width, height: bundle.height, rgba_b64: uint8ToBase64(rgba) },
        };
      }
    }

    const flash = t0 < this.flashUntil;
    const motionGated = speed > 30 || flash;
    if (!motionGated) {
      this.scannedZs.add(Math.round(this.probeZ / 2) * 2);
    }

    const needle = this.computeNeedle();
    const ood = this.evaluateOod();
    const slice = this.renderSlice(t0 / 1000, flash, needle);

    return {
      packet: {
        ts_ms: t0,
        scenario: this.scenario,
        hard_veto_enabled: this.hardVeto,
        probe: {
          z_mm: Number(this.probeZ.toFixed(2)),
          tilt_deg: Number(this.probeTilt.toFixed(2)),
          speed_mm_s: Number(speed.toFixed(1)),
          motion_gated: motionGated,
        },
        needle,
        ood_state: ood,
        metrics: {
          reconstructed_slices: this.scannedZs.size,
          vetoed_voxels: 180,
          edge_latency_ms: Number((performance.now() - t0).toFixed(2)),
          tre_budget_mm: 1.4,
        },
      },
      slice,
    };
  }

  private computeNeedle(): NavFramePacket["needle"] {
    const ang = (this.needleAng * Math.PI) / 180;
    const yaw = (this.needleYaw * Math.PI) / 180;
    const dx = -Math.cos(ang) * Math.cos(yaw);
    const dy = -Math.sin(ang);
    const dz = Math.cos(ang) * Math.sin(yaw);
    const norm = Math.hypot(dx, dy, dz) || 1;
    const dir: Vec3 = [dx / norm, dy / norm, dz / norm];
    const rigidTip: Vec3 = [
      this.needleEntry[0] + dir[0] * this.needleIns,
      this.needleEntry[1] + dir[1] * this.needleIns,
      this.needleEntry[2] + dir[2] * this.needleIns,
    ];

    // Fascial needle deflection model for 21G/22G block needle beyond 10mm depth
    const bendDepth = Math.max(0, this.needleIns - 10.0);
    const bendMag = Math.min(2.2, 0.0042 * bendDepth * bendDepth);
    // Deflection occurs mainly perpendicular to needle bevel (+Y / slight +Z)
    const bendVec: Vec3 = [0, bendMag * 0.85, bendMag * 0.52];
    const trueTip: Vec3 = [
      rigidTip[0] + bendVec[0],
      rigidTip[1] + bendVec[1],
      rigidTip[2] + bendVec[2],
    ];
    // When EKF deflection compensation is ON, tracked tip = true bent tip; when OFF, naive rigid tip has residual error
    const tip: Vec3 = this.ekfCompEnabled ? trueTip : rigidTip;

    // Ultrasound specular echo SNR drops steeply above 45 deg or when tip drifts out-of-plane
    const tiltTan = Math.tan((this.probeTilt * Math.PI) / 180);
    const sliceZAtTip = this.probeZ + (-trueTip[1] - 16) * tiltTan;
    const outOfPlaneMm = Math.abs(trueTip[2] - sliceZAtTip);
    const angleFactor = this.needleAng <= 42 ? 1.0 : Math.max(0.18, 1.0 - (this.needleAng - 42) * 0.048);
    const planeFactor = Math.exp(-(outOfPlaneMm * outOfPlaneMm) / 9.0);
    const echoSnr = Math.max(0.08, Math.min(0.98, 0.96 * angleFactor * planeFactor));
    const trackingMode = echoSnr < 0.42 ? "6DoF_FALLBACK" : "IMAGE+6DoF";
    const uncertaintyRadius =
      trackingMode === "6DoF_FALLBACK"
        ? Number((1.1 + (0.45 - echoSnr) * 5.2 + (this.ekfCompEnabled ? 0.0 : bendMag)).toFixed(2))
        : Number((0.45 + (this.ekfCompEnabled ? 0.0 : bendMag * 0.8)).toFixed(2));

    const hazards = this.primitives.filter(
      (p) =>
        (p.kind === "artery" || p.kind === "vein" || p.kind === "aberrant_artery" || p.kind === "pleura") &&
        (this.hardVeto || p.ai_visible)
    );

    const sdf = (pt: Vec3): { d: number; nearest: Vec3 } => {
      let best = 999;
      let nearest: Vec3 = [0, 0, 0];
      for (const h of hazards) {
        const res = distPointToPolyline(pt, h.points);
        const sd = res.dist - h.radius_mm;
        if (sd < best) {
          best = sd;
          nearest = res.nearest;
        }
      }
      return { d: best, nearest };
    };

    const curr = sdf(tip);
    let dPred = curr.d;
    for (let k = 1; k <= 16; k++) {
      const s = (8.0 * k) / 16;
      const dS = sdf([tip[0] + dir[0] * s, tip[1] + dir[1] * s, tip[2] + dir[2] * s]).d;
      if (dS < dPred) dPred = dS;
    }

    const targetDist = Math.hypot(
      tip[0] - this.targetMm[0],
      tip[1] - this.targetMm[1],
      tip[2] - this.targetMm[2]
    );
    let safety: SafetyLevel = "SAFE";
    if (curr.d < 1.5 || dPred < 0.6) safety = "DANGER";
    else if (curr.d < 3.0 || dPred < 1.5) safety = "WARN";

    return {
      entry_mm: this.needleEntry,
      tip_mm: [Number(tip[0].toFixed(2)), Number(tip[1].toFixed(2)), Number(tip[2].toFixed(2))],
      rigid_tip_mm: [Number(rigidTip[0].toFixed(2)), Number(rigidTip[1].toFixed(2)), Number(rigidTip[2].toFixed(2))],
      dir_vec: [Number(dir[0].toFixed(4)), Number(dir[1].toFixed(4)), Number(dir[2].toFixed(4))],
      insertion_mm: Number(this.needleIns.toFixed(2)),
      d_curr_mm: Number(curr.d.toFixed(2)),
      d_pred_mm: Number(dPred.toFixed(2)),
      nearest_vessel_mm: [Number(curr.nearest[0].toFixed(2)), Number(curr.nearest[1].toFixed(2)), Number(curr.nearest[2].toFixed(2))],
      target_dist_mm: Number(targetDist.toFixed(2)),
      safety_level: safety,
      echo_snr: Number(echoSnr.toFixed(2)),
      deflection_mm: Number(bendMag.toFixed(2)),
      uncertainty_radius_mm: uncertaintyRadius,
      tracking_mode: trackingMode,
    };
  }

  private evaluateOod(): NavFramePacket["ood_state"] {
    const triggers: string[] = [];
    const isPiercing =
      this.scenario === "vessel_piercing" ||
      this.scenario === "femoral_vessel_piercing" ||
      this.scenario === "adductor_canal";
    const isEctopic = this.scenario === "ectopic_nerve";

    let conflictCenter: Vec3 | null = null;
    const conflictVoxels = isPiercing ? 14 : 0;
    const mahaSq = isEctopic
      ? 18.92
      : this.scenario === "femoral_vessel_piercing" || this.scenario === "adductor_canal"
        ? 0.0
        : this.scenario === "popliteal_sciatic"
          ? 2.15
          : 4.47;
    const aiEntropy =
      this.scenario === "normal" ||
      this.scenario === "supraclavicular_pleura" ||
      this.scenario === "popliteal_sciatic"
        ? 0.14
        : isEctopic
          ? 0.56
          : this.hardVeto
            ? 0.49
            : 0.19;

    if (this.hardVeto) {
      if (isPiercing) {
        triggers.push("CONFLICT_VESSEL_IN_NERVE", "TOPO_VESSEL_PIERCING", "AI_LOW_CONFIDENCE");
        conflictCenter =
          this.scenario === "femoral_vessel_piercing"
            ? [10, -14.5, 0]
            : this.scenario === "adductor_canal"
              ? [5.5, -15.0, 0]
              : [0, -16, 0];
      } else if (isEctopic) {
        triggers.push("TOPO_ECTOPIC_NERVE", "AI_LOW_CONFIDENCE");
        conflictCenter = [-7.5, -7.8, 0];
      }
    }

    let mode: OodMode = "NORMAL";
    let message = "【纯浏览器引擎】解剖拓扑符合先验约束，彩色多普勒护航中。";
    if (triggers.includes("TOPO_VESSEL_PIERCING")) {
      mode = "OOD_LOCKOUT";
      message = "高危拓扑异常：检测到变异血管穿行神经干！已锁定自动推荐路径，请切回原始多普勒切面复核。";
    } else if (triggers.includes("TOPO_ECTOPIC_NERVE")) {
      mode = "CAUTION_REVIEW";
      message = "解剖构型异常：检测到神经根异位漂浮（偏离肌间沟先验），请结合 2D 声像图谨慎核对。";
    } else if (!this.hardVeto && (isPiercing || isEctopic)) {
      message = "【纯统计 AI 模式】未启用多普勒硬约束与拓扑校验，存在长尾 OOD 漏检风险！";
    }

    return {
      mode,
      triggers,
      conflict_center_mm: conflictCenter,
      message,
      ai_entropy: aiEntropy,
      mahalanobis_sq: mahaSq,
      conflict_voxels: this.hardVeto ? conflictVoxels : 0,
    };
  }

  private renderSlice(tSec: number, flash: boolean, needle: NavFramePacket["needle"]): SlicePayload {
    const W = 96;
    const H = 64;
    const rgba = new Uint8Array(W * H * 4);
    const tiltTan = Math.tan((this.probeTilt * Math.PI) / 180);
    const pulse = 0.72 + 0.28 * Math.sin(tSec * Math.PI * 2 * 1.15);

    const nA = needle.entry_mm;
    const nB = needle.tip_mm;
    const abx = nB[0] - nA[0];
    const aby = nB[1] - nA[1];
    const abz = nB[2] - nA[2];
    const ab2 = abx * abx + aby * aby + abz * abz + 1e-8;
    const echoGain = needle.echo_snr ?? 0.9;

    // Precompute primitive 2D cross-section centers at current Z
    const primInfo = this.primitives.map((p) => {
      // Sample center near z = probeZ
      let best = p.points[0];
      let bestDz = Infinity;
      for (const pt of p.points) {
        const dz = Math.abs(pt[2] - this.probeZ);
        if (dz < bestDz) {
          bestDz = dz;
          best = pt;
        }
      }
      return { p, cx: best[0], cy: best[1], cz: best[2] };
    });

    for (let row = 0; row < H; row++) {
      const y = (-36 * row) / (H - 1);
      const z = this.probeZ + (-y - 16) * tiltTan;
      for (let col = 0; col < W; col++) {
        const x = -30 + (60 * col) / (W - 1);
        const idx = row * W + col;
        let b = 92 - 0.8 * -y + 18 * this.speckle[idx];
        const f1 = Math.exp(-((y + 6.5 - 0.12 * x) ** 2) / 1.4) * 56;
        const f2 = Math.exp(-((y + 25.5 + 0.08 * x) ** 2) / 1.8) * 48;
        b += f1 + f2;

        let flow = 0;
        let ddir = 0;
        let nerveP = 0;

        for (const item of primInfo) {
          const { p } = item;
          // Evaluate exact 2D distance using interpolated point at z
          let cx = item.cx;
          let cy = item.cy;
          if (p.kind === "aberrant_artery") {
            const spanZ =
              this.scenario === "femoral_vessel_piercing"
                ? 18
                : this.scenario === "adductor_canal"
                  ? 16
                  : 20;
            const spanX =
              this.scenario === "femoral_vessel_piercing"
                ? 14
                : this.scenario === "adductor_canal"
                  ? 11
                  : 13;
            const baseX =
              this.scenario === "femoral_vessel_piercing"
                ? 10
                : this.scenario === "adductor_canal"
                  ? 5.5
                  : 0;
            const baseY =
              this.scenario === "femoral_vessel_piercing"
                ? -14.5
                : this.scenario === "adductor_canal"
                  ? -15.0
                  : -16;
            const t = Math.max(-1, Math.min(1, z / spanZ));
            cx = baseX + spanX * t;
            cy = baseY - 2.2 * Math.sin(t * Math.PI * 0.5);
          }
          const d = Math.hypot(x - cx, y - cy);
          const r = p.radius_mm;
          if (p.kind === "nerve") {
            if (d <= r) b = 36 + 10 * this.speckle[idx];
            else if (d <= r * 1.25) b = Math.min(245, b + 48);
            const np = Math.max(0, 1 - (d / (r * 1.15)) ** 2);
            if (np > nerveP) nerveP = np;
          } else if (p.kind === "pleura") {
            if (d <= r) b = 25 + 8 * this.speckle[idx];
            else if (d <= r * 1.3) b = Math.min(255, b + 110);
          } else {
            if (d <= r) {
              b = 16 + 6 * this.speckle[idx];
              flow = p.pulsatile ? pulse : 0.78;
              ddir = p.kind === "vein" ? -1 : 1;
            } else if (d <= r * 1.25) {
              b = Math.min(225, b + 26);
            }
          }
        }

        if (flash && Math.abs(x - 6) < 16 && Math.abs(y + 14) < 10) {
          flow = 0.92;
          ddir = 1;
        }

        // Real-time 2D B-mode hyperechoic needle reflection (in-plane shaft + bright bevel tip + comet-tail)
        let needleHighlight = false;
        if (needle.insertion_mm > 0.5) {
          const tn = Math.max(0, Math.min(1, ((x - nA[0]) * abx + (y - nA[1]) * aby + (z - nA[2]) * abz) / ab2));
          const qx = nA[0] + tn * abx;
          const qy = nA[1] + tn * aby;
          const qz = nA[2] + tn * abz;
          const dNeedle = Math.hypot(x - qx, y - qy, z - qz);
          if (dNeedle < 1.05) {
            const tipBoost = tn > 0.88 ? 1.35 : 1.0;
            const echoVal = (170 + 85 * echoGain) * tipBoost * (1 - dNeedle / 1.15);
            b = Math.min(255, Math.max(b, echoVal));
            if (dNeedle < 0.72 && echoGain > 0.3) needleHighlight = true;
          } else if (Math.abs(x - nB[0]) < 1.1 && Math.abs(z - nB[2]) < 1.4 && y < nB[1] && y > nB[1] - 4.5) {
            // Subtle acoustic reverberation comet-tail beneath bevel tip
            const decay = 1 - (nB[1] - y) / 4.5;
            b = Math.min(245, b + 55 * echoGain * decay);
          }
        }

        const bClamped = Math.max(0, Math.min(255, b)) | 0;
        let R = bClamped;
        let G = bClamped;
        let B = bClamped;

        if (needleHighlight) {
          R = 220;
          G = 255;
          B = 255;
        }

        if (flow > 0.35) {
          if (ddir >= 0) {
            R = 255;
            G = Math.max(20, Math.min(95, (flow * 85) | 0));
            B = 30;
          } else {
            R = 35;
            G = 135;
            B = 255;
          }
        }
        if (nerveP > 0.45 && nerveP < 0.72) {
          R = 250;
          G = 215;
          B = 55;
        }
        if (this.hardVeto && flow > 0.35 && nerveP > 0.42) {
          R = 255;
          G = 25;
          B = 185;
        } else if (this.uncertaintyHeatmap) {
          // Evidential epistemic uncertainty proxy: peaks at nerve boundary & OOD conflict zone
          const boundaryUnc = 4.0 * nerveP * (1.0 - nerveP); // [0..1], max at p=0.5
          const oodBoost = flow > 0.35 && nerveP > 0.2 ? 0.85 : 0.0;
          const u = Math.min(1.0, boundaryUnc * 0.78 + oodBoost);
          if (u > 0.22) {
            R = Math.min(255, Math.round(R * (1 - u * 0.6) + 255 * u * 0.85));
            G = Math.min(255, Math.round(G * (1 - u * 0.6) + 140 * (1 - u) * 0.8));
            B = Math.max(0, Math.round(B * (1 - u * 0.75)));
          }
        }

        rgba[idx * 4] = R;
        rgba[idx * 4 + 1] = G;
        rgba[idx * 4 + 2] = B;
        rgba[idx * 4 + 3] = 255;
      }
    }

    return { width: W, height: H, rgba_b64: uint8ToBase64(rgba) };
  }
}
