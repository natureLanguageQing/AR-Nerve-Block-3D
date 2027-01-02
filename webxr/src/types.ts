export type ScenarioId =
  | "normal"
  | "vessel_piercing"
  | "ectopic_nerve"
  | "femoral_vessel_piercing"
  | "supraclavicular_pleura"
  | "adductor_canal"
  | "popliteal_sciatic";
export type SafetyLevel = "SAFE" | "WARN" | "DANGER";
export type OodMode = "NORMAL" | "CAUTION_REVIEW" | "OOD_LOCKOUT";

export interface TubePrimitive {
  id: string;
  kind: "nerve" | "artery" | "vein" | "aberrant_artery" | "pleura" | "muscle";
  label: string;
  radius_mm: number;
  pulsatile: boolean;
  ai_visible: boolean;
  points: [number, number, number][];
}

export interface SceneGeometry {
  scenario: ScenarioId;
  roi_mm: { x: [number, number]; y: [number, number]; z: [number, number] };
  target_mm: [number, number, number];
  primitives: TubePrimitive[];
}

export interface NavFramePacket {
  ts_ms: number;
  scenario: ScenarioId;
  hard_veto_enabled: boolean;
  probe: {
    z_mm: number;
    tilt_deg: number;
    speed_mm_s: number;
    motion_gated: boolean;
  };
  needle: {
    entry_mm: [number, number, number];
    tip_mm: [number, number, number];
    rigid_tip_mm?: [number, number, number];
    dir_vec: [number, number, number];
    insertion_mm: number;
    d_curr_mm: number;
    d_pred_mm: number;
    nearest_vessel_mm: [number, number, number];
    target_dist_mm: number;
    safety_level: SafetyLevel;
    echo_snr?: number;
    deflection_mm?: number;
    uncertainty_radius_mm?: number;
    tracking_mode?: "IMAGE+6DoF" | "6DoF_FALLBACK";
  };
  ood_state: {
    mode: OodMode;
    triggers: string[];
    conflict_center_mm: [number, number, number] | null;
    message: string;
    ai_entropy: number;
    mahalanobis_sq: number;
    conflict_voxels: number;
  };
  metrics: {
    reconstructed_slices: number;
    vetoed_voxels: number;
    edge_latency_ms: number;
    tre_budget_mm: number;
  };
}

export interface SlicePayload {
  width: number;
  height: number;
  rgba_b64: string;
}
