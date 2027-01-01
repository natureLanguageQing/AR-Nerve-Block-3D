"""
Zero-hardware 3D Interscalene Brachial Plexus Ultrasound & Doppler Simulator.
Supports 3 clinical scenarios:
  - normal: standard anatomical layout
  - vessel_piercing: rare OOD aberrant artery piercing through the C6 nerve root
  - ectopic_nerve: rare OOD nerve root floating superficially outside the scalene groove
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class TubePrimitive:
    id: str
    kind: str  # "nerve" | "artery" | "vein" | "aberrant_artery" | "muscle"
    label: str
    points: np.ndarray  # (N, 3) centerline points in world mm (X right, Y depth<=0, Z head-foot)
    radius_mm: float
    pulsatile: bool = False
    ai_visible: bool = True  # Pure statistical AI misses OOD aberrant vessels


def _make_straight_tube(
    x: float,
    y: float,
    z_min: float = -30.0,
    z_max: float = 30.0,
    n: int = 25,
    wave_x: float = 0.0,
) -> np.ndarray:
    zs = np.linspace(z_min, z_max, n)
    xs = x + wave_x * np.sin(zs * 0.08)
    ys = np.full_like(zs, y)
    return np.stack([xs, ys, zs], axis=-1)


def _make_piercing_artery(n: int = 31) -> np.ndarray:
    """Aberrant transverse cervical / dorsal scapular artery piercing right through C6 (0, -16, 0)."""
    t = np.linspace(-1.0, 1.0, n)
    xs = 13.0 * t
    ys = -16.0 - 2.5 * np.sin(t * math.pi * 0.5)
    zs = 20.0 * t
    return np.stack([xs, ys, zs], axis=-1)


def dist_point_to_polyline(p: np.ndarray, pts: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact minimum Euclidean distance from point p (3,) to polyline segments pts (N, 3)."""
    a = pts[:-1]
    b = pts[1:]
    ab = b - a
    ap = p - a
    denom = np.sum(ab * ab, axis=-1)
    t = np.clip(np.sum(ap * ab, axis=-1) / np.maximum(denom, 1e-8), 0.0, 1.0)
    proj = a + ab * t[:, None]
    dists = np.linalg.norm(p - proj, axis=-1)
    idx = int(np.argmin(dists))
    return float(dists[idx]), proj[idx]


def dist_grid_to_polyline(grid_xyz: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Vectorized minimum distance from grid_xyz (..., 3) to polyline pts (N, 3)."""
    flat = grid_xyz.reshape(-1, 3)
    min_d2 = np.full(flat.shape[0], np.inf, dtype=np.float32)
    for i in range(len(pts) - 1):
        a = pts[i].astype(np.float32)
        b = pts[i + 1].astype(np.float32)
        ab = b - a
        ab2 = float(np.dot(ab, ab)) + 1e-8
        t = np.clip(np.sum((flat - a) * ab, axis=-1) / ab2, 0.0, 1.0)
        proj = a + t[:, None] * ab
        d2 = np.sum((flat - proj) ** 2, axis=-1)
        min_d2 = np.minimum(min_d2, d2)
    return np.sqrt(min_d2).reshape(grid_xyz.shape[:-1])


class PhantomSimulator:
    def __init__(self, scenario: str = "normal") -> None:
        self.scenario = scenario
        self.primitives: list[TubePrimitive] = []
        self.set_scenario(scenario)
        # Pre-generate deterministic B-mode speckle base for realistic ultrasound look
        rng = np.random.default_rng(42)
        self._speckle = rng.normal(0.0, 1.0, size=(64, 96)).astype(np.float32)

    def set_scenario(self, scenario: str) -> None:
        if scenario not in ("normal", "vessel_piercing", "ectopic_nerve"):
            raise ValueError(f"Unknown scenario: {scenario}")
        self.scenario = scenario

        carotid = TubePrimitive(
            id="carotid_artery",
            kind="artery",
            label="颈总动脉 (Carotid Artery)",
            points=_make_straight_tube(-15.0, -19.0, wave_x=0.6),
            radius_mm=3.5,
            pulsatile=True,
            ai_visible=True,
        )
        jugular = TubePrimitive(
            id="jugular_vein",
            kind="vein",
            label="颈内静脉 (Internal Jugular Vein)",
            points=_make_straight_tube(-22.5, -13.5, wave_x=-0.5),
            radius_mm=4.3,
            pulsatile=False,
            ai_visible=True,
        )
        c6 = TubePrimitive(
            id="nerve_c6",
            kind="nerve",
            label="C6 神经根 (Brachial Plexus C6)",
            points=_make_straight_tube(0.0, -16.0, wave_x=0.4),
            radius_mm=2.4,
            ai_visible=True,
        )
        c7 = TubePrimitive(
            id="nerve_c7",
            kind="nerve",
            label="C7 神经根 (Brachial Plexus C7)",
            points=_make_straight_tube(1.2, -21.2, wave_x=0.3),
            radius_mm=2.2,
            ai_visible=True,
        )

        if scenario == "ectopic_nerve":
            # C5 nerve floats ectopically superficial & medial (outside scalene groove)
            c5 = TubePrimitive(
                id="nerve_c5_ectopic",
                kind="nerve",
                label="C5 异位漂浮神经根 (Ectopic C5)",
                points=_make_straight_tube(-7.5, -7.8, wave_x=1.2),
                radius_mm=2.2,
                ai_visible=True,
            )
            self.primitives = [carotid, jugular, c5, c6, c7]
        elif scenario == "vessel_piercing":
            c5 = TubePrimitive(
                id="nerve_c5",
                kind="nerve",
                label="C5 神经根 (Brachial Plexus C5)",
                points=_make_straight_tube(-0.5, -11.0, wave_x=0.4),
                radius_mm=2.2,
                ai_visible=True,
            )
            aberrant = TubePrimitive(
                id="aberrant_piercing_artery",
                kind="aberrant_artery",
                label="变异穿行小动脉 (Aberrant Piercing Artery)",
                points=_make_piercing_artery(),
                radius_mm=1.45,
                pulsatile=True,
                ai_visible=False,  # Pure statistical AI misses this rare OOD vessel!
            )
            self.primitives = [carotid, jugular, c5, c6, c7, aberrant]
        else:
            c5 = TubePrimitive(
                id="nerve_c5",
                kind="nerve",
                label="C5 神经根 (Brachial Plexus C5)",
                points=_make_straight_tube(-0.5, -11.0, wave_x=0.4),
                radius_mm=2.2,
                ai_visible=True,
            )
            self.primitives = [carotid, jugular, c5, c6, c7]

    def get_scene_geometry(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "roi_mm": {"x": [-35.0, 35.0], "y": [-40.0, 0.0], "z": [-35.0, 35.0]},
            "target_mm": [0.0, -16.0, 0.0],
            "primitives": [
                {
                    "id": p.id,
                    "kind": p.kind,
                    "label": p.label,
                    "radius_mm": p.radius_mm,
                    "pulsatile": p.pulsatile,
                    "ai_visible": p.ai_visible,
                    "points": np.round(p.points, 2).tolist(),
                }
                for p in self.primitives
            ],
        }

    def render_ultrasound_slice(
        self,
        z_mm: float,
        tilt_deg: float,
        t_sec: float,
        flash_artifact: bool = False,
        width: int = 96,
        height: int = 64,
    ) -> dict[str, Any]:
        """
        Synthesizes an oblique 2D B-mode + Color Doppler slice at probe position (z_mm, tilt_deg),
        along with the pure statistical AI segmentation prediction on that slice.
        Returns compact uint8 arrays (width x height) ready for canvas rendering and 3D voxel fusion.
        """
        xs = np.linspace(-30.0, 30.0, width, dtype=np.float32)
        ys = np.linspace(0.0, -36.0, height, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys)
        tilt_rad = math.radians(tilt_deg)
        zz = z_mm + (-yy - 16.0) * math.tan(tilt_rad)
        grid = np.stack([xx, yy, zz], axis=-1)  # (H, W, 3)

        # Base tissue B-mode intensity with depth attenuation & fascial planes
        depth = -yy
        bmode = 92.0 - 0.8 * depth + 16.0 * self._speckle
        # Anterior / middle scalene fascia bands
        fascia1 = np.exp(-((yy + 6.5 - 0.12 * xx) ** 2) / 1.4) * 58.0
        fascia2 = np.exp(-((yy + 25.5 + 0.08 * xx) ** 2) / 1.8) * 52.0
        bmode = bmode + fascia1 + fascia2

        doppler_mask = np.zeros((height, width), dtype=np.float32)
        doppler_dir = np.zeros((height, width), dtype=np.int8)  # +1 red (artery), -1 blue (vein)
        ai_nerve_prob = np.zeros((height, width), dtype=np.float32)

        pulse = 0.72 + 0.28 * math.sin(t_sec * 2.0 * math.pi * 1.15)  # ~69 bpm

        for prim in self.primitives:
            d = dist_grid_to_polyline(grid, prim.points)
            inside = d <= prim.radius_mm
            rim = (d > prim.radius_mm * 0.82) & (d <= prim.radius_mm * 1.25)

            if prim.kind == "nerve":
                # Hypoechoic nerve core with hyperechoic epineurium rim
                bmode = np.where(inside, 36.0 + 10.0 * self._speckle, bmode)
                bmode = np.where(rim, np.minimum(bmode + 48.0, 245.0), bmode)
                ai_nerve_prob = np.maximum(
                    ai_nerve_prob,
                    np.clip(1.0 - (d / (prim.radius_mm * 1.15)) ** 2, 0.0, 1.0),
                )
            elif prim.kind in ("artery", "vein", "aberrant_artery"):
                # Vessels appear anechoic (dark) in B-mode
                bmode = np.where(inside, 16.0 + 6.0 * self._speckle, bmode)
                bmode = np.where(rim, np.minimum(bmode + 26.0, 225.0), bmode)
                flow_strength = pulse if prim.pulsatile else 0.78
                doppler_mask = np.where(inside, np.maximum(doppler_mask, flow_strength), doppler_mask)
                sign = 1 if prim.kind in ("artery", "aberrant_artery") else -1
                doppler_dir = np.where(inside, sign, doppler_dir)

        if flash_artifact:
            # Simulated probe-shake Color Doppler flash artifact (motion gating should reject it)
            flash_patch = (np.abs(xx - 6.0) < 16.0) & (np.abs(yy + 14.0) < 10.0)
            doppler_mask = np.where(flash_patch, 0.92, doppler_mask)
            doppler_dir = np.where(flash_patch, 1, doppler_dir)

        bmode_u8 = np.clip(bmode, 0, 255).astype(np.uint8)
        doppler_u8 = np.clip(doppler_mask * 255.0, 0, 255).astype(np.uint8)

        return {
            "width": width,
            "height": height,
            "grid_xyz": grid,
            "bmode_u8": bmode_u8,
            "doppler_u8": doppler_u8,
            "doppler_dir": doppler_dir,
            "ai_nerve_prob": ai_nerve_prob,
        }
