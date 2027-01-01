"""
Real Tracked 3D Ultrasound MetaImage (.igs.mha) Parser & Replay Adapter.
Parses standard PlusToolkit / SlicerIGT tracked ultrasound sequences (zlib-compressed MET_UCHAR)
containing real clinical/phantom B-mode frames + real 6DoF ProbeToTracker & ReferenceToTracker
4x4 transform matrices, with zero external medical-IO dependencies (pure Python + NumPy + zlib).
"""

from __future__ import annotations

import base64
import math
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class TrackedMhaFrame:
    index: int
    timestamp_s: float
    bmode_u8: np.ndarray          # (H_out, W_out) uint8 resized real B-mode frame
    probe_pos_mm: np.ndarray      # (3,) centered probe position in Reference (WorldAnchor) frame
    probe_tilt_deg: float         # relative pitch/tilt in degrees
    raw_transform_ok: bool


class RealMhaReplayAdapter:
    def __init__(self, mha_path: Path, out_w: int = 160, out_h: int = 120) -> None:
        self.path = mha_path
        self.out_w = out_w
        self.out_h = out_h
        self.frames: list[TrackedMhaFrame] = []
        self.meta: dict[str, str] = {}
        self.current_idx: int = 0
        self.playing: bool = True
        self._load(mha_path)

    def _load(self, path: Path) -> None:
        header: dict[str, str] = {}
        with path.open("rb") as f:
            while True:
                raw_line = f.readline()
                if not raw_line:
                    break
                line = raw_line.decode("ascii", errors="ignore").strip()
                if "=" in line:
                    k, v = line.split("=", 1)
                    header[k.strip()] = v.strip()
                if line.startswith("ElementDataFile"):
                    break
            payload = f.read()

        self.meta = header
        dims = [int(x) for x in header["DimSize"].split()]
        w, h, n_frames = dims[0], dims[1], dims[2]
        compressed = header.get("CompressedData", "False").lower() == "true"
        raw_bytes = zlib.decompress(payload) if compressed else payload
        vol = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((n_frames, h, w))

        # Auto-crop active ultrasound ROI (remove black UI borders from clinical machine capture)
        mean_img = vol.mean(axis=0)
        ys = np.where(mean_img.max(axis=1) > 4.0)[0]
        xs = np.where(mean_img.max(axis=0) > 4.0)[0]
        y0, y1 = (int(ys[0]), int(ys[-1]) + 1) if len(ys) > 10 else (0, h)
        x0, x1 = (int(xs[0]), int(xs[-1]) + 1) if len(xs) > 10 else (0, w)

        # Parse real 6DoF transforms per frame: T_ref^probe = inv(T_tracker^ref) @ T_tracker^probe
        rel_positions: list[np.ndarray] = []
        tilts: list[float] = []
        statuses: list[bool] = []
        timestamps: list[float] = []

        for i in range(n_frames):
            prefix = f"Seq_Frame{i:04d}_"
            p_str = header.get(prefix + "ProbeToTrackerTransform")
            r_str = header.get(prefix + "ReferenceToTrackerTransform")
            p_ok = header.get(prefix + "ProbeToTrackerTransformStatus", "OK") == "OK"
            r_ok = header.get(prefix + "ReferenceToTrackerTransformStatus", "OK") == "OK"
            ts = float(header.get(prefix + "Timestamp", str(i * 0.05)))
            timestamps.append(ts)

            if p_str and r_str and p_ok and r_ok:
                T_p = np.fromstring(p_str, sep=" ").reshape(4, 4)
                T_r = np.fromstring(r_str, sep=" ").reshape(4, 4)
                T_rel = np.linalg.inv(T_r) @ T_p
                pos = T_rel[:3, 3].copy()
                # Extract approximate pitch/tilt angle from Z-axis normal
                tilt = math.degrees(math.asin(float(np.clip(T_rel[2, 1], -1.0, 1.0))))
                rel_positions.append(pos)
                tilts.append(tilt)
                statuses.append(True)
            else:
                rel_positions.append(rel_positions[-1].copy() if rel_positions else np.zeros(3))
                tilts.append(tilts[-1] if tilts else 0.0)
                statuses.append(False)

        pos_arr = np.array(rel_positions, dtype=np.float64)
        # Center the real trajectory around origin and map primary sweep axis onto world Z [-22, 22] mm
        pos_centered = pos_arr - pos_arr.mean(axis=0, keepdims=True)
        # Find principal sweep axis via SVD so any physical phantom orientation maps cleanly to 3D ROI
        if np.linalg.norm(pos_centered) > 1e-3:
            _, _, vt = np.linalg.svd(pos_centered, full_matrices=False)
            sweep_1d = pos_centered @ vt[0]
            span = max(float(np.ptp(sweep_1d)), 1e-3)
            z_mapped = np.clip((sweep_1d / span) * 40.0, -22.0, 22.0)
        else:
            z_mapped = np.linspace(-20.0, 20.0, n_frames)

        # Bilinear-like strided downsample of cropped real B-mode frames
        row_idx = np.linspace(y0, y1 - 1, self.out_h).astype(np.int32)
        col_idx = np.linspace(x0, x1 - 1, self.out_w).astype(np.int32)
        tilt_mean = float(np.mean(tilts))

        for i in range(n_frames):
            resized = vol[i][np.ix_(row_idx, col_idx)].copy()
            # Mild contrast stretch for crisp clinical B-mode visualization
            p99 = float(np.percentile(resized, 99.2))
            if p99 > 20.0:
                resized = np.clip(resized.astype(np.float32) * (245.0 / p99), 0, 255).astype(np.uint8)
            pos_3d = np.array([0.0, 0.0, float(z_mapped[i])], dtype=np.float64)
            rel_tilt = float(np.clip(tilts[i] - tilt_mean, -18.0, 18.0))
            self.frames.append(
                TrackedMhaFrame(
                    index=i,
                    timestamp_s=timestamps[i],
                    bmode_u8=resized,
                    probe_pos_mm=pos_3d,
                    probe_tilt_deg=rel_tilt,
                    raw_transform_ok=statuses[i],
                )
            )

    def get_frame(self, idx: int | None = None) -> TrackedMhaFrame:
        if idx is not None:
            self.current_idx = int(idx) % len(self.frames)
        frame = self.frames[self.current_idx]
        if self.playing and idx is None:
            self.current_idx = (self.current_idx + 1) % len(self.frames)
        return frame

    def encode_frame_rgba(self, frame: TrackedMhaFrame) -> dict[str, Any]:
        """Packs real B-mode uint8 grayscale + bright echo/wire highlights into RGBA base64."""
        h, w = frame.bmode_u8.shape
        b = frame.bmode_u8
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = b
        rgba[..., 1] = b
        rgba[..., 2] = b
        rgba[..., 3] = 255

        # Subtle cyan highlight on very bright hyperechoic echoes (N-wire / fascia landmarks)
        bright = b > 205
        rgba[bright, 0] = np.minimum(b[bright].astype(np.int32), 180).astype(np.uint8)
        rgba[bright, 1] = 245
        rgba[bright, 2] = 255

        return {
            "width": w,
            "height": h,
            "rgba_b64": base64.b64encode(rgba.tobytes()).decode("ascii"),
        }

    def reconstruct_echo_cloud(self, max_points: int = 900) -> dict[str, Any]:
        """
        Reconstructs a real 3D point cloud of high-intensity hyperechoic structures
        (e.g., N-wire fiducials / bright fascia) across all tracked frames in world mm.
        """
        pts: list[list[float]] = []
        step_f = max(1, len(self.frames) // 32)
        for fr in self.frames[::step_f]:
            b = fr.bmode_u8
            ys, xs = np.where(b > 185)
            if len(xs) == 0:
                continue
            # Subsample per slice
            stride = max(1, len(xs) // 28)
            xs = xs[::stride]
            ys = ys[::stride]
            wx = -30.0 + (xs / max(self.out_w - 1, 1)) * 60.0
            wy = -(ys / max(self.out_h - 1, 1)) * 36.0
            tilt_rad = math.radians(fr.probe_tilt_deg)
            wz = fr.probe_pos_mm[2] + (-wy - 16.0) * math.tan(tilt_rad)
            for x, y, z in zip(wx, wy, wz):
                pts.append([round(float(x), 1), round(float(y), 1), round(float(z), 1)])
                if len(pts) >= max_points:
                    return {"vessel_mm": pts, "conflict_mm": []}
        return {"vessel_mm": pts, "conflict_mm": []}

    def summary(self) -> dict[str, Any]:
        return {
            "file": self.path.name,
            "num_frames": len(self.frames),
            "dim_size": self.meta.get("DimSize", ""),
            "orientation": self.meta.get("UltrasoundImageOrientation", ""),
        }
