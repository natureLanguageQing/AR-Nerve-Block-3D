"""
Temporal Synchronization Calibration (Cross-Correlation) & 6DoF Pose Ring Buffer (SLERP + Linear).
Eliminates the 30-80 ms capture-card lag between ultrasound frames and 6DoF tracker poses.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np


@dataclass
class TemporalSyncResult:
    delay_ms: float       # Positive means image lags behind tracker by delay_ms
    peak_corr: float      # Normalized cross-correlation peak in [-1, 1]


def solve_temporal_offset_ms(
    tracker_ts_ms: np.ndarray,
    tracker_z_mm: np.ndarray,
    image_ts_ms: np.ndarray,
    image_line_y_px: np.ndarray,
    sample_dt_ms: float = 2.0,
    max_lag_ms: float = 150.0,
) -> TemporalSyncResult:
    """
    Estimates fixed latency between tracker Z motion and water-tank floor echo Y motion
    using normalized cross-correlation on first-derivative velocity signals.
    """
    t_start = max(float(tracker_ts_ms[0]), float(image_ts_ms[0]))
    t_end = min(float(tracker_ts_ms[-1]), float(image_ts_ms[-1]))
    if t_end - t_start < 500.0:
        raise ValueError("Need at least 500 ms overlapping motion data for temporal sync.")

    grid = np.arange(t_start, t_end, sample_dt_ms, dtype=np.float64)
    tz = np.interp(grid, tracker_ts_ms, tracker_z_mm)
    iy = np.interp(grid, image_ts_ms, image_line_y_px)

    # Zero-mean unit-variance normalization (avoids staircase artifacts from differentiating 30 Hz video)
    tz = (tz - tz.mean()) / (tz.std() + 1e-8)
    iy = (iy - iy.mean()) / (iy.std() + 1e-8)

    max_shift = int(round(max_lag_ms / sample_dt_ms))
    best_lag = 0
    best_corr = -1.0
    n = len(grid)

    for lag in range(-max_shift, max_shift + 1):
        # lag > 0: image_signal(t + lag) aligns with tracker_signal(t) => image lags tracker
        if lag >= 0:
            a = tz[: n - lag]
            b = iy[lag:]
        else:
            a = tz[-lag:]
            b = iy[: n + lag]
        if len(a) < 20:
            continue
        denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
        corr = abs(float(np.dot(a, b)) / denom)
        if corr > best_corr:
            best_corr = corr
            best_lag = lag

    return TemporalSyncResult(delay_ms=best_lag * sample_dt_ms, peak_corr=best_corr)


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between unit quaternions [x, y, z, w]."""
    q0 = q0 / (np.linalg.norm(q0) + 1e-12)
    q1 = q1 / (np.linalg.norm(q1) + 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        out = q0 + alpha * (q1 - q0)
        return out / (np.linalg.norm(out) + 1e-12)
    theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta_0 = np.sin(theta_0)
    s0 = np.sin((1.0 - alpha) * theta_0) / sin_theta_0
    s1 = np.sin(alpha * theta_0) / sin_theta_0
    return s0 * q0 + s1 * q1


class PoseRingBuffer:
    """Time-indexed ring buffer supporting SLERP + linear interpolation for delayed ultrasound frames."""

    def __init__(self, max_len: int = 256) -> None:
        self._buf: deque[tuple[float, np.ndarray, np.ndarray]] = deque(maxlen=max_len)

    def push(self, ts_ms: float, pos_mm: np.ndarray, quat_xyzw: np.ndarray) -> None:
        self._buf.append((float(ts_ms), np.asarray(pos_mm, dtype=np.float64), np.asarray(quat_xyzw, dtype=np.float64)))

    def query(self, target_ts_ms: float) -> tuple[np.ndarray, np.ndarray] | None:
        if len(self._buf) < 2:
            return None
        items = list(self._buf)
        if target_ts_ms <= items[0][0]:
            return items[0][1].copy(), items[0][2].copy()
        if target_ts_ms >= items[-1][0]:
            return items[-1][1].copy(), items[-1][2].copy()

        for i in range(len(items) - 1):
            t0, p0, q0 = items[i]
            t1, p1, q1 = items[i + 1]
            if t0 <= target_ts_ms <= t1:
                alpha = (target_ts_ms - t0) / max(t1 - t0, 1e-9)
                pos = (1.0 - alpha) * p0 + alpha * p1
                quat = _quat_slerp(q0, q1, alpha)
                return pos, quat
        return None
