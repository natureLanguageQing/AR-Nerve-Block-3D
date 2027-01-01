"""
N-Wire Phantom Ultrasound Spatial Calibration Solver (T_P^I).
Given an N-shaped fiducial wire triple (A -> B parallel, B -> C diagonal, C -> D parallel)
in known phantom coordinates, the 2D ultrasound slice intersects the 3 wires at collinear points
(p1, p2, p3). The ratio alpha = ||p2 - p1|| / ||p3 - p1|| directly yields the exact 3D coordinate
of the middle wire intersection in phantom space!
Collecting >= 6 frames yields 3D-to-3D correspondences solved via Kabsch/Umeyama alignment.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class NWireCalibrationResult:
    T_probe_from_image: np.ndarray  # (4, 4) rigid transform from physical image plane (mm) to probe frame
    rms_tre_mm: float
    num_fiducials: int


def compute_nwire_middle_point_3d(
    uv_p1: np.ndarray,
    uv_p2: np.ndarray,
    uv_p3: np.ndarray,
    diag_start_3d: np.ndarray,
    diag_end_3d: np.ndarray,
) -> np.ndarray:
    """Computes the exact 3D phantom point of the diagonal wire intersection from 2D pixel ratio."""
    d12 = float(np.linalg.norm(uv_p2 - uv_p1))
    d13 = float(np.linalg.norm(uv_p3 - uv_p1))
    if d13 < 1e-6:
        raise ValueError("Degenerate N-wire detections (p1 and p3 coincide).")
    alpha = np.clip(d12 / d13, 0.0, 1.0)
    return (1.0 - alpha) * diag_start_3d + alpha * diag_end_3d


def solve_kabsch_rigid(src_pts: np.ndarray, dst_pts: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Closed-form Kabsch rigid registration finding T (4x4) minimizing ||R @ src + t - dst||.
    """
    if len(src_pts) < 3:
        raise ValueError("Need at least 3 non-collinear correspondences.")
    c_src = src_pts.mean(axis=0)
    c_dst = dst_pts.mean(axis=0)
    x = src_pts - c_src
    y = dst_pts - c_dst

    cov = x.T @ y
    u, _, vt = np.linalg.svd(cov)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = c_dst - r @ c_src

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = r
    T[:3, 3] = t

    transformed = (src_pts @ r.T) + t
    rms = float(np.sqrt(np.mean(np.sum((transformed - dst_pts) ** 2, axis=-1))))
    return T, rms


def solve_nwire_spatial_calibration(
    image_pts_mm: np.ndarray,
    phantom_pts_mm: np.ndarray,
    T_phantom_from_probe_list: list[np.ndarray],
) -> NWireCalibrationResult:
    """
    Transforms phantom-space fiducials into probe space using per-frame tracker poses,
    then solves for the fixed T_probe_from_image (4x4).

    Parameters
    ----------
    image_pts_mm : (N, 3) array of [u * sx, v * sy, 0.0] in physical image plane mm
    phantom_pts_mm : (N, 3) array of corresponding 3D N-wire intersections in phantom frame
    T_phantom_from_probe_list : list of N (4, 4) tracker transforms T_phantom^probe
    """
    n = len(image_pts_mm)
    probe_pts = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        T_inv = np.linalg.inv(T_phantom_from_probe_list[i])
        p_h = np.append(phantom_pts_mm[i], 1.0)
        probe_pts[i] = (T_inv @ p_h)[:3]

    T_p_i, rms = solve_kabsch_rigid(image_pts_mm, probe_pts)
    return NWireCalibrationResult(
        T_probe_from_image=T_p_i,
        rms_tre_mm=rms,
        num_fiducials=n,
    )
