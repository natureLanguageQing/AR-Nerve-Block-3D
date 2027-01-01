"""
Needle Tip Pivot Calibration (Least-Squares Solver).
Given tracker poses {(R_k, p_k)} collected while pivoting the needle tip in a fixed divot:
    R_k @ t_tip + p_k = p_divot
Solves for needle tip offset t_tip (in needle-tracker frame) and fixed divot position p_divot,
returning the RMS calibration residual (mm).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class PivotResult:
    tip_offset_mm: np.ndarray   # (3,) needle tip in tracker frame
    divot_pos_mm: np.ndarray    # (3,) divot location in world frame
    rms_error_mm: float
    num_samples: int


def solve_pivot_calibration(
    rotations: np.ndarray,
    translations_mm: np.ndarray,
    reject_outlier_sigma: float = 2.5,
) -> PivotResult:
    """
    Parameters
    ----------
    rotations : (N, 3, 3) array of tracker rotation matrices R_k
    translations_mm : (N, 3) array of tracker origins p_k in mm
    reject_outlier_sigma : optional 1-pass robust outlier rejection threshold
    """
    n = len(rotations)
    if n < 10:
        raise ValueError(f"Pivot calibration requires at least 10 poses, got {n}")

    def _fit(rots: np.ndarray, trans: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = len(rots)
        a = np.zeros((3 * m, 6), dtype=np.float64)
        b = np.zeros(3 * m, dtype=np.float64)
        eye3 = np.eye(3, dtype=np.float64)
        for i in range(m):
            a[3 * i : 3 * i + 3, 0:3] = rots[i]
            a[3 * i : 3 * i + 3, 3:6] = -eye3
            b[3 * i : 3 * i + 3] = -trans[i]
        sol, *_ = np.linalg.lstsq(a, b, rcond=None)
        t_tip = sol[0:3]
        p_divot = sol[3:6]
        preds = np.einsum("nij,j->ni", rots, t_tip) + trans
        errs = np.linalg.norm(preds - p_divot[None, :], axis=-1)
        return t_tip, p_divot, errs

    t_tip, p_divot, errs = _fit(rotations, translations_mm)

    if reject_outlier_sigma > 0 and n >= 20:
        med = float(np.median(errs))
        mad = float(np.median(np.abs(errs - med))) + 1e-6
        inliers = errs <= med + reject_outlier_sigma * 1.4826 * mad
        if int(np.sum(inliers)) >= 10:
            t_tip, p_divot, errs = _fit(rotations[inliers], translations_mm[inliers])

    rms = float(np.sqrt(np.mean(errs ** 2)))
    return PivotResult(
        tip_offset_mm=t_tip,
        divot_pos_mm=p_divot,
        rms_error_mm=rms,
        num_samples=len(errs),
    )
