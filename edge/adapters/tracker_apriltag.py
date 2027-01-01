"""
Low-cost AprilTag 6DoF Rigid-Body Tracker Adapter (WorldAnchor + Probe + Needle).
Transforms probe and needle poses into the shared bedside WorldAnchor coordinate frame W.
"""

from __future__ import annotations

import numpy as np
from adapters.base import Pose6DoF, TrackerAdapter


def pose_to_matrix(pos_mm: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    """Converts position (mm) + unit quaternion [x, y, z, w] to 4x4 homogeneous SE(3) matrix."""
    x, y, z, w = quat_xyzw / (np.linalg.norm(quat_xyzw) + 1e-12)
    T = np.eye(4, dtype=np.float64)
    T[0, 0] = 1 - 2 * (y * y + z * z)
    T[0, 1] = 2 * (x * y - z * w)
    T[0, 2] = 2 * (x * z + y * w)
    T[1, 0] = 2 * (x * y + z * w)
    T[1, 1] = 1 - 2 * (x * x + z * z)
    T[1, 2] = 2 * (y * z - x * w)
    T[2, 0] = 2 * (x * z - y * w)
    T[2, 1] = 2 * (y * z + x * w)
    T[2, 2] = 1 - 2 * (x * x + y * y)
    T[:3, 3] = pos_mm
    return T


def relative_to_world_anchor(T_cam_world: np.ndarray, T_cam_body: np.ndarray) -> np.ndarray:
    """Computes T_world^body = (T_cam^world)^{-1} @ T_cam^body."""
    return np.linalg.inv(T_cam_world) @ T_cam_body


class AprilTagTrackerAdapter(TrackerAdapter):
    """
    Reference interface for OpenCV/pupil-apriltags camera tracking.
    Maps Tag IDs:
      - world_anchor_id (default 0): Bedside/skin rigid WorldAnchor W
      - probe_id (default 1): Ultrasound linear probe rigid clip
      - needle_id (default 2): Puncture needle hub rigid clip
    """

    def __init__(
        self,
        camera_index: int = 0,
        tag_size_mm: float = 28.0,
        tag_ids: dict[str, int] | None = None,
    ) -> None:
        self.camera_index = camera_index
        self.tag_size_mm = tag_size_mm
        self.tag_ids = tag_ids or {"world_anchor": 0, "probe": 1, "needle": 2}
        self._closed = False

    def read_poses(self) -> dict[str, Pose6DoF]:
        raise NotImplementedError(
            "Connect a calibrated UVC camera with `opencv-contrib-python` (aruco/apriltag) "
            "or stream poses from an external OptiTrack/NDI Aurora bridge into PoseRingBuffer."
        )

    def close(self) -> None:
        self._closed = True
