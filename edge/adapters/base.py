"""Unified hardware adapter contracts for Ultrasound streams and 6DoF Trackers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np


@dataclass
class UltrasoundFrame:
    ts_ms: float
    bmode_u8: np.ndarray        # (H, W) uint8 grayscale
    doppler_u8: np.ndarray      # (H, W) uint8 flow intensity [0..255]
    doppler_dir: np.ndarray     # (H, W) int8 (+1 arterial/red, -1 venous/blue, 0 none)


@dataclass
class Pose6DoF:
    ts_ms: float
    pos_mm: np.ndarray          # (3,) float64
    quat_xyzw: np.ndarray       # (4,) float64 unit quaternion
    valid: bool = True


class UltrasoundAdapter(ABC):
    @abstractmethod
    def read_frame(self) -> UltrasoundFrame | None:
        ...

    @abstractmethod
    def close(self) -> None:
        ...


class TrackerAdapter(ABC):
    @abstractmethod
    def read_poses(self) -> dict[str, Pose6DoF]:
        """Returns map of rigid-body names (e.g. 'probe', 'needle', 'world_anchor') to Pose6DoF."""
        ...

    @abstractmethod
    def close(self) -> None:
        ...
