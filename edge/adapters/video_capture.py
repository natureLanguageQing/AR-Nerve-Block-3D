"""
USB / HDMI Ultrasound Video Capture Adapter with real-time HSV Color Doppler extraction.
Allows zero-SDK integration with any clinical ultrasound machine via standard UVC capture card.
"""

from __future__ import annotations

import time
import numpy as np

from adapters.base import UltrasoundAdapter, UltrasoundFrame


def extract_doppler_from_bgr(
    bgr: np.ndarray,
    sat_min: int = 85,
    val_min: int = 60,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Separates B-mode luminance and Color Doppler red/blue blood flow masks from an RGB/BGR
    ultrasound capture frame using pure NumPy HSV chroma separation (no OpenCV required).
    """
    rgb = bgr[..., ::-1].astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    bmode = np.clip((0.299 * r + 0.587 * g + 0.114 * b) * 255.0, 0, 255).astype(np.uint8)

    is_color = (sat * 255.0 >= sat_min) & (cmax * 255.0 >= val_min)
    doppler_u8 = np.where(is_color, np.clip(sat * cmax * 255.0, 0, 255), 0).astype(np.uint8)
    # Red-dominant -> arterial (+1), Blue-dominant -> venous (-1)
    doppler_dir = np.where(is_color, np.where(r >= b, 1, -1), 0).astype(np.int8)
    return bmode, doppler_u8, doppler_dir


class VideoCaptureUltrasoundAdapter(UltrasoundAdapter):
    """UVC / HDMI capture-card adapter (requires optional opencv-python when used with real hardware)."""

    def __init__(
        self,
        device_index: int = 0,
        roi_xywh: tuple[int, int, int, int] | None = None,
    ) -> None:
        try:
            import cv2  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "opencv-python is required for VideoCaptureUltrasoundAdapter. "
                "Install it with: pip install opencv-python"
            ) from exc

        self._cv2 = cv2
        self._cap = cv2.VideoCapture(device_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open ultrasound capture device index={device_index}")
        self.roi_xywh = roi_xywh

    def read_frame(self) -> UltrasoundFrame | None:
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        ts_ms = time.perf_counter() * 1000.0
        if self.roi_xywh is not None:
            x, y, w, h = self.roi_xywh
            frame = frame[y : y + h, x : x + w]
        bmode, doppler_u8, doppler_dir = extract_doppler_from_bgr(frame)
        return UltrasoundFrame(
            ts_ms=ts_ms,
            bmode_u8=bmode,
            doppler_u8=doppler_u8,
            doppler_dir=doppler_dir,
        )

    def close(self) -> None:
        self._cap.release()
