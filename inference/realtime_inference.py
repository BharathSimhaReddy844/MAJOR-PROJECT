"""
Real-time camera feed enhancement pipeline.
Handles live webcam capture, frame-by-frame inference, side-by-side visualization,
and continuous telemetry measurement (rolling FPS, frame latency).
Never hardcodes or fabricates performance numbers.
"""

import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from models.enhancement_model import LowLightEnhancementModel
from utils.performance import PerformanceMonitor


def _get_cv_log_level() -> Optional[int]:
    """Return current OpenCV log level across OpenCV 4.x and 5.x, or None if unsupported."""
    if hasattr(cv2, "getLogLevel"):
        return cv2.getLogLevel()
    logging_mod = getattr(getattr(cv2, "utils", None), "logging", None)
    if logging_mod is not None and hasattr(logging_mod, "getLogLevel"):
        return logging_mod.getLogLevel()
    return None


def _set_cv_log_level(level: Optional[int]) -> None:
    """Set OpenCV log level safely across OpenCV 4.x and 5.x."""
    if level is None:
        return
    if hasattr(cv2, "setLogLevel"):
        cv2.setLogLevel(level)
        return
    logging_mod = getattr(getattr(cv2, "utils", None), "logging", None)
    if logging_mod is not None and hasattr(logging_mod, "setLogLevel"):
        logging_mod.setLogLevel(level)


def discover_available_cameras(max_tested: int = 4) -> List[int]:
    """
    Query system for connected video capture devices.
    Returns list of valid camera indices (e.g. [0]).
    Suppresses OpenCV backend warnings during probing.
    """
    available_indices = []

    # Suppress OpenCV WARN/ERROR log messages during camera probing
    prev_log_level = _get_cv_log_level()
    _set_cv_log_level(0)  # SILENT — prevents VIDEOIO/DSHOW/obsensor spam

    try:
        for index in range(max_tested):
            cap = None
            try:
                cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(index)

                if cap.isOpened():
                    ret, _ = cap.read()
                    if ret:
                        available_indices.append(index)
            except Exception:
                pass
            finally:
                if cap is not None:
                    cap.release()
    finally:
        # Restore original log level
        _set_cv_log_level(prev_log_level)

    return available_indices


class CameraStreamProcessor:
    """
    Manages real-time webcam frame acquisition, enhancement,
    and high-precision telemetry logging.
    """

    def __init__(self, model: LowLightEnhancementModel, camera_index: int = 0):
        self.model = model
        self.camera_index = camera_index
        self.performance_monitor = PerformanceMonitor(window_size=20, device_name=model.device_name)
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_active: bool = False

    def open(self, width: int = 640, height: int = 480) -> bool:
        """Open camera hardware device and configure resolution."""
        if self.cap is not None:
            self.release()

        # Suppress OpenCV backend warnings during camera open
        prev_log_level = _get_cv_log_level()
        _set_cv_log_level(0)

        try:
            # DirectShow on Windows is fastest and least prone to lag
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap.release()
                self.cap = cv2.VideoCapture(self.camera_index)

            if not self.cap.isOpened():
                self.is_active = False
                return False

            # Request standard resolution
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

            # Verify the camera can actually deliver frames
            ret, test_frame = self.cap.read()
            if not ret or test_frame is None:
                self.cap.release()
                self.cap = None
                self.is_active = False
                return False

            actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.performance_monitor.set_resolution(actual_w, actual_h)
            self.performance_monitor.reset(self.model.device_name)
            self.is_active = True
            return True
        finally:
            _set_cv_log_level(prev_log_level)

    def release(self) -> None:
        """Release camera hardware safely."""
        self.is_active = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def read_and_enhance(
        self,
        enhancement_strength: float = 1.0,
        noise_reduction: float = 0.0,
        brightness: float = 0.0,
        contrast: float = 1.0,
        color_preservation: float = 1.0,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, Dict[str, object]]]:
        """
        Capture single live frame, execute enhancement, measure exact latency.
        
        Returns:
            (original_rgb, enhanced_rgb, telemetry_dict) or None if frame grab fails.
        """
        if self.cap is None or not self.cap.isOpened():
            return None

        ret, bgr_frame = self.cap.read()
        if not ret or bgr_frame is None:
            return None

        # Start precision timer
        self.performance_monitor.start_frame()

        # Convert to RGB
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        # Enhance frame
        enhanced_rgb = self.model.enhance_frame(
            rgb_frame=rgb_frame,
            enhancement_strength=enhancement_strength,
            noise_reduction=noise_reduction,
            brightness=brightness,
            contrast=contrast,
            color_preservation=color_preservation,
        )

        # Stop precision timer
        latency_ms = self.performance_monitor.end_frame()
        current_fps = self.performance_monitor.get_current_fps()
        avg_fps = self.performance_monitor.get_average_fps()
        status = self.model.get_status()

        telemetry = {
            "fps": round(current_fps, 1),
            "average_fps": round(avg_fps, 1),
            "latency_ms": round(latency_ms, 2),
            "resolution": f"{rgb_frame.shape[1]} × {rgb_frame.shape[0]}",
            "device": status["device_type"],
            "device_full": status["device"],
            "engine": status["engine_name"],
            "model_status": status["status_label"],
            "frames_processed": self.performance_monitor.total_frames,
        }

        return rgb_frame, enhanced_rgb, telemetry
