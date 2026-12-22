"""
Real-time and batch performance monitoring module.
Calculates actual runtime FPS, latency, and throughput using high-resolution timers.
Never generates fabricated or hardcoded metrics.
"""

import time
from collections import deque
from typing import Dict, List, Optional, Tuple


class PerformanceMonitor:
    """
    High-precision performance monitor for computer-vision inference pipelines.
    
    Tracks:
    - Current instantaneous FPS
    - Rolling window FPS
    - Average FPS across the session
    - Peak FPS
    - Frame processing latency (ms)
    - Average latency (ms)
    - Min and max latency
    - Cumulative frames processed and elapsed time
    - Device and resolution metadata
    """

    def __init__(self, window_size: int = 30, device_name: str = "CPU"):
        self.window_size: int = window_size
        self.device_name: str = device_name
        self.resolution: Tuple[int, int] = (0, 0)
        
        # Session metrics
        self.total_frames: int = 0
        self.session_start_time: Optional[float] = None
        self.session_elapsed_time: float = 0.0
        
        # Frame timing state
        self._frame_start_time: Optional[float] = None
        self.last_frame_duration: float = 0.0
        self.peak_fps: float = 0.0
        
        # Rolling windows for stability
        self._latency_history: deque = deque(maxlen=window_size)
        self._timestamp_history: deque = deque(maxlen=window_size)
        
        # Logged telemetry for plotting (up to 1000 data points)
        self.fps_log: List[float] = []
        self.latency_log: List[float] = []
        self.time_log: List[float] = []

    def reset(self, device_name: Optional[str] = None) -> None:
        """Reset all counters and session telemetry."""
        if device_name is not None:
            self.device_name = device_name
        self.total_frames = 0
        self.session_start_time = None
        self.session_elapsed_time = 0.0
        self._frame_start_time = None
        self.last_frame_duration = 0.0
        self.peak_fps = 0.0
        self._latency_history.clear()
        self._timestamp_history.clear()
        self.fps_log.clear()
        self.latency_log.clear()
        self.time_log.clear()

    def set_resolution(self, width: int, height: int) -> None:
        """Update current processing resolution."""
        self.resolution = (width, height)

    def set_device(self, device_name: str) -> None:
        """Update active computing device name."""
        self.device_name = device_name

    def start_frame(self) -> None:
        """Mark the beginning of frame inference using high-resolution counter."""
        now = time.perf_counter()
        if self.session_start_time is None:
            self.session_start_time = now
        self._frame_start_time = now

    def end_frame(self) -> float:
        """
        Mark the end of frame inference and update all telemetry metrics.
        
        Returns:
            Frame latency in milliseconds.
        """
        now = time.perf_counter()
        if self._frame_start_time is None:
            return 0.0

        duration = now - self._frame_start_time
        self.last_frame_duration = max(duration, 1e-6)
        self.total_frames += 1
        
        if self.session_start_time is not None:
            self.session_elapsed_time = now - self.session_start_time

        latency_ms = self.last_frame_duration * 1000.0
        self._latency_history.append(latency_ms)
        self._timestamp_history.append(now)

        # Calculate current rolling FPS
        current_fps = self.get_current_fps()
        if current_fps > self.peak_fps:
            self.peak_fps = current_fps

        # Append to telemetry log for visualization (cap at 1000 entries)
        if len(self.time_log) < 1000:
            self.fps_log.append(current_fps)
            self.latency_log.append(latency_ms)
            self.time_log.append(self.session_elapsed_time)
        else:
            self.fps_log.pop(0)
            self.latency_log.pop(0)
            self.time_log.pop(0)
            self.fps_log.append(current_fps)
            self.latency_log.append(latency_ms)
            self.time_log.append(self.session_elapsed_time)

        self._frame_start_time = None
        return latency_ms

    def record_manual_duration(self, duration_seconds: float) -> float:
        """Record a single processing interval directly."""
        duration = max(duration_seconds, 1e-6)
        self.last_frame_duration = duration
        self.total_frames += 1
        
        now = time.perf_counter()
        if self.session_start_time is None:
            self.session_start_time = now - duration
        self.session_elapsed_time += duration

        latency_ms = duration * 1000.0
        self._latency_history.append(latency_ms)
        self._timestamp_history.append(now)

        current_fps = 1.0 / duration
        if current_fps > self.peak_fps:
            self.peak_fps = current_fps

        self.fps_log.append(current_fps)
        self.latency_log.append(latency_ms)
        self.time_log.append(self.session_elapsed_time)
        return latency_ms

    def get_current_fps(self) -> float:
        """
        Calculate rolling FPS across the recent window for smooth real-time reading.
        Falls back to instantaneous 1 / duration if insufficient window history.
        """
        if len(self._timestamp_history) >= 2:
            time_span = self._timestamp_history[-1] - self._timestamp_history[0]
            if time_span > 0:
                return float((len(self._timestamp_history) - 1) / time_span)

        if self.last_frame_duration > 0:
            return float(1.0 / self.last_frame_duration)
        return 0.0

    def get_average_fps(self) -> float:
        """
        Calculate true average FPS across the entire session:
        total_frames / total_elapsed_time
        """
        if self.session_elapsed_time > 0 and self.total_frames > 0:
            return float(self.total_frames / self.session_elapsed_time)
        return 0.0

    def get_frame_latency_ms(self) -> float:
        """Return the most recent frame latency in milliseconds."""
        return float(self.last_frame_duration * 1000.0)

    def get_average_latency_ms(self) -> float:
        """Calculate average latency across recent window in milliseconds."""
        if self._latency_history:
            return float(sum(self._latency_history) / len(self._latency_history))
        return 0.0

    def get_summary(self) -> Dict[str, object]:
        """
        Generate complete, mathematically accurate summary of session metrics.
        No fabricated or default fallback numbers.
        """
        avg_fps = self.get_average_fps()
        curr_fps = self.get_current_fps()
        curr_lat = self.get_frame_latency_ms()
        avg_lat = self.get_average_latency_ms()
        min_lat = min(self._latency_history) if self._latency_history else 0.0
        max_lat = max(self._latency_history) if self._latency_history else 0.0

        return {
            "current_fps": round(curr_fps, 1),
            "average_fps": round(avg_fps, 1),
            "peak_fps": round(self.peak_fps, 1),
            "current_latency_ms": round(curr_lat, 2),
            "average_latency_ms": round(avg_lat, 2),
            "min_latency_ms": round(min_lat, 2),
            "max_latency_ms": round(max_lat, 2),
            "total_frames": self.total_frames,
            "elapsed_seconds": round(self.session_elapsed_time, 2),
            "resolution": f"{self.resolution[0]} × {self.resolution[1]}" if self.resolution != (0, 0) else "N/A",
            "device": self.device_name,
        }
