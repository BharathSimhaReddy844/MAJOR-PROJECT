"""
Video processing pipeline for recorded media files.
Handles frame-by-frame extraction, real-time CNN/fallback enhancement,
high-precision timing, progress callbacks, and video reconstruction with VideoWriter.
Never synthesizes, fakes, or hardcodes FPS or latency.
"""

import os
import time
from typing import Callable, Dict, Optional, Tuple
import cv2
import numpy as np

from models.enhancement_model import LowLightEnhancementModel
from utils.performance import PerformanceMonitor


class VideoProcessor:
    """
    Production-grade video enhancement processor.
    Supports MP4, AVI, MOV, MKV files.
    """

    def __init__(self, model: LowLightEnhancementModel):
        self.model = model
        self.performance_monitor = PerformanceMonitor()
        self._is_paused: bool = False
        self._is_stopped: bool = False

    def get_video_metadata(self, video_path: str) -> Dict[str, object]:
        """
        Extract metadata from input video file.
        
        Returns:
            dict containing width, height, fps, total_frames, duration_sec, formatted strings.
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video stream: {video_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        # Handle corrupt or unknown fps metadata
        if fps <= 0 or np.isnan(fps):
            fps = 30.0

        duration_sec = total_frames / fps if fps > 0 else 0.0

        return {
            "width": width,
            "height": height,
            "resolution": f"{width} × {height}",
            "fps": round(fps, 2),
            "total_frames": total_frames,
            "duration_sec": round(duration_sec, 2),
            "duration_formatted": f"{int(duration_sec // 60):02d}:{int(duration_sec % 60):02d}",
        }

    def pause(self) -> None:
        """Pause video processing loop."""
        self._is_paused = True

    def resume(self) -> None:
        """Resume video processing loop."""
        self._is_paused = False

    def stop(self) -> None:
        """Halt video processing."""
        self._is_stopped = True

    def process_video(
        self,
        input_path: str,
        output_path: str,
        enhancement_strength: float = 1.0,
        noise_reduction: float = 0.0,
        brightness: float = 0.0,
        contrast: float = 1.0,
        color_preservation: float = 1.0,
        progress_callback: Optional[Callable[[Dict[str, object]], None]] = None,
        max_frames: Optional[int] = None,
    ) -> Dict[str, object]:
        """
        Execute frame-by-frame enhancement on video.
        
        Args:
            input_path: Path to source low-light video.
            output_path: Target destination path for enhanced video.
            progress_callback: Optional function invoked after each frame with live telemetry.
            max_frames: Optional frame limit (for testing or fast previews).
            
        Returns:
            Dictionary containing processing summary and file paths.
        """
        self._is_stopped = False
        self._is_paused = False
        self.performance_monitor.reset(self.model.device_name)

        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Source video not found: {input_path}")

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {input_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        input_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if input_fps <= 0 or np.isnan(input_fps):
            input_fps = 30.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames is not None and max_frames > 0:
            total_frames = min(total_frames, max_frames)

        self.performance_monitor.set_resolution(width, height)

        # Setup VideoWriter with reliable cross-platform codec
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, input_fps, (width, height))

        if not writer.isOpened():
            # Fallback codec
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            writer = cv2.VideoWriter(output_path, fourcc, input_fps, (width, height))

        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not initialize video writer for path: {output_path}")

        frame_idx = 0
        overall_start_time = time.perf_counter()

        try:
            while cap.isOpened():
                if self._is_stopped:
                    break

                while self._is_paused and not self._is_stopped:
                    time.sleep(0.05)

                ret, bgr_frame = cap.read()
                if not ret or bgr_frame is None:
                    break

                if max_frames and frame_idx >= max_frames:
                    break

                # Frame processing with precise high-resolution counter
                self.performance_monitor.start_frame()
                
                # Convert BGR to RGB for model processing
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                
                enhanced_rgb = self.model.enhance_frame(
                    rgb_frame=rgb_frame,
                    enhancement_strength=enhancement_strength,
                    noise_reduction=noise_reduction,
                    brightness=brightness,
                    contrast=contrast,
                    color_preservation=color_preservation,
                )

                # Convert enhanced RGB back to BGR for VideoWriter
                enhanced_bgr = cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2BGR)
                writer.write(enhanced_bgr)
                
                # End frame timing
                latency_ms = self.performance_monitor.end_frame()
                frame_idx += 1

                # Calculate live metrics
                elapsed_total = time.perf_counter() - overall_start_time
                avg_fps = (frame_idx / elapsed_total) if elapsed_total > 0 else 0.0
                curr_fps = self.performance_monitor.get_current_fps()
                progress_pct = (frame_idx / total_frames) if total_frames > 0 else 0.0
                
                # Estimated time remaining
                remaining_frames = max(0, total_frames - frame_idx)
                eta_seconds = (remaining_frames / avg_fps) if avg_fps > 0 else 0.0

                if progress_callback is not None:
                    telemetry = {
                        "progress": min(1.0, progress_pct),
                        "frames_processed": frame_idx,
                        "total_frames": total_frames,
                        "current_frame": frame_idx,
                        "average_fps": round(avg_fps, 1),
                        "current_fps": round(curr_fps, 1),
                        "frame_latency_ms": round(latency_ms, 2),
                        "elapsed_seconds": round(elapsed_total, 1),
                        "eta_seconds": round(eta_seconds, 1),
                        "sample_original_rgb": rgb_frame,
                        "sample_enhanced_rgb": enhanced_rgb,
                    }
                    progress_callback(telemetry)

        finally:
            cap.release()
            writer.release()

        summary = self.performance_monitor.get_summary()
        summary["output_path"] = output_path
        summary["input_path"] = input_path
        summary["total_frames_target"] = total_frames
        summary["completed"] = not self._is_stopped
        return summary
