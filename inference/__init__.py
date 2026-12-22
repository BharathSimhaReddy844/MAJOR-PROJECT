"""
Inference pipelines for image, video, and real-time camera feeds.
"""

from .image_inference import process_static_image
from .video_inference import VideoProcessor
from .realtime_inference import CameraStreamProcessor

__all__ = ["process_static_image", "VideoProcessor", "CameraStreamProcessor"]
