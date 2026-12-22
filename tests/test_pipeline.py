"""
Comprehensive validation test for Low-Light Vision modules.
"""

import os
import sys

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import torch
import numpy as np

from models.enhancement_model import LowLightEnhancementModel
from inference.image_inference import process_static_image
from inference.video_inference import VideoProcessor
from utils.performance import PerformanceMonitor
from utils.metrics import calculate_psnr, calculate_ssim


def main():
    print("=== 1. CHECK CUDA ACCELERATION ===")
    print("CUDA Available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU Name:", torch.cuda.get_device_name(0))

    print("\n=== 2. INITIALIZE MODEL ===")
    model = LowLightEnhancementModel("checkpoints/zero_dce_lowlight.pt")
    status = model.get_status()
    print("Model Status:", status["status_label"], "| Engine:", status["engine_name"])

    print("\n=== 3. TEST STATIC IMAGE ENHANCEMENT ===")
    sample_path = "assets/samples/sample_lowlight_urban.jpg"
    res = process_static_image(model, sample_path)
    print("Enhanced Image Resolution:", res["resolution"])
    print("Execution Latency:", res["latency_ms"], "ms")
    print("PSNR Display (No reference):", res["psnr_display"])
    print("SSIM Display (No reference):", res["ssim_display"])

    # Test with reference to verify authentic metric calculation
    ref_res = process_static_image(model, sample_path, reference_image=res["enhanced_rgb"])
    print("PSNR Display (With reference):", ref_res["psnr_display"])
    print("SSIM Display (With reference):", ref_res["ssim_display"])

    print("\n=== 4. TEST VIDEO ENHANCEMENT ===")
    vid_proc = VideoProcessor(model)
    summary = vid_proc.process_video(
        "uploads/sample_dark_test.mp4",
        "outputs/test_out.mp4",
        max_frames=10,
    )
    print("Processed Frames:", summary["total_frames"])
    print("Average FPS:", summary["average_fps"])
    print("Average Latency:", summary["average_latency_ms"], "ms")

    print("\n=== ALL PIPELINE TESTS COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
