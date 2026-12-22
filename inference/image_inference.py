"""
Static image inference pipeline.
Processes individual images, measures precise execution latency,
calculates verified quality metrics when reference images are provided,
and formats comprehensive result payloads.
"""

import os
import time
from typing import Dict, Optional, Tuple, Union
import numpy as np
from PIL import Image

from models.enhancement_model import LowLightEnhancementModel
from preprocessing.image_preprocessing import validate_image
from utils.metrics import calculate_psnr, calculate_ssim, format_metric_display


def process_static_image(
    model: LowLightEnhancementModel,
    input_image: Union[str, np.ndarray, Image.Image],
    reference_image: Optional[Union[str, np.ndarray, Image.Image]] = None,
    enhancement_strength: float = 1.0,
    noise_reduction: float = 0.0,
    brightness: float = 0.0,
    contrast: float = 1.0,
    color_preservation: float = 1.0,
) -> Dict[str, object]:
    """
    Execute end-to-end static image enhancement pipeline.
    
    Returns structured dictionary containing:
    - original_rgb
    - enhanced_rgb
    - resolution (width, height)
    - channels
    - processing_time_seconds
    - latency_ms
    - psnr_display
    - ssim_display
    - psnr_raw
    - ssim_raw
    - engine_info
    """
    # 1. Validation
    valid, rgb_input, err_msg = validate_image(input_image)
    if not valid or rgb_input is None:
        raise ValueError(f"Input image invalid: {err_msg}")

    h, w, c = rgb_input.shape

    # 2. Timing and Inference
    start_time = time.perf_counter()
    enhanced_rgb = model.enhance_frame(
        rgb_frame=rgb_input,
        enhancement_strength=enhancement_strength,
        noise_reduction=noise_reduction,
        brightness=brightness,
        contrast=contrast,
        color_preservation=color_preservation,
    )
    elapsed_seconds = time.perf_counter() - start_time
    latency_ms = elapsed_seconds * 1000.0

    # 3. Ground truth reference evaluation (Strictly authentic)
    psnr_val: Optional[float] = None
    ssim_val: Optional[float] = None

    if reference_image is not None:
        ref_valid, ref_rgb, _ = validate_image(reference_image)
        if ref_valid and ref_rgb is not None:
            if ref_rgb.shape == enhanced_rgb.shape:
                psnr_val = calculate_psnr(ref_rgb, enhanced_rgb)
                ssim_val = calculate_ssim(ref_rgb, enhanced_rgb)

    status = model.get_status()

    return {
        "original_rgb": rgb_input,
        "enhanced_rgb": enhanced_rgb,
        "resolution": (w, h),
        "channels": c,
        "processing_time_seconds": round(elapsed_seconds, 4),
        "latency_ms": round(latency_ms, 2),
        "psnr_raw": psnr_val,
        "ssim_raw": ssim_val,
        "psnr_display": format_metric_display(psnr_val, "dB"),
        "ssim_display": format_metric_display(ssim_val),
        "engine_name": status["engine_name"],
        "status_label": status["status_label"],
        "device": status["device"],
    }
