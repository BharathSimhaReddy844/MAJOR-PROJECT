"""
Image preprocessing, validation, normalization, and post-processing pipeline.
Handles color space conversions, tensor conversions, dynamic range scaling,
and user-controlled refinement parameters.
"""

from typing import Optional, Tuple, Union
import numpy as np
import cv2
import torch
from PIL import Image


def validate_image(image_input: Union[str, np.ndarray, Image.Image]) -> Tuple[bool, Optional[np.ndarray], str]:
    """
    Validate and convert any input image into a standardized RGB numpy uint8 array.
    
    Args:
        image_input: File path, numpy array, or PIL Image
        
    Returns:
        (is_valid, rgb_array, message)
    """
    try:
        if isinstance(image_input, str):
            # Load from path
            bgr = cv2.imread(image_input, cv2.IMREAD_COLOR)
            if bgr is None:
                return False, None, f"Failed to decode image from path: {image_input}"
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return True, rgb, "Valid image path"

        elif isinstance(image_input, Image.Image):
            rgb = np.array(image_input.convert("RGB"))
            return True, rgb, "Valid PIL image"

        elif isinstance(image_input, np.ndarray):
            if image_input.size == 0:
                return False, None, "Empty image array"

            if len(image_input.shape) == 2:
                # Grayscale to RGB
                rgb = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
            elif len(image_input.shape) == 3 and image_input.shape[2] == 4:
                # RGBA to RGB
                rgb = cv2.cvtColor(image_input, cv2.COLOR_RGBA2RGB)
            elif len(image_input.shape) == 3 and image_input.shape[2] == 3:
                rgb = image_input.copy()
            else:
                return False, None, f"Unsupported channel dimension: {image_input.shape}"

            if rgb.dtype != np.uint8:
                if rgb.max() <= 1.0:
                    rgb = (rgb * 255.0).clip(0, 255).astype(np.uint8)
                else:
                    rgb = rgb.clip(0, 255).astype(np.uint8)

            return True, rgb, "Valid numpy image array"

        else:
            return False, None, f"Unsupported input type: {type(image_input)}"

    except Exception as e:
        return False, None, f"Validation error: {str(e)}"


def resize_preserving_aspect_ratio(
    image: np.ndarray,
    max_dimension: int = 1280
) -> Tuple[np.ndarray, float]:
    """
    Resize image if its dimensions exceed max_dimension, preserving aspect ratio.
    Essential for real-time video/webcam throughput while maintaining visual structure.
    
    Returns:
        (resized_image, scale_factor)
    """
    h, w = image.shape[:2]
    longest_edge = max(h, w)

    if longest_edge <= max_dimension:
        return image, 1.0

    scale = max_dimension / float(longest_edge)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    # Ensure even dimensions for video codecs
    new_w = new_w - (new_w % 2)
    new_h = new_h - (new_h % 2)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def preprocess_for_inference(
    rgb_image: np.ndarray,
    device: torch.device = torch.device("cpu")
) -> torch.Tensor:
    """
    Convert RGB uint8 array [0, 255] into normalized PyTorch NCHW float32 tensor [0.0, 1.0].
    
    Args:
        rgb_image: (H, W, 3) numpy array uint8
        device: torch.device (CUDA or CPU)
        
    Returns:
        torch.Tensor of shape (1, 3, H, W)
    """
    normalized = rgb_image.astype(np.float32) / 255.0
    # HWC to CHW
    tensor = torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)


def postprocess_tensor(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert enhanced PyTorch NCHW float tensor [0.0, 1.0] back to RGB numpy uint8 [0, 255].
    
    Args:
        tensor: (1, 3, H, W) or (3, H, W) torch tensor
        
    Returns:
        (H, W, 3) numpy array uint8
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)

    # Detach, move to CPU, convert to numpy
    arr = tensor.detach().cpu().permute(1, 2, 0).numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return arr


def apply_controls(
    enhanced_rgb: np.ndarray,
    original_rgb: np.ndarray,
    enhancement_strength: float = 1.0,
    noise_reduction: float = 0.0,
    brightness: float = 0.0,
    contrast: float = 1.0,
    color_preservation: float = 1.0,
) -> np.ndarray:
    """
    Fine-tune enhanced image using user controls:
    - Enhancement Strength: alpha blend between original and enhanced [0.0, 1.0]
    - Noise Reduction: bilateral filtering [0.0, 1.0]
    - Brightness: linear offset [-50, +50]
    - Contrast: multiplier [0.5, 2.0]
    - Color Preservation: saturation adjustment in HSV space [0.0, 2.0]
    """
    output = enhanced_rgb.copy().astype(np.float32)

    # 1. Enhancement Strength (blend with original)
    if enhancement_strength < 1.0:
        orig = original_rgb.astype(np.float32)
        output = enhancement_strength * output + (1.0 - enhancement_strength) * orig

    # 2. Contrast & Brightness adjustment: output = contrast * output + brightness
    if contrast != 1.0 or brightness != 0.0:
        output = contrast * output + brightness
        output = np.clip(output, 0, 255)

    result_uint8 = output.astype(np.uint8)

    # 3. Noise Reduction (Bilateral filtering preserves sharp edges while smoothing dark shot noise)
    if noise_reduction > 0.05:
        diameter = int(3 + noise_reduction * 6)
        sigma_color = float(20.0 + noise_reduction * 60.0)
        sigma_space = float(10.0 + noise_reduction * 30.0)
        result_uint8 = cv2.bilateralFilter(result_uint8, diameter, sigma_color, sigma_space)

    # 4. Color Preservation / Saturation tuning
    if abs(color_preservation - 1.0) > 0.02:
        hsv = cv2.cvtColor(result_uint8, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * color_preservation, 0, 255)
        result_uint8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    return result_uint8
