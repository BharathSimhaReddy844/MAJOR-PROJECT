"""
Image quality evaluation metrics module.
Calculates mathematically exact PSNR and SSIM only when a valid reference ground-truth is available.
Never synthesizes, fakes, or invents metrics when ground truth is absent.
"""

from typing import Optional, Tuple
import numpy as np
import cv2


def calculate_psnr(image_true: np.ndarray, image_test: np.ndarray) -> Optional[float]:
    """
    Calculate Peak Signal-to-Noise Ratio (PSNR) between ground-truth reference and enhanced image.
    
    Formula:
        PSNR = 10 * log10(MAX_I^2 / MSE)
        
    Args:
        image_true: Reference ground-truth image (uint8 [0, 255] or float [0.0, 1.0])
        image_test: Enhanced image to evaluate
        
    Returns:
        PSNR in decibels (dB), or None if images cannot be compared.
    """
    if image_true is None or image_test is None:
        return None

    if image_true.shape != image_test.shape:
        # Cannot compute metrics without exact dimension match
        return None

    ref = image_true.astype(np.float64)
    target = image_test.astype(np.float64)

    # Determine dynamic range safely (avoid misclassifying dark uint8 images with max <= 1)
    if np.issubdtype(image_true.dtype, np.floating) and ref.max() <= 1.0 and target.max() <= 1.0:
        max_val = 1.0
    else:
        max_val = 255.0
    mse = np.mean((ref - target) ** 2)

    if mse == 0:
        return float("inf")

    psnr = 10.0 * np.log10((max_val ** 2) / mse)
    return float(round(psnr, 2))


def calculate_ssim(image_true: np.ndarray, image_test: np.ndarray) -> Optional[float]:
    """
    Calculate Mean Structural Similarity Index (SSIM) between reference and enhanced image.
    
    Implements Wang et al. formulation over luminance/RGB channels.
    
    Args:
        image_true: Reference ground-truth image
        image_test: Enhanced image to evaluate
        
    Returns:
        SSIM index in range [-1.0, 1.0] (typically [0, 1]), or None if unavailable.
    """
    if image_true is None or image_test is None:
        return None

    if image_true.shape != image_test.shape:
        return None

    # Gaussian SSIM window is 11x11; smaller images would yield empty slices / NaN
    if image_true.shape[0] < 11 or image_true.shape[1] < 11:
        return None

    # Normalize floating-point [0, 1] inputs to [0, 255] before uint8 conversion
    ref_arr = image_true.astype(np.float64)
    target_arr = image_test.astype(np.float64)
    if np.issubdtype(image_true.dtype, np.floating) and ref_arr.max() <= 1.0 and target_arr.max() <= 1.0:
        ref_arr = np.clip(ref_arr * 255.0, 0, 255)
        target_arr = np.clip(target_arr * 255.0, 0, 255)

    # Convert to grayscale for standard luminance SSIM or evaluate across channels
    if len(image_true.shape) == 3:
        ref_gray = cv2.cvtColor(np.clip(ref_arr, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
        target_gray = cv2.cvtColor(np.clip(target_arr, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
    else:
        ref_gray = ref_arr
        target_gray = target_arr

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(ref_gray, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(target_gray, -1, window)[5:-5, 5:-5]

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.filter2D(ref_gray ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(target_gray ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(ref_gray * target_gray, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    ssim_val = float(np.mean(ssim_map))
    return float(round(ssim_val, 4))


def format_metric_display(value: Optional[float], unit: str = "") -> str:
    """
    Safely format a metric value or return explicit 'Reference unavailable' string.
    Never invents or fabricates placeholder numbers.
    """
    if value is None:
        return "Reference unavailable"
    if value == float("inf"):
        return f"Inf {unit}".strip()
    return f"{value} {unit}".strip()
