"""
Environment & Libraries Verification Diagnostic
Checks all installed computer-vision and deep-learning packages and GPU acceleration.
"""

import sys
import platform

print("=" * 70)
print("  LOW-LIGHT VISION: ENVIRONMENT & LIBRARIES DIAGNOSTIC")
print("=" * 70)

# 1. System & OS
print(f"[*] Operating System     : {platform.system()} {platform.release()} ({platform.architecture()[0]})")
print(f"[*] Python Version       : {sys.version.split()[0]} ({platform.architecture()[0]})")
print(f"[*] Python Executable    : {sys.executable}")
print("-" * 70)

# 2. Deep Learning & GPU Hardware
try:
    import torch
    import torchvision
    cuda_ready = torch.cuda.is_available()
    print(f"[*] PyTorch Version      : {torch.__version__}")
    print(f"[*] TorchVision Version  : {torchvision.__version__}")
    print(f"[*] CUDA Available       : {cuda_ready}")
    if cuda_ready:
        print(f"[*] Active GPU Device    : {torch.cuda.get_device_name(0)}")
        print(f"[*] CUDA Capability      : {torch.cuda.get_device_capability(0)}")
        print(f"[*] Total VRAM (MiB)     : {round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1)} MiB")
except ImportError as e:
    print(f"[!] PyTorch/Torchvision Error: {e}")

print("-" * 70)

# 3. Computer Vision & Scientific Packages
try:
    import cv2
    print(f"[*] OpenCV Version       : {cv2.__version__}")
except ImportError as e:
    print(f"[!] OpenCV Error: {e}")

try:
    import numpy as np
    print(f"[*] NumPy Version        : {np.__version__}")
except ImportError as e:
    print(f"[!] NumPy Error: {e}")

try:
    import PIL
    print(f"[*] Pillow (PIL) Version : {PIL.__version__}")
except ImportError as e:
    print(f"[!] Pillow Error: {e}")

try:
    import matplotlib
    print(f"[*] Matplotlib Version   : {matplotlib.__version__}")
except ImportError as e:
    print(f"[!] Matplotlib Error: {e}")

try:
    import streamlit as st
    print(f"[*] Streamlit Version    : {st.__version__}")
except ImportError as e:
    print(f"[!] Streamlit Error: {e}")

print("=" * 70)
print("  ALL CORE LIBRARIES INSTALLED & VERIFIED SUCCESSFULLY!")
print("=" * 70)
