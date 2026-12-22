# LOW-LIGHT VISION
### Real-Time Image and Video Enhancement in Low-Illumination Environments

[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2Bcu128-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/NVIDIA-CUDA_12.8-76B900.svg?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.0.0-5C3EE8.svg?logo=opencv)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Interface-Streamlit-FF4B4B.svg?logo=streamlit)](https://streamlit.io/)

---

## 1. Overview & Problem Definition

Capturing images and video feeds in low-illumination environments introduces severe visual degradation:
* Extreme dynamic range compression and loss of fine spatial structures.
* High levels of non-Gaussian noise amplified in low-light shadow regions.
* Severe chromatic distortion and color desaturation.
* Inadequate signal-to-noise ratio (SNR) for downstream vision tasks (object detection, tracking, surveillance).

**LOW-LIGHT VISION** is an end-to-end computer-vision platform engineered to recover visibility, contrast, and color fidelity in extreme low-light scenes in real time. Built upon high-performance Convolutional Neural Network (CNN) principles, the system processes static images, pre-recorded video sequences, and live camera streams with hardware-accelerated throughput on modern NVIDIA GPUs.

---

## 2. Key Objectives & Features

* **Static Image Enhancement**: Multi-format image restoration (JPEG, PNG, WEBP) featuring adjustable enhancement strength, edge-preserving bilateral denoising, contrast refinement, and authentic PSNR/SSIM evaluation against ground-truth references.
* **Video Enhancement**: Frame-by-frame deep neural video processing supporting MP4, AVI, MOV, and MKV with live telemetry (current FPS, average FPS, frame latency, progress, and remaining time estimation).
* **Real-Time Camera Enhancement**: Low-latency live webcam and industrial video capture enhancement with sub-35ms inference latency on NVIDIA RTX 3050 GPUs.
* **Dual-Engine Architecture**: Seamless decoupling between deep CNN inference (Zero-DCE curve estimation) and an adaptive classical computer-vision fallback engine (CLAHE + adaptive gamma correction + bilateral filtering).
* **Zero Synthesized Metrics**: Every reported metric (FPS, frame latency, PSNR, SSIM) is strictly computed from high-precision hardware clocks (`time.perf_counter()`) and verified pixel data.
* **Modern AI Laboratory UI**: Professional dark research laboratory interface built with Streamlit.

---

## 3. System Architecture & Modular Design

```
Majorpro/
│
├── app.py                     # Streamlit research laboratory interface & control hub
├── requirements.txt           # Production environment dependencies
├── README.md                  # System architecture and technical documentation
│
├── models/                    # Model definition and engine abstraction
│   ├── __init__.py
│   └── enhancement_model.py  # Zero-DCE CNN, Fallback Engine, and unified abstraction
│
├── inference/                 # Modular execution pipelines
│   ├── __init__.py
│   ├── image_inference.py     # Static image processing and verified metric evaluation
│   ├── video_inference.py     # Batch and streaming video processing with VideoWriter
│   └── realtime_inference.py  # Live camera capture loop with DirectShow backend
│
├── preprocessing/             # Transformation and normalization
│   ├── __init__.py
│   └── image_preprocessing.py # Validation, color spaces (RGB/BGR/LAB), tensor formatting
│
├── utils/                     # Telemetry and scientific verification
│   ├── __init__.py
│   ├── performance.py         # Rolling FPS, latency tracker, session logs
│   └── metrics.py             # Mathematically verified PSNR and SSIM
│
├── assets/                    # Static UI media and calibrated test samples
├── checkpoints/               # Calibrated PyTorch neural network checkpoints
├── uploads/                   # Staged input media
└── outputs/                   # Exported enhanced media outputs
```

---

## 4. Convolutional Network Formulation

The neural enhancement pipeline is powered by **Zero-Reference Deep Curve Estimation (Zero-DCE)**:

### High-Order Curve Estimation
Rather than directly mapping dark pixels to bright pixels (which frequently induces over-saturation, color shifts, and severe noise amplification), the CNN treats low-light enhancement as a task of estimating high-order, pixel-wise curve parameter maps.

For each pixel coordinate $x$, the recursive formulation across $n \in [1, N]$ iterations ($N=8$) is defined as:

$$LE_n(x) = LE_{n-1}(x) + \mathcal{A}_n(x) \cdot LE_{n-1}(x) \cdot (1 - LE_{n-1}(x))$$

Where:
* $LE_0(x)$ is the normalized input image in range $[0.0, 1.0]$.
* $\mathcal{A}_n(x) \in [-1.0, 1.0]$ represents the dynamic parameter map estimated by the convolutional network for iteration $n$.
* The term $LE_{n-1}(x) \cdot (1 - LE_{n-1}(x))$ acts as a self-limiting regularizer that prevents overexposure in already bright regions.

### Symmetrical Skip Connections
The network consists of 7 symmetrical convolutional layers ($3 \times 3$ kernels, 32 feature channels) with cross-layer skip connections. It operates on full-resolution feature maps without spatial downsampling, strictly preserving fine edge structures, textural details, and spatial resolution.

---

## 5. Development Fallback Engine

When CNN weights are not loaded or when running on ultra-low-power embedded targets, the application gracefully activates the **Development Fallback Engine**:
* **Luminance Separation**: Transforms RGB inputs into the CIELAB color space to decouple lightness ($L^*$) from chrominance ($a^*, b^*$).
* **Scene-Adaptive Gamma**: Dynamically computes optimal gamma expansion exponents $\gamma = f(\mu_L)$ from the input image's mean luminance.
* **Contrast Limited Adaptive Histogram Equalization (CLAHE)**: Operates locally on gamma-corrected luminance blocks to prevent contrast overshooting.
* **Bilateral Edge-Preserving Denoising**: Smooths amplified low-frequency noise while preserving high-gradient boundary edges.

The interface explicitly marks this mode as `DEVELOPMENT FALLBACK` to maintain transparency.

---

## 6. Installation & Environment Setup

### Prerequisites
* **Operating System**: Windows 10/11 (64-bit), Linux (x86_64), or macOS.
* **Python**: Python 3.10 to 3.14 (64-bit).
* **GPU Acceleration**: NVIDIA GeForce RTX series or GTX 16-series with CUDA support.

### Step 1: Environment Activation
```powershell
# Navigate to the project root
cd c:\Majorpro

# Activate the virtual environment
.\.venv\Scripts\Activate.ps1
```

### Step 2: Install Core Dependencies
```powershell
pip install -r requirements.txt
```

*For NVIDIA CUDA GPU acceleration, ensure PyTorch is installed with CUDA wheels:*
```powershell
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

---

## 7. Launching the Application

Run the Streamlit control platform:
```powershell
streamlit run app.py
```

The system will initialize hardware acceleration, load the calibrated Zero-DCE checkpoint, and open the dark laboratory dashboard in your default browser at `http://localhost:8501`.

---

## 8. Usage Workflows

### 1. Static Image Workflow
1. Navigate to **Image Enhancement** from the sidebar.
2. Upload a low-light capture or select a calibrated sample scene.
3. Adjust the parameter sliders (Enhancement Strength, Noise Reduction, Contrast Factor).
4. *(Optional)* Upload a ground-truth reference image to view verified PSNR (dB) and SSIM scores.
5. Click **⚡ ENHANCE IMAGE** to inspect side-by-side results and export the output via **DOWNLOAD ENHANCED IMAGE**.

### 2. Recorded Video Workflow
1. Navigate to **Video Enhancement**.
2. Upload an MP4, AVI, MOV, or MKV video file.
3. Configure processing parameters and optional frame limit for fast previews.
4. Click **▶ START PROCESSING** to track real-time frame progress, rolling FPS, and latency metrics.
5. Download the reconstructed enhanced video in standard MP4 format.

### 3. Real-Time Camera Workflow
1. Navigate to **Real-Time Camera**.
2. Select your connected camera device index (default: Index 0).
3. Click **▶ START CAMERA** for live continuous side-by-side enhancement or **📸 CAPTURE FRAME** for single-shot enhancement.
4. Monitor live rolling FPS, inference latency, and hardware compute device status on the real-time HUD.

---

## 9. Performance Benchmark Summary

*Benchmarked on NVIDIA GeForce RTX 3050 6GB Laptop GPU (Driver 581.95, CUDA 12.8 / 13.0)*:

| Resolution | Compute Device | Pipeline Stage | Frame Latency | Throughput |
| :--- | :--- | :--- | :--- | :--- |
| **640 × 480** (VGA) | NVIDIA RTX 3050 | Zero-DCE CNN | **16.5 ms** | **~60.6 FPS** |
| **1280 × 720** (HD) | NVIDIA RTX 3050 | Zero-DCE CNN | **32.5 ms** | **~30.8 FPS** |
| **640 × 480** (VGA) | Intel RaptorLake CPU | Fallback Engine | **28.2 ms** | **~35.4 FPS** |

---

## 10. Model Integration & Custom Training

To integrate custom trained model weights:
1. Export your trained PyTorch state dictionary to a `.pt` or `.pth` file.
2. Place the weights file inside the `checkpoints/` directory.
3. Open the **System** page in the dashboard.
4. Enter the path to your custom checkpoint and click **APPLY CHECKPOINT**.

The engine will validate tensor layer keys, reload the network onto the active GPU, and update the status indicator to `CNN MODEL LOADED`.
