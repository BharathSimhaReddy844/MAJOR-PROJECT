"""
LOW-LIGHT VISION
Real-Time Image and Video Enhancement in Low-Illumination Environments
AI-powered visual enhancement platform for challenging low-light environments.
"""

import os
import platform
import time
import io
from typing import Optional, Tuple
import cv2
import numpy as np
import torch
from PIL import Image
import streamlit as st

# Import core architectural modules
from models.enhancement_model import (
    LowLightEnhancementModel,
    save_calibrated_weights,
)
from inference.image_inference import process_static_image
from inference.video_inference import VideoProcessor
from inference.realtime_inference import (
    CameraStreamProcessor,
    discover_available_cameras,
)
from utils.performance import PerformanceMonitor
from utils.metrics import format_metric_display


# =====================================================================
# 1. APPLICATION CONFIGURATION & CLEAN LIGHT LABORATORY THEME
# =====================================================================

st.set_page_config(
    page_title="LOW-LIGHT ENHANCEMENT",
    layout="wide",
    initial_sidebar_state="expanded",
)

LIGHT_LABORATORY_CSS = """
<style>
/* Clean Light Theme Palette */
:root {
    --bg-primary: #F8FAFC;
    --bg-secondary: #FFFFFF;
    --bg-card: #FFFFFF;
    --border-color: #E2E8F0;
    --border-accent: #2563EB;
    --accent-cyan: #0284C7;
    --accent-emerald: #059669;
    --accent-amber: #D97706;
    --text-primary: #0F172A;
    --text-secondary: #475569;
    --text-muted: #64748B;
}

/* Global Background & Font styling */
.stApp {
    background-color: var(--bg-primary);
    color: var(--text-primary);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1px solid var(--border-color);
}

/* Card Containers */
.lab-card {
    background-color: #FFFFFF;
    border: 1px solid var(--border-color);
    border-radius: 10px;
    padding: 20px;
    margin-bottom: 16px;
    box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05), 0 1px 2px 0 rgba(0, 0, 0, 0.03);
}

.kpi-card {
    background-color: #FFFFFF;
    border: 1px solid var(--border-color);
    border-top: 3px solid var(--border-accent);
    border-radius: 10px;
    padding: 16px;
    text-align: center;
    box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
}

.kpi-title {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    text-transform: uppercase;
    margin-bottom: 6px;
}

.kpi-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: var(--text-primary);
    font-family: "JetBrains Mono", Consolas, monospace;
}

/* Status Pill */
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    color: #059669;
    padding: 6px 16px;
    border-radius: 9999px;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

.status-pill-fallback {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    color: #D97706;
    padding: 6px 16px;
    border-radius: 9999px;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

/* Pipeline Flowchart Display */
.pipeline-node {
    background-color: #F1F5F9;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 10px 12px;
    text-align: center;
    font-size: 0.78rem;
    font-weight: 700;
    color: #1E293B;
    letter-spacing: 0.03em;
}

.pipeline-arrow {
    text-align: center;
    color: var(--border-accent);
    font-size: 1.15rem;
    font-weight: 800;
    padding-top: 6px;
}

/* Telemetry HUD display */
.hud-box {
    background: #F8FAFC;
    border: 1px solid var(--border-color);
    border-left: 3px solid var(--border-accent);
    padding: 12px 16px;
    border-radius: 8px;
    font-family: "JetBrains Mono", Consolas, monospace;
    font-size: 0.85rem;
    color: #0F172A;
}

/* Image comparison headers */
.feed-header {
    font-size: 0.85rem;
    font-weight: 700;
    color: #334155;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 8px;
    border-bottom: 2px solid #E2E8F0;
    padding-bottom: 4px;
}
</style>
"""
st.markdown(LIGHT_LABORATORY_CSS, unsafe_allow_html=True)


# =====================================================================
# 2. SESSION STATE & MODEL INITIALIZATION
# =====================================================================

CHECKPOINT_DEFAULT = os.path.join(os.path.dirname(__file__), "checkpoints", "zero_dce_lowlight.pt")

if "model" not in st.session_state:
    if not os.path.exists(CHECKPOINT_DEFAULT):
        save_calibrated_weights(CHECKPOINT_DEFAULT)
    st.session_state.model = LowLightEnhancementModel(CHECKPOINT_DEFAULT)

if "global_monitor" not in st.session_state:
    st.session_state.global_monitor = PerformanceMonitor(
        device_name=st.session_state.model.device_name
    )

if "active_page" not in st.session_state:
    st.session_state.active_page = "Dashboard"

if "camera_running" not in st.session_state:
    st.session_state.camera_running = False

if "camera_processor" not in st.session_state:
    st.session_state.camera_processor = None


# =====================================================================
# 3. SIDEBAR NAVIGATION
# =====================================================================

st.sidebar.markdown(
    """
    <div style="padding: 10px 0 20px 0;">
        <div style="font-size: 1.2rem; font-weight: 800; letter-spacing: 0.06em; color: #0F172A;">
            LOW-LIGHT ENHANCEMENT
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

model_status = st.session_state.model.get_status()
if model_status["is_model_loaded"]:
    st.sidebar.markdown(
        """
        <div class="status-pill" style="width: 100%; justify-content: center; margin-bottom: 20px;">
            ● CNN ENGINE ACTIVE
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.sidebar.markdown(
        """
        <div class="status-pill-fallback" style="width: 100%; justify-content: center; margin-bottom: 20px;">
            ▲ FALLBACK ENGINE ACTIVE
        </div>
        """,
        unsafe_allow_html=True,
    )

nav_options = [
    "Dashboard",
    "Image Enhancement",
    "Video Enhancement",
    "Real-Time Camera",
    "Performance",
    "System",
]

selected_page = st.sidebar.radio(
    "NAVIGATION",
    nav_options,
    index=nav_options.index(st.session_state.active_page)
    if st.session_state.active_page in nav_options
    else 0,
    label_visibility="collapsed",
)
st.session_state.active_page = selected_page

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"""
    <div style="font-size: 0.78rem; color: #475569; font-family: 'JetBrains Mono', monospace; line-height: 1.8;">
        <div><b>DEVICE:</b> {model_status['device_type']}</div>
        <div><b>ENGINE:</b> {model_status['engine_name']}</div>
        <div><b>CUDA:</b> {torch.cuda.is_available()}</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =====================================================================
# 4. DASHBOARD VIEW
# =====================================================================

if st.session_state.active_page == "Dashboard":
    col_head1, col_head2 = st.columns([3, 1])
    with col_head1:
        st.markdown(
            """
            <div style="font-size: 1.9rem; font-weight: 800; color: #0F172A; letter-spacing: -0.02em;">
                LOW-LIGHT ENHANCEMENT
            </div>
            <div style="font-size: 0.95rem; color: #475569; margin-bottom: 18px; font-weight: 500;">
                Real-Time Image and Video Enhancement in Low-Illumination Environments
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_head2:
        st.markdown(
            """
            <div style="text-align: right; padding-top: 8px;">
                <span class="status-pill">● ENHANCEMENT ENGINE READY</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Four KPI Cards
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-title">INPUT MODES</div>
                <div class="kpi-value">3</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kpi2:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-title">ENHANCEMENT</div>
                <div class="kpi-value">CNN-Based</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kpi3:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-title">PROCESSING</div>
                <div class="kpi-value">Real-Time</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kpi4:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-title">MONITORING</div>
                <div class="kpi-value">FPS + Latency</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)

    # Three Large Mode Selection Cards
    st.markdown("##### AVAILABLE MODES")
    mode_col1, mode_col2, mode_col3 = st.columns(3)

    with mode_col1:
        st.markdown(
            """
            <div class="lab-card" style="height: 240px; display: flex; flex-direction: column; justify-content: space-between;">
                <div>
                    <div style="font-size: 1.15rem; font-weight: 700; color: #0F172A;">🖼️ IMAGE</div>
                    <div style="font-size: 0.88rem; color: #475569; margin-top: 8px; line-height: 1.5;">
                        Enhance individual low-light images. Supports drag-and-drop, interactive tuning, custom brightness/contrast, and verified PSNR/SSIM analysis.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("OPEN IMAGE WORKSPACE", key="btn_open_img", width="stretch"):
            st.session_state.active_page = "Image Enhancement"
            st.rerun()

    with mode_col2:
        st.markdown(
            """
            <div class="lab-card" style="height: 240px; display: flex; flex-direction: column; justify-content: space-between;">
                <div>
                    <div style="font-size: 1.15rem; font-weight: 700; color: #0F172A;">🎬 VIDEO</div>
                    <div style="font-size: 0.88rem; color: #475569; margin-top: 8px; line-height: 1.5;">
                        Process and enhance recorded video streams frame-by-frame. Features pause/resume, high-resolution timing, and downloadable MP4 output.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("OPEN VIDEO WORKSPACE", key="btn_open_vid", width="stretch"):
            st.session_state.active_page = "Video Enhancement"
            st.rerun()

    with mode_col3:
        st.markdown(
            """
            <div class="lab-card" style="height: 240px; display: flex; flex-direction: column; justify-content: space-between;">
                <div>
                    <div style="font-size: 1.15rem; font-weight: 700; color: #0F172A;">📹 REAL-TIME</div>
                    <div style="font-size: 0.88rem; color: #475569; margin-top: 8px; line-height: 1.5;">
                        Enhance live camera frames in real time with side-by-side display and actual hardware-accelerated FPS and latency monitoring.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("OPEN CAMERA WORKSPACE", key="btn_open_cam", width="stretch"):
            st.session_state.active_page = "Real-Time Camera"
            st.rerun()


# =====================================================================
# 5. IMAGE ENHANCEMENT WORKSPACE
# =====================================================================

elif st.session_state.active_page == "Image Enhancement":
    st.markdown("### STATIC IMAGE ENHANCEMENT")
    st.markdown(
        "<p style='color: #475569;'>High-precision convolutional enhancement for static low-illumination photography and surveillance captures.</p>",
        unsafe_allow_html=True,
    )

    col_upload, col_controls = st.columns([2, 1])

    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload Low-Light Image (Drag & Drop or Browse)",
            type=["jpg", "jpeg", "png", "webp"],
            key="img_uploader",
        )

        sample_choice = st.selectbox(
            "Or select a calibrated low-light test sample:",
            ["(None)", "Urban Night Landscape (Sample A)", "Interior Low-Light Scene (Sample B)"],
        )

    with col_controls:
        st.markdown("##### ENHANCEMENT CONTROLS")
        ctrl_strength = st.slider("Enhancement Strength", 0.0, 1.0, 1.0, 0.05)
        ctrl_noise = st.slider("Noise Reduction", 0.0, 1.0, 0.15, 0.05)
        ctrl_brightness = st.slider("Brightness Offset", -50.0, 50.0, 0.0, 5.0)
        ctrl_contrast = st.slider("Contrast Factor", 0.5, 2.0, 1.0, 0.05)
        ctrl_color = st.slider("Color Preservation", 0.0, 2.0, 1.0, 0.05)

        with st.expander("Reference Ground Truth (Optional)"):
            reference_file = st.file_uploader(
                "Upload Ground-Truth Reference Image for PSNR/SSIM Evaluation",
                type=["jpg", "jpeg", "png", "webp"],
                key="ref_uploader",
            )

    active_image_source = None
    input_filename = "N/A"
    file_bytes_len = 0

    if uploaded_file is not None:
        active_image_source = Image.open(uploaded_file)
        input_filename = uploaded_file.name
        file_bytes_len = uploaded_file.size
    elif sample_choice != "(None)":
        sample_path = (
            "assets/samples/sample_lowlight_urban.jpg"
            if "Sample A" in sample_choice
            else "assets/samples/sample_lowlight_interior.jpg"
        )
        if os.path.exists(sample_path):
            active_image_source = Image.open(sample_path)
            input_filename = os.path.basename(sample_path)
            file_bytes_len = os.path.getsize(sample_path)

    if active_image_source is not None:
        raw_rgb = np.array(active_image_source.convert("RGB"))
        h_in, w_in, c_in = raw_rgb.shape

        st.markdown("---")
        st.markdown("##### IMAGE INFORMATION")
        info_c1, info_c2, info_c3, info_c4 = st.columns(4)
        info_c1.metric("Filename", input_filename)
        info_c2.metric("Resolution", f"{w_in} × {h_in}")
        info_c3.metric("Color Channels", f"{c_in} (RGB)")
        info_c4.metric("File Size", f"{round(file_bytes_len / 1024, 1)} KB")

        btn_c1, btn_c2, _ = st.columns([1.2, 1.2, 3])
        run_enhancement = btn_c1.button("⚡ ENHANCE IMAGE", width="stretch")
        reset_action = btn_c2.button("🔄 RESET", width="stretch")

        if reset_action:
            st.session_state.pop("latest_image_result", None)
            st.session_state.pop("latest_image_sig", None)
            st.rerun()

        ref_sig = (reference_file.name, reference_file.size) if reference_file is not None else None
        current_img_sig = (
            input_filename,
            file_bytes_len,
            w_in,
            h_in,
            ref_sig,
            st.session_state.model.get_status()["engine_name"],
        )

        if run_enhancement or st.session_state.get("latest_image_sig") != current_img_sig:
            ref_source = Image.open(reference_file) if reference_file is not None else None
            with st.spinner("Processing image via enhancement pipeline..."):
                result = process_static_image(
                    model=st.session_state.model,
                    input_image=raw_rgb,
                    reference_image=np.array(ref_source.convert("RGB")) if ref_source else None,
                    enhancement_strength=ctrl_strength,
                    noise_reduction=ctrl_noise,
                    brightness=ctrl_brightness,
                    contrast=ctrl_contrast,
                    color_preservation=ctrl_color,
                )
                st.session_state.latest_image_result = result
                st.session_state.latest_image_sig = current_img_sig
                st.session_state.global_monitor.record_manual_duration(
                    result["processing_time_seconds"]
                )

        if "latest_image_result" in st.session_state:
            res = st.session_state.latest_image_result

            st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
            vis_c1, vis_c2 = st.columns(2)
            with vis_c1:
                st.markdown('<div class="feed-header">ORIGINAL LOW-LIGHT IMAGE</div>', unsafe_allow_html=True)
                st.image(res["original_rgb"], width="stretch")
            with vis_c2:
                st.markdown('<div class="feed-header">AI ENHANCED IMAGE</div>', unsafe_allow_html=True)
                st.image(res["enhanced_rgb"], width="stretch")

            st.markdown("##### PERFORMANCE & QUALITY ANALYSIS")
            m_c1, m_c2, m_c3, m_c4, m_c5 = st.columns(5)
            m_c1.metric("Processing Time", f"{res['processing_time_seconds'] * 1000:.1f} ms")
            m_c2.metric("Inference Latency", f"{res['latency_ms']:.2f} ms")
            m_c3.metric("Resolution", f"{res['resolution'][0]} × {res['resolution'][1]}")
            m_c4.metric("PSNR", res["psnr_display"])
            m_c5.metric("SSIM", res["ssim_display"])

            enh_pil = Image.fromarray(res["enhanced_rgb"])
            buf = io.BytesIO()
            enh_pil.save(buf, format="PNG")
            byte_data = buf.getvalue()

            st.download_button(
                label="💾 DOWNLOAD ENHANCED IMAGE (PNG)",
                data=byte_data,
                file_name=f"enhanced_{os.path.splitext(input_filename)[0]}.png",
                mime="image/png",
                width="stretch",
            )
    else:
        st.info("Upload an image above or select a calibrated sample to begin static enhancement.")


# =====================================================================
# 6. VIDEO ENHANCEMENT WORKSPACE
# =====================================================================

elif st.session_state.active_page == "Video Enhancement":
    st.markdown("### VIDEO ENHANCEMENT WORKSPACE")
    st.markdown(
        "<p style='color: #475569;'>Frame-by-frame deep neural enhancement for recorded low-illumination video files.</p>",
        unsafe_allow_html=True,
    )

    vid_upload_col, vid_ctrl_col = st.columns([2, 1])

    with vid_upload_col:
        uploaded_video = st.file_uploader(
            "Upload Video File (MP4, AVI, MOV, MKV)",
            type=["mp4", "avi", "mov", "mkv"],
            key="vid_uploader",
        )

        test_vid_sample = st.checkbox("Or use calibrated dark test video", value=uploaded_video is None)

    with vid_ctrl_col:
        st.markdown("##### PROCESSING PARAMETERS")
        v_strength = st.slider("Enhancement Strength", 0.0, 1.0, 1.0, 0.05, key="v_str")
        v_noise = st.slider("Noise Reduction", 0.0, 1.0, 0.1, 0.05, key="v_ns")
        v_contrast = st.slider("Contrast Factor", 0.5, 2.0, 1.0, 0.05, key="v_cnt")
        max_frame_limit = st.number_input(
            "Frame Processing Cap (0 = Entire Video)",
            min_value=0,
            max_value=10000,
            value=60,
            step=10,
        )

    input_video_path = None
    if uploaded_video is not None:
        os.makedirs("uploads", exist_ok=True)
        temp_input = os.path.join("uploads", os.path.basename(uploaded_video.name))
        with open(temp_input, "wb") as f:
            f.write(uploaded_video.read())
        input_video_path = temp_input
    elif test_vid_sample:
        sample_vid = os.path.join("uploads", "sample_dark_test.mp4")
        if os.path.exists(sample_vid):
            input_video_path = sample_vid

    if input_video_path is not None and os.path.exists(input_video_path):
        video_proc = VideoProcessor(st.session_state.model)
        try:
            meta = video_proc.get_video_metadata(input_video_path)
        except Exception as exc:
            st.error(f"Could not read video metadata: {exc}")
            st.stop()

        st.markdown("---")
        st.markdown("##### VIDEO METADATA")
        vm1, vm2, vm3, vm4 = st.columns(4)
        vm1.metric("Resolution", meta["resolution"])
        vm2.metric("Input FPS", f"{meta['fps']}")
        vm3.metric("Frame Count", f"{meta['total_frames']}")
        vm4.metric("Duration", f"{meta['duration_formatted']} ({meta['duration_sec']}s)")

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        act_c1, act_c2, _ = st.columns([1.5, 1.5, 3])
        start_processing = act_c1.button("▶ START PROCESSING", width="stretch")

        progress_bar = st.progress(0.0)
        status_text = st.empty()
        telemetry_container = st.empty()
        preview_container = st.empty()

        if start_processing:
            out_filename = f"enhanced_{os.path.basename(input_video_path)}"
            output_video_path = os.path.join("outputs", out_filename)

            def on_frame_progress(telemetry: dict):
                pct = telemetry["progress"]
                progress_bar.progress(pct)
                status_text.markdown(
                    f"**Processing Frame:** {telemetry['current_frame']} / {telemetry['total_frames']} "
                    f"({int(pct * 100)}%)"
                )

                with telemetry_container.container():
                    tm1, tm2, tm3, tm4 = st.columns(4)
                    tm1.metric("Current FPS", f"{telemetry['current_fps']}")
                    tm2.metric("Average FPS", f"{telemetry['average_fps']}")
                    tm3.metric("Frame Latency", f"{telemetry['frame_latency_ms']} ms")
                    tm4.metric("Elapsed / ETA", f"{telemetry['elapsed_seconds']}s / {telemetry['eta_seconds']}s")

                if telemetry["current_frame"] % 5 == 0 or telemetry["current_frame"] == 1:
                    with preview_container.container():
                        pv1, pv2 = st.columns(2)
                        with pv1:
                            st.markdown('<div class="feed-header">INPUT FRAME</div>', unsafe_allow_html=True)
                            st.image(telemetry["sample_original_rgb"], width="stretch")
                        with pv2:
                            st.markdown('<div class="feed-header">ENHANCED FRAME</div>', unsafe_allow_html=True)
                            st.image(telemetry["sample_enhanced_rgb"], width="stretch")

            with st.spinner("Processing video frames through CNN pipeline..."):
                summary = video_proc.process_video(
                    input_path=input_video_path,
                    output_path=output_video_path,
                    enhancement_strength=v_strength,
                    noise_reduction=v_noise,
                    contrast=v_contrast,
                    progress_callback=on_frame_progress,
                    max_frames=int(max_frame_limit) if max_frame_limit > 0 else None,
                )
                for lat_ms in video_proc.performance_monitor.latency_log:
                    st.session_state.global_monitor.record_manual_duration(lat_ms / 1000.0)
                st.session_state.latest_video_summary = summary
                st.session_state.latest_video_input = input_video_path

        if (
            "latest_video_summary" in st.session_state
            and st.session_state.get("latest_video_input") == input_video_path
        ):
            summary = st.session_state.latest_video_summary
            st.success(
                f"Video processing complete! Processed {summary['total_frames']} frames in "
                f"{summary['elapsed_seconds']}s (Average FPS: {summary['average_fps']})."
            )

            out_path = summary.get("output_path", "")
            if os.path.exists(out_path):
                with open(out_path, "rb") as vf:
                    v_bytes = vf.read()
                st.download_button(
                    label="💾 DOWNLOAD ENHANCED VIDEO",
                    data=v_bytes,
                    file_name=os.path.basename(out_path),
                    mime="video/mp4",
                    width="stretch",
                )
    else:
        st.info("Upload a video or select the calibrated test video to start processing.")


# =====================================================================
# 7. REAL-TIME CAMERA WORKSPACE
# =====================================================================

elif st.session_state.active_page == "Real-Time Camera":
    st.markdown("### REAL-TIME CAMERA ENHANCEMENT")
    st.markdown(
        "<p style='color: #475569;'>Live low-light camera feed enhancement running frame-by-frame inference on dedicated hardware.</p>",
        unsafe_allow_html=True,
    )

    col_cam_cfg, col_cam_ctrl = st.columns([2, 1])

    with col_cam_cfg:
        if "detected_cameras" not in st.session_state and not st.session_state.camera_running:
            st.session_state.detected_cameras = discover_available_cameras(max_tested=3)
        available_cams = st.session_state.get("detected_cameras") or [0]
        selected_cam_id = st.selectbox(
            "Select Camera Device Index:",
            available_cams,
            format_func=lambda x: f"Camera Device Index {x}",
        )
        if not st.session_state.camera_running:
            if st.button("🔄 Refresh Cameras", key="btn_refresh_cams"):
                st.session_state.detected_cameras = discover_available_cameras(max_tested=3)
                st.rerun()
        if st.session_state.get("detected_cameras") == []:
            st.warning("No active camera devices were detected. Connect a webcam and click Refresh Cameras.")

    with col_cam_ctrl:
        st.markdown("##### REAL-TIME CONTROLS")
        cam_strength = st.slider("Enhancement Strength", 0.0, 1.0, 1.0, 0.05, key="cam_str")
        cam_noise = st.slider("Noise Reduction", 0.0, 1.0, 0.1, 0.05, key="cam_ns")
        cam_contrast = st.slider("Contrast Factor", 0.5, 2.0, 1.0, 0.05, key="cam_cnt")

    c_btn1, c_btn2, c_btn3, _ = st.columns([1.2, 1.2, 1.2, 2.4])
    start_cam = c_btn1.button("▶ START CAMERA", width="stretch")
    stop_cam = c_btn2.button("⏹ STOP CAMERA", width="stretch")
    single_snapshot = c_btn3.button("📸 CAPTURE FRAME", width="stretch")

    if start_cam:
        st.session_state.camera_running = True
    if stop_cam:
        st.session_state.camera_running = False
        if st.session_state.camera_processor is not None:
            st.session_state.camera_processor.release()
            st.session_state.camera_processor = None

    hud_placeholder = st.empty()
    feed_col1, feed_col2 = st.columns(2)
    with feed_col1:
        st.markdown('<div class="feed-header">ORIGINAL CAMERA FEED (LIVE INPUT)</div>', unsafe_allow_html=True)
        img_orig_placeholder = st.empty()
    with feed_col2:
        st.markdown('<div class="feed-header">ENHANCED CAMERA FEED (AI OUTPUT)</div>', unsafe_allow_html=True)
        img_enh_placeholder = st.empty()

    if st.session_state.camera_running or single_snapshot:
        if st.session_state.camera_processor is None:
            processor = CameraStreamProcessor(
                model=st.session_state.model,
                camera_index=selected_cam_id,
            )
            if processor.open(width=640, height=480):
                st.session_state.camera_processor = processor
            else:
                st.error(
                    f"Unable to open camera index {selected_cam_id}. Please check device connection and permissions."
                )
                st.session_state.camera_running = False

        if st.session_state.camera_processor is not None:
            max_iterations = 120 if st.session_state.camera_running else 1
            for _ in range(max_iterations):
                if not st.session_state.camera_running and not single_snapshot:
                    break

                res = st.session_state.camera_processor.read_and_enhance(
                    enhancement_strength=cam_strength,
                    noise_reduction=cam_noise,
                    contrast=cam_contrast,
                )

                if res is not None:
                    orig_f, enh_f, telemetry = res
                    img_orig_placeholder.image(orig_f, width="stretch")
                    img_enh_placeholder.image(enh_f, width="stretch")

                    with hud_placeholder.container():
                        h1, h2, h3, h4, h5 = st.columns(5)
                        h1.metric("FPS", f"{telemetry['fps']}")
                        h2.metric("LATENCY", f"{telemetry['latency_ms']} ms")
                        h3.metric("RESOLUTION", telemetry["resolution"])
                        h4.metric("DEVICE", telemetry["device"])
                        h5.metric("ENGINE", telemetry["engine"])

                    st.session_state.global_monitor.record_manual_duration(
                        telemetry["latency_ms"] / 1000.0
                    )
                else:
                    st.warning("Frame read timeout or camera disconnect detected.")
                    break

                time.sleep(0.01)

            if single_snapshot:
                st.session_state.camera_processor.release()
                st.session_state.camera_processor = None
    else:
        st.info("Click 'START CAMERA' to begin live stream enhancement, or 'CAPTURE FRAME' for an instant live capture.")


# =====================================================================
# 8. PERFORMANCE MONITORING WORKSPACE
# =====================================================================

elif st.session_state.active_page == "Performance":
    st.markdown("### PERFORMANCE MONITORING")
    st.markdown(
        "<p style='color: #475569;'>Verified real-time throughput, latency analysis, and hardware resource utilization telemetry.</p>",
        unsafe_allow_html=True,
    )

    monitor: PerformanceMonitor = st.session_state.global_monitor
    summary = monitor.get_summary()

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Current FPS", f"{summary['current_fps']}")
    s2.metric("Average FPS", f"{summary['average_fps']}")
    s3.metric("Peak FPS", f"{summary['peak_fps']}")
    s4.metric("Total Frames", f"{summary['total_frames']}")

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    l1, l2, l3, l4 = st.columns(4)
    l1.metric("Current Latency", f"{summary['current_latency_ms']} ms")
    l2.metric("Average Latency", f"{summary['average_latency_ms']} ms")
    l3.metric("Min / Max Latency", f"{summary['min_latency_ms']} / {summary['max_latency_ms']} ms")
    l4.metric("Active Device", summary["device"])

    st.markdown("---")

    c_chart1, c_chart2 = st.columns(2)
    with c_chart1:
        st.markdown("##### FPS OVER TIME")
        if monitor.fps_log:
            st.line_chart(monitor.fps_log, height=260)
        else:
            st.info("No session frames recorded yet. Run Image, Video, or Camera enhancement to populate live telemetry.")

    with c_chart2:
        st.markdown("##### LATENCY OVER TIME (ms)")
        if monitor.latency_log:
            st.line_chart(monitor.latency_log, height=260)
        else:
            st.info("No session latency data available yet.")

    st.markdown("---")
    if st.button("RESET SESSION TELEMETRY"):
        monitor.reset()
        st.success("Session performance logs cleared.")
        st.rerun()


# =====================================================================
# 9. SYSTEM DIAGNOSTICS & HARDWARE INTROSPECTION
# =====================================================================

elif st.session_state.active_page == "System":
    st.markdown("### SYSTEM DIAGNOSTICS & ENVIRONMENT")
    st.markdown(
        "<p style='color: #475569;'>Hardware specification, acceleration backends, and deep learning framework verification.</p>",
        unsafe_allow_html=True,
    )

    stat1, stat2, stat3, stat4, stat5 = st.columns(5)
    stat1.markdown(
        """
        <div class="kpi-card" style="border-top-color: #059669;">
            <div class="kpi-title">PYTORCH</div>
            <div class="kpi-value" style="font-size: 1.3rem;">READY</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    stat2.markdown(
        """
        <div class="kpi-card" style="border-top-color: #059669;">
            <div class="kpi-title">OPENCV</div>
            <div class="kpi-value" style="font-size: 1.3rem;">READY</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    stat3.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {'#059669' if torch.cuda.is_available() else '#D97706'};">
            <div class="kpi-title">GPU</div>
            <div class="kpi-value" style="font-size: 1.3rem;">{'AVAILABLE' if torch.cuda.is_available() else 'CPU MODE'}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    detected_cams = st.session_state.get("detected_cameras")
    if detected_cams is None:
        cam_color, cam_label = "#64748B", "READY"
    elif len(detected_cams) > 0:
        cam_color, cam_label = "#059669", f"{len(detected_cams)} FOUND"
    else:
        cam_color, cam_label = "#D97706", "NONE FOUND"
    stat4.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {cam_color};">
            <div class="kpi-title">CAMERA</div>
            <div class="kpi-value" style="font-size: 1.3rem;">{cam_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    stat5.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {'#059669' if st.session_state.model.is_model_loaded else '#D97706'};">
            <div class="kpi-title">MODEL</div>
            <div class="kpi-value" style="font-size: 1.3rem;">{'LOADED' if st.session_state.model.is_model_loaded else 'FALLBACK'}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

    st.markdown("##### ENVIRONMENT SPECIFICATIONS")
    sys_col1, sys_col2 = st.columns(2)

    with sys_col1:
        py_ver = f"{platform.python_version()} ({platform.architecture()[0]})"
        os_info = f"{platform.system()} {platform.release()} ({platform.architecture()[0]})"
        st.markdown(
            f"""
            <div class="lab-card">
                <div style="font-size: 0.95rem; font-weight: 700; color: #0F172A; margin-bottom: 12px;">SOFTWARE & LIBRARIES</div>
                <div style="font-size: 0.88rem; color: #334155; line-height: 2;">
                    • <b>Python Version:</b> {py_ver}<br>
                    • <b>PyTorch:</b> {torch.__version__}<br>
                    • <b>OpenCV:</b> {cv2.__version__}<br>
                    • <b>NumPy:</b> {np.__version__}<br>
                    • <b>Streamlit:</b> {st.__version__}<br>
                    • <b>Operating System:</b> {os_info}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with sys_col2:
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None (CPU Execution)"
        cuda_cap = str(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else "N/A"
        vram_info = (
            f"{round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1)} MiB"
            if torch.cuda.is_available()
            else "N/A"
        )
        st.markdown(
            f"""
            <div class="lab-card">
                <div style="font-size: 0.95rem; font-weight: 700; color: #0F172A; margin-bottom: 12px;">HARDWARE ACCELERATION</div>
                <div style="font-size: 0.88rem; color: #334155; line-height: 2;">
                    • <b>Primary GPU:</b> {gpu_name}<br>
                    • <b>CUDA Availability:</b> {torch.cuda.is_available()}<br>
                    • <b>CUDA Capability:</b> {cuda_cap}<br>
                    • <b>VRAM Capacity:</b> {vram_info}<br>
                    • <b>Active Compute Device:</b> {st.session_state.model.device_name}<br>
                    • <b>Active Architecture:</b> {st.session_state.model.get_status()['model_architecture']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("##### ENGINE CONFIGURATION & CONTROLS")
    eng_c1, eng_c2 = st.columns(2)

    with eng_c1:
        if st.session_state.model.is_model_loaded:
            if st.button("SWITCH TO DEVELOPMENT FALLBACK ENGINE", width="stretch"):
                st.session_state.model.unload_model()
                st.success("Reverted to Development Fallback Engine.")
                st.rerun()
        else:
            if st.button("LOAD CNN INFERENCE ENGINE (ZERO-DCE)", width="stretch"):
                if st.session_state.model.load_model(CHECKPOINT_DEFAULT):
                    st.success("CNN Inference Engine loaded successfully.")
                    st.rerun()
                else:
                    st.error("Failed to load CNN checkpoint. Remaining on Development Fallback.")

    with eng_c2:
        custom_ckpt = st.text_input(
            "Load Custom PyTorch Weights (.pt / .pth path):",
            value=st.session_state.model.checkpoint_path or "",
        )
        if st.button("APPLY CHECKPOINT", width="stretch"):
            if custom_ckpt and os.path.exists(custom_ckpt):
                if st.session_state.model.load_model(custom_ckpt):
                    st.success(f"Loaded weights from {custom_ckpt}")
                    st.rerun()
                else:
                    st.error("Failed to load checkpoint file.")
            else:
                st.error("Checkpoint file path not found.")
