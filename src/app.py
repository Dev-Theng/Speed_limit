import streamlit as st
import cv2
import tempfile
from ultralytics import YOLO
import json
import os
import base64
import time
from gtts import gTTS
from collections import deque, Counter
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(
    page_title="Traffic Speed Sign Detection",
    layout="wide"
)

# --------------------------------------------------
# Logo
# --------------------------------------------------
def load_logo_b64(path):
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except OSError:
        return None

logo_b64 = load_logo_b64(os.path.join("assets", "img", "logo.png"))
logo_html = (
    f"<img class='hero-logo' src='data:image/png;base64,{logo_b64}' alt='Logo' />"
    if logo_b64
    else ""
)

# --------------------------------------------------
# FORCE REMOVE SIDEBAR + FIX BACKGROUND + HIDE AUDIO BAR
# --------------------------------------------------
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

        :root {
            --bg-1: #f6efe7;
            --bg-2: #e7eefb;
            --ink-1: #0f172a;
            --ink-2: #5b6475;
            --accent: #ff7a18;
            --accent-2: #0ea5a8;
            --accent-3: #2563eb;
            --card: #ffffff;
            --card-2: #f8fafc;
            --border: #e2e8f0;
            --shadow: 0 18px 40px rgba(15, 23, 42, 0.12);
        }

        /* Completely hide sidebar */
        section[data-testid="stSidebar"] {
            display: none !important;
        }

        /* Clean editorial background */
        body, .stApp {
            background:
                radial-gradient(circle at 12% 8%, rgba(255, 122, 24, 0.16), transparent 34%),
                radial-gradient(circle at 86% 12%, rgba(37, 99, 235, 0.18), transparent 38%),
                repeating-linear-gradient(135deg, rgba(15, 23, 42, 0.04) 0 1px, transparent 1px 14px),
                linear-gradient(180deg, var(--bg-1) 0%, var(--bg-2) 100%) !important;
            color: var(--ink-1);
            font-family: "IBM Plex Sans", system-ui, -apple-system, sans-serif;
        }

        .block-container {
            max-width: 1240px;
            padding-top: 1.1rem;
            padding-bottom: 2.4rem;
        }

        /* Hero */
        .hero {
            background: linear-gradient(120deg, #0f172a 0%, #1e293b 40%, #0b1324 100%);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 20px;
            padding: 20px 24px;
            box-shadow: 0 22px 60px rgba(15, 23, 42, 0.35);
            margin-top: 50px;
            margin-bottom: 20px;
            position: relative;
            overflow: hidden;
        }
        .hero::after {
            content: "";
            position: absolute;
            inset: -40% -10% auto auto;
            height: 220px;
            width: 220px;
            background: radial-gradient(circle, rgba(255, 122, 24, 0.22), transparent 70%);
            pointer-events: none;
        }
        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.3px;
            text-transform: uppercase;
            color: #f8fafc;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.18);
        }
        .hero-row {
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .hero-logo {
            width: 56px;
            height: 56px;
            border-radius: 14px;
            object-fit: cover;
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.16);
            padding: 6px;
            box-shadow: 0 8px 18px rgba(0, 0, 0, 0.25);
        }
        .hero-grid {
            display: grid;
            grid-template-columns: 1.15fr 1fr;
            gap: 18px;
            align-items: center;
            position: relative;
            z-index: 1;
        }
        .hero-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 12px;
        }
        .hero-chip {
            display: inline-flex;
            align-items: center;
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            color: rgba(255, 255, 255, 0.82);
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.16);
        }

        /* Headline */
        .main-title {
            font-family: "Space Grotesk", sans-serif;
            font-size: 36px;
            font-weight: 700;
            color: #f8fafc;
            margin-top: 6px;
            margin-bottom: 6px;
            letter-spacing: 0.3px;
        }

        /* Subtitle */
        .sub-title {
            font-size: 16px;
            color: rgba(248, 250, 252, 0.72);
            margin-bottom: 2px;
        }

        /* Section chips */
        .section-chip { display: none; }

        /* Info card */
        .info-box {
            background-color: var(--card);
            color: var(--ink-1);
            padding: 16px;
            border-radius: 14px;
            border: 1px solid var(--border);
            font-size: 16px;
            box-shadow: var(--shadow);
            background: linear-gradient(140deg, rgba(255, 255, 255, 0.95), rgba(248, 250, 252, 0.95));
        }

        /* Detected result card */
        .detected-box {
            background-color: var(--card);
            color: var(--ink-1);
            padding: 16px;
            border-radius: 14px;
            border-left: 4px solid var(--accent);
            font-size: 16px;
            box-shadow: var(--shadow);
        }

        .stat-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 14px;
            margin: 8px 0 0;
        }
        .stat-card {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 16px;
            padding: 14px 16px;
            box-shadow: none;
        }
        .stat-label {
            font-size: 12px;
            color: rgba(248, 250, 252, 0.7);
            text-transform: uppercase;
            letter-spacing: 0.2px;
            margin-bottom: 6px;
        }
        .stat-value {
            font-size: 18px;
            font-weight: 700;
            color: #f8fafc;
        }

        /* Hide audio UI but keep sound */
        audio {
            display: none !important;
        }

        /* Video/result sizing */
        [data-testid="stImage"] img {
            width: 100% !important;
            height: 540px !important;
            object-fit: contain;
            border-radius: 16px;
            background: #0b1020;
        }

        /* File uploader styling */
        [data-testid="stFileUploader"] > label {
            font-weight: 600;
            color: var(--ink-1);
        }

        /* Soft panel for left column */
        .panel {
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 18px;
            box-shadow: var(--shadow);
            backdrop-filter: blur(6px);
        }

        .divider {
            height: 1px;
            background: rgba(15, 23, 42, 0.08);
            margin: 14px 0;
        }

        .empty-state {
            border: 1px dashed rgba(15, 23, 42, 0.18);
            border-radius: 18px;
            padding: 28px;
            text-align: center;
            color: var(--ink-2);
            background: rgba(255, 255, 255, 0.7);
        }

        /* Loading animation */
        .loading-wrap {
            background: rgba(255, 255, 255, 0.85);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 16px;
            margin-bottom: 12px;
            box-shadow: var(--shadow);
        }
        .loading-title {
            font-size: 14px;
            font-weight: 700;
            color: var(--ink-2);
            text-transform: uppercase;
            letter-spacing: 0.2px;
            margin-bottom: 10px;
        }
        .road {
            position: relative;
            height: 64px;
            border-radius: 12px;
            background: linear-gradient(180deg, #111827 0%, #0b1120 100%);
            overflow: hidden;
        }
        .road::before {
            content: "";
            position: absolute;
            left: 0;
            right: 0;
            top: 50%;
            height: 4px;
            transform: translateY(-50%);
            background: repeating-linear-gradient(
                90deg,
                rgba(255, 255, 255, 0.8),
                rgba(255, 255, 255, 0.8) 18px,
                rgba(255, 255, 255, 0) 18px,
                rgba(255, 255, 255, 0) 36px
            );
            animation: road-move 1.2s linear infinite;
        }
        .car {
            position: absolute;
            left: -20%;
            top: 50%;
            transform: translateY(-50%);
            width: 90px;
            height: 34px;
            animation: drive 2.4s ease-in-out infinite;
        }
        .car-body {
            width: 90px;
            height: 26px;
            background: linear-gradient(180deg, #ff7a18 0%, #f97316 100%);
            border-radius: 14px 18px 10px 10px;
            position: relative;
            box-shadow: 0 6px 12px rgba(0, 0, 0, 0.25);
        }
        .car-body::before {
            content: "";
            position: absolute;
            left: 14px;
            top: -10px;
            width: 36px;
            height: 16px;
            background: #ffd08a;
            border-radius: 12px 12px 4px 4px;
        }
        .wheel {
            position: absolute;
            bottom: -6px;
            width: 16px;
            height: 16px;
            background: #111827;
            border-radius: 999px;
            border: 2px solid #9ca3af;
            animation: wheel-spin 0.6s linear infinite;
        }
        .wheel.left { left: 14px; }
        .wheel.right { right: 14px; }

        @keyframes drive {
            0% { left: -20%; }
            50% { left: 35%; }
            100% { left: 110%; }
        }
        @keyframes road-move {
            from { background-position: 0 0; }
            to { background-position: -72px 0; }
        }
        @keyframes wheel-spin {
            from { transform: rotate(0deg); }
            to { transform: rotate(360deg); }
        }

        .pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 6px 10px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            color: var(--ink-2);
            background: rgba(15, 23, 42, 0.06);
        }

        [data-testid="stMetric"] {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 10px 14px;
            box-shadow: var(--shadow);
        }
        [data-testid="stMetric"] label {
            color: var(--ink-2) !important;
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.2px;
        }
        [data-testid="stMetric"] [data-testid="stMetricValue"] {
            font-size: 18px;
            font-weight: 700;
            color: var(--ink-1);
        }

        @media (max-width: 980px) {
            .hero-grid {
                grid-template-columns: 1fr;
            }
            .stat-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            [data-testid="stImage"] img {
                height: 420px !important;
            }
        }
    </style>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# Title
# --------------------------------------------------
st.markdown(
    f"""
    <div class="hero">
        <div class="hero-grid">
            <div class="hero-left">
                <div class="hero-row">
                    {logo_html}
                    <div>
                        <div class="hero-badge">YOLOv12s • Khmer TTS</div>
                        <div class="main-title">Traffic Speed Sign Detection</div>
                        <div class="sub-title">Real-time detection and Khmer voice alerts for speed-limit signs</div>
                    </div>
                </div>
                <div class="hero-chips">
                    <div class="hero-chip">Real-time preview</div>
                    <div class="hero-chip">Stability smoothing</div>
                    <div class="hero-chip">Auto voice alert</div>
                </div>
            </div>
            <div class="hero-right">
                <div class="stat-grid">
                    <div class="stat-card">
                        <div class="stat-label">Model</div>
                        <div class="stat-value">Custom YOLO</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-label">Speed Classes</div>
                        <div class="stat-value">20–120 km/h</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-label">Input</div>
                        <div class="stat-value">Traffic Video</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-label">Voice</div>
                        <div class="stat-value">Khmer Alert</div>
                    </div>
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# Load YOLO model (cached)
# --------------------------------------------------
@st.cache_resource
def load_model():
    return YOLO("runs/detect/yolov12s/weights/best.pt")

model = load_model()

# --------------------------------------------------
# Load JSON mapping
# --------------------------------------------------
json_path = os.path.join("text", "speed_signs.json")
with open(json_path, "r", encoding="utf-8") as f:
    speed_data = json.load(f)["speed_map"]

# --------------------------------------------------
# YOLO label → JSON key mapping
# --------------------------------------------------
label_alias = {
    "speed_limit_20": "speed_20",
    "speed_limit_40": "speed_40",
    "speed_limit_60": "speed_60",
    "speed_limit_80": "speed_80",
    "speed_limit_100": "speed_100",
    "speed_limit_120": "speed_120",
}

# --------------------------------------------------
# Khmer label rendering
# --------------------------------------------------
def load_khmer_font(size=28):
    candidates = [
        os.path.join("text", "NotoSansKhmer-Regular.ttf"),
        "/System/Library/Fonts/Supplemental/Khmer Sangam MN.ttf",
        "/System/Library/Fonts/Supplemental/Khmer MN.ttc",
    ]
    for path in candidates:
        try:
            if os.path.exists(path):
                return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()

khmer_font = load_khmer_font(28)

# --------------------------------------------------
# Detection tuning (real-video stability)
# --------------------------------------------------
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IOU = 0.5
DEFAULT_IMG_SIZE = 640
DEFAULT_SMOOTH_WINDOW = 5  # frames
DEFAULT_SMOOTH_MIN = 3     # min votes in window

# --------------------------------------------------
# Layout
# --------------------------------------------------
col1, col2 = st.columns([1, 2])

with col1:
    with st.container():
        uploaded_video = st.file_uploader(
            "Choose a traffic video file",
            type=["mp4", "avi", "mov", "webm"]
        )
        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
        show_boxes = st.toggle("Show bounding boxes", value=True)
        show_labels = st.toggle("Show label text", value=True)
        play_audio = st.toggle("Play Khmer voice alerts", value=True)
        with st.expander("Detection Settings", expanded=False):
            confidence = st.slider("Confidence threshold", 0.05, 0.95, DEFAULT_CONFIDENCE, 0.05)
            iou = st.slider("IoU threshold", 0.1, 0.9, DEFAULT_IOU, 0.05)
            img_size = st.select_slider("Image size", options=[512, 640, 768, 896], value=DEFAULT_IMG_SIZE)
            smooth_window = st.slider("Smoothing window (frames)", 3, 9, DEFAULT_SMOOTH_WINDOW, 1)
            smooth_min = st.slider("Min votes for stable label", 2, 6, DEFAULT_SMOOTH_MIN, 1)
        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='info-box'>Supported speed signs: 20 – 120 km/h<br>Voice alert: Khmer (Auto)</div>",
            unsafe_allow_html=True
        )

with col2:
    with st.container():
        metric_cols = st.columns(4)
        metric_frames = metric_cols[0].empty()
        metric_fps = metric_cols[1].empty()
        metric_detects = metric_cols[2].empty()
        metric_last = metric_cols[3].empty()
        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
        stframe = st.empty()
        st_text = st.empty()
        audio_slot = st.empty()
        loading_slot = st.empty()
        progress_slot = st.empty()

# --------------------------------------------------
# Process video
# --------------------------------------------------
if uploaded_video is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_video.read())

    cap = cv2.VideoCapture(tfile.name)
    seen_labels = set()
    recent_labels = deque(maxlen=smooth_window)
    if "audio_play_id" not in st.session_state:
        st.session_state["audio_play_id"] = 0
    frame_count = 0
    detect_events = 0
    last_event_label = None
    start_time = time.time()
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    progress_bar = progress_slot.progress(0)
    loading_slot.markdown(
        """
        <div class="loading-wrap">
            <div class="loading-title">Processing Video</div>
            <div class="road">
                <div class="car">
                    <div class="car-body"></div>
                    <div class="wheel left"></div>
                    <div class="wheel right"></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        if frame_count == 1:
            loading_slot.empty()

        # Fixed confidence (no settings)
        results = model(frame, conf=confidence, iou=iou, imgsz=img_size)

        # Draw boxes + Khmer labels on frame
        annotated = frame.copy()
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            pil_img = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)
            for box_obj in boxes:
                cls_id = int(box_obj.cls[0])
                label = model.names[cls_id]
                label_key = label_alias.get(label, label)
                box = box_obj.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = map(int, box)

                if show_boxes:
                    draw.rectangle([(x1, y1), (x2, y2)], outline=(255, 0, 0), width=2)

                if show_labels:
                    label_text = label
                    if label_key in speed_data:
                        limit_val = speed_data[label_key].get("limit", "")
                        if limit_val != "":
                            label_text = f"Speed {limit_val}"

                    draw.text((x1, max(0, y1 - 30)), label_text, font=khmer_font, fill=(0, 255, 0))

            annotated = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        best_label_key = None
        best_conf = -1.0
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            confs = boxes.conf.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy()
            for conf, cls_id in zip(confs, cls_ids):
                label = model.names[int(cls_id)]
                label_key = label_alias.get(label, label)
                if label_key in speed_data and conf > best_conf:
                    best_conf = float(conf)
                    best_label_key = label_key

        recent_labels.append(best_label_key)
        stable_label = None
        if recent_labels:
            counts = Counter([l for l in recent_labels if l is not None])
            if counts:
                label, count = counts.most_common(1)[0]
                if count >= smooth_min:
                    stable_label = label

        if stable_label:
            khmer_text = speed_data[stable_label]["voice"]

            st_text.markdown(
                f"<div class='detected-box'><b>Detected Sign:</b><br>{khmer_text}</div>",
                unsafe_allow_html=True
            )

            if stable_label != last_event_label:
                detect_events += 1
                last_event_label = stable_label

            if play_audio and stable_label not in seen_labels:
                # Use pre-generated audio if available, otherwise generate once
                audio_path = f"alert_{stable_label}.mp3"
                if not os.path.exists(audio_path):
                    tts = gTTS(text=khmer_text, lang="km")
                    tts.save(audio_path)

                with open(audio_path, "rb") as audio_file:
                    audio_slot.empty()  # clear any previous audio element
                    st.session_state["audio_play_id"] += 1
                    audio_bytes = audio_file.read()
                    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
                    audio_id = f"audio-{st.session_state['audio_play_id']}"
                    audio_html = (
                        f"<audio id='{audio_id}' autoplay style='display:none'>"
                        f"<source src='data:audio/mp3;base64,{audio_b64}' type='audio/mp3'>"
                        "</audio>"
                        f"<script>const el=document.getElementById('{audio_id}');"
                        "if(el){el.currentTime=0; el.play().catch(()=>{});}</script>"
                    )
                    audio_slot.markdown(audio_html, unsafe_allow_html=True)

                seen_labels.add(stable_label)
        else:
            st_text.markdown(
                "<div class='pill'>Waiting for detection…</div>",
                unsafe_allow_html=True
            )

        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        stframe.image(annotated_rgb, channels="RGB", use_container_width=True)

        elapsed = max(time.time() - start_time, 1e-6)
        fps = frame_count / elapsed
        metric_frames.metric("Frames", f"{frame_count}")
        metric_fps.metric("FPS", f"{fps:.1f}")
        metric_detects.metric("Events", f"{detect_events}")
        metric_last.metric("Last Speed", stable_label.replace("speed_", "") + " km/h" if stable_label else "—")
        if total_frames > 0:
            progress_bar.progress(min(frame_count / total_frames, 1.0))

    cap.release()
    st.success("✅ Video processing completed")
else:
    stframe.markdown(
        "<div class='empty-state'>Upload a traffic video to start detection.</div>",
        unsafe_allow_html=True
    )
