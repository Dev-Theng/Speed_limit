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


def load_stylesheet(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            css = f.read()
    except OSError:
        return
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

logo_b64 = load_logo_b64(os.path.join("assets", "img", "logo.png"))
logo_html = (
    f"<img class='hero-logo' src='data:image/png;base64,{logo_b64}' alt='Logo' />"
    if logo_b64
    else ""
)

load_stylesheet(os.path.join("assets", "styles", "app.css"))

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
    "speed_limit_30": "speed_30",
    "speed_limit_40": "speed_40",
    "speed_limit_50": "speed_50",
    "speed_limit_60": "speed_60",
    "speed_limit_70": "speed_70",
    "speed_limit_80": "speed_80",
    "speed_limit_90": "speed_90",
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
DEFAULT_VOICE_MIN_CONF = 0.70
DEFAULT_VOICE_MIN_MARGIN = 0.15
DEFAULT_ALERT_SECURE_HOLD = 2
DEFAULT_SPEED_100_MIN_CONF = 0.85
DEFAULT_SPEED_100_MIN_MARGIN = 0.25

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
            voice_min_conf = st.slider("Voice min confidence", 0.30, 0.95, DEFAULT_VOICE_MIN_CONF, 0.05)
            voice_min_margin = st.slider("Voice min confidence gap", 0.0, 0.4, DEFAULT_VOICE_MIN_MARGIN, 0.01)
            alert_secure_hold = st.slider("Alert secure hold (frames)", 1, 5, DEFAULT_ALERT_SECURE_HOLD, 1)
            speed_100_min_conf = st.slider("100 km/h min confidence", 0.50, 0.99, DEFAULT_SPEED_100_MIN_CONF, 0.01)
            speed_100_min_margin = st.slider("100 km/h min confidence gap", 0.10, 0.50, DEFAULT_SPEED_100_MIN_MARGIN, 0.01)
        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='info-box'>Supported speed signs: 20, 30, 40, 50, 60, 70, 80, 90, 100, 120 km/h<br>Voice alert: Khmer (Auto)</div>",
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
    last_alert_label = None
    recent_labels = deque(maxlen=smooth_window)
    if "audio_play_id" not in st.session_state:
        st.session_state["audio_play_id"] = 0
    frame_count = 0
    detect_events = 0
    last_event_label = None
    last_secure_speed_label = None
    start_time = time.time()
    secure_label_streak = 0
    secure_label_name = None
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
        second_best_label_key = None
        second_best_conf = -1.0
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            confs = boxes.conf.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy()
            for conf, cls_id in zip(confs, cls_ids):
                label = model.names[int(cls_id)]
                label_key = label_alias.get(label, label)
                if label_key in speed_data:
                    conf = float(conf)
                    if conf > best_conf:
                        second_best_label_key = best_label_key
                        second_best_conf = best_conf
                        best_conf = conf
                        best_label_key = label_key
                    elif conf > second_best_conf:
                        second_best_label_key = label_key
                        second_best_conf = conf

        recent_labels.append(best_label_key)
        stable_label = None
        if recent_labels:
            counts = Counter([l for l in recent_labels if l is not None])
            if counts:
                label, count = counts.most_common(1)[0]
                if count >= smooth_min:
                    stable_label = label

        conf_margin = best_conf - second_best_conf if second_best_conf >= 0 else best_conf
        speed_100_guard_failed = (
            best_label_key == "speed_100"
            and (
                best_conf < speed_100_min_conf
                or conf_margin < speed_100_min_margin
                or second_best_label_key in {"speed_80", "speed_40"}
            )
        )
        voice_secure = (
            stable_label is not None
            and stable_label == best_label_key
            and best_conf >= voice_min_conf
            and conf_margin >= voice_min_margin
            and not speed_100_guard_failed
        )

        if voice_secure:
            if secure_label_name == stable_label:
                secure_label_streak += 1
            else:
                secure_label_name = stable_label
                secure_label_streak = 1
        else:
            secure_label_name = None
            secure_label_streak = 0

        alert_ready = voice_secure and secure_label_streak >= alert_secure_hold

        if stable_label:
            khmer_text = speed_data[stable_label]["voice"]

            st_text.markdown(
                f"<div class='detected-box'><b>Detected Sign:</b><br>{khmer_text}</div>",
                unsafe_allow_html=True
            )

            if stable_label != last_event_label:
                detect_events += 1
                last_event_label = stable_label

            if voice_secure:
                last_secure_speed_label = stable_label

            if play_audio and last_secure_speed_label is not None and last_secure_speed_label != last_alert_label and alert_ready:
                # Use pre-generated audio if available, otherwise generate once
                audio_path = f"alert_{last_secure_speed_label}.mp3"
                if not os.path.exists(audio_path):
                    tts = gTTS(text=speed_data[last_secure_speed_label]["voice"], lang="km")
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

                last_alert_label = last_secure_speed_label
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
        metric_last.metric(
            "Last Speed",
            last_secure_speed_label.replace("speed_", "") + " km/h" if last_secure_speed_label else "—"
        )
        if total_frames > 0:
            progress_bar.progress(min(frame_count / total_frames, 1.0))

    cap.release()
    st.success("✅ Video processing completed")
else:
    stframe.markdown(
        "<div class='empty-state'>Upload a traffic video to start detection.</div>",
        unsafe_allow_html=True
    )
