import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_ID = os.getenv("DEEPFAKE_MODEL", "Hemg/Deepfake-Detection")
MAX_UPLOAD_MB = 100
MAX_VIDEO_FRAMES = 12

st.set_page_config(
    page_title="VeriMedia | Synthetic Media Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --ink:#edf2ff; --muted:#9ba9c4; --panel:#111b30; --line:#263653; --cyan:#65e6d4; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 15% 0%, #182b49 0%, #0a1222 48%, #080e1a 100%); color:var(--ink); }
.block-container { max-width:1200px; padding-top:2.2rem; padding-bottom:3rem; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; color:#f4f7ff !important; }
p,li,label { color:#c4cee0; }
[data-testid="stSidebar"] { background:#0c1628; border-right:1px solid #263653; }
.hero { padding:2.2rem 2.4rem; border:1px solid #2a4160; border-radius:24px; background:linear-gradient(120deg,rgba(31,61,91,.94),rgba(14,28,49,.94)); margin-bottom:1.5rem; }
.eyebrow { color:#65e6d4; letter-spacing:.16em; font-size:.75rem; font-weight:700; text-transform:uppercase; }
.hero h1 { font-size:clamp(2rem,4vw,3.5rem); line-height:1.08; margin:.7rem 0; }
.hero p { color:#b9c9df; max-width:720px; font-size:1.05rem; }
.panel { border:1px solid #263653; background:rgba(17,27,48,.82); border-radius:18px; padding:1.25rem; }
.metric { border:1px solid #2b405d; background:#101d32; border-radius:16px; padding:1rem 1.1rem; min-height:105px; }
.metric-label { color:#9ba9c4; font-size:.78rem; text-transform:uppercase; letter-spacing:.09em; }
.metric-value { color:#f3f7ff; font-family:'Space Grotesk'; font-size:1.65rem; font-weight:700; margin-top:.35rem; }
.small-muted { color:#9ba9c4; font-size:.88rem; }
div.stButton > button[kind="primary"] { background:linear-gradient(90deg,#4dd8c4,#62bce8); color:#061522; border:0; border-radius:12px; font-weight:700; min-height:3rem; }
div.stButton > button { border-radius:12px; }
.stProgress > div > div > div > div { background:#65e6d4; }
hr { border-color:#263653; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_detector():
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    model.eval()
    return processor, model

def predict_image(image, processor, model):
    image = image.convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs).logits
    probabilities = torch.softmax(logits, dim=-1)[0].tolist()
    id2label = model.config.id2label or {}
    labels = {
        i: str(id2label.get(i, id2label.get(str(i), f"LABEL_{i}"))).lower()
        for i in range(len(probabilities))
    }
    fake_ids = [i for i, label in labels.items()
                if any(k in label for k in ("fake", "deepfake", "synthetic", "manipulated", "artificial"))]
    real_ids = [i for i, label in labels.items()
                if any(k in label for k in ("real", "genuine", "authentic"))]

    if fake_ids:
        fake_score = sum(probabilities[i] for i in fake_ids)
        interpretation = "label-derived"
    elif real_ids:
        fake_score = 1.0 - sum(probabilities[i] for i in real_ids)
        interpretation = "label-derived"
    else:
        # Generic label names do not establish class meaning. Keep a fallback
        # for demonstration, but clearly flag it for verification.
        fake_score = probabilities[0]
        interpretation = "unverified-label-order"

    return {
        "prediction": "Potentially manipulated" if fake_score >= 0.5 else "Likely authentic",
        "fake_probability": float(fake_score),
        "real_probability": float(1.0 - fake_score),
        "class_probabilities": {
            str(model.config.id2label.get(i, f"LABEL_{i}")): float(p)
            for i, p in enumerate(probabilities)
        },
        "interpretation": interpretation,
    }

def analyze_video(path, processor, model):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("The video could not be opened. Please try an MP4, MOV or AVI file.")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        cap.release()
        raise ValueError("No readable frames were found in this video.")
    indexes = np.linspace(0, total - 1, min(MAX_VIDEO_FRAMES, total), dtype=int)
    outputs = []
    for idx in indexes:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = predict_image(Image.fromarray(rgb), processor, model)
        result["frame"] = int(idx) + 1
        outputs.append(result)
    cap.release()
    if not outputs:
        raise ValueError("Could not extract frames from this video.")
    score = sum(x["fake_probability"] for x in outputs) / len(outputs)
    return {
        "prediction": "Potentially manipulated" if score >= 0.5 else "Likely authentic",
        "fake_probability": score,
        "real_probability": 1 - score,
        "frames": outputs,
        "interpretation": outputs[0]["interpretation"],
    }

def show_result(result, media_type):
    score = result["fake_probability"] * 100
    authentic = result["real_probability"] * 100
    title = result["prediction"]
    st.markdown("---")
    st.subheader("Analysis report")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="metric"><div class="metric-label">Assessment</div><div class="metric-value" style="font-size:1.18rem">{title}</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric"><div class="metric-label">Manipulation score</div><div class="metric-value">{score:.1f}%</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric"><div class="metric-label">Authenticity score</div><div class="metric-value">{authentic:.1f}%</div></div>', unsafe_allow_html=True)
    st.write("Estimated manipulation score")
    st.progress(int(max(0, min(100, round(score)))))
    if result["interpretation"] == "unverified-label-order":
        st.warning("The model exposes generic class labels. The class order must be verified from its training documentation; treat this score as an unverified demo estimate.")
    if media_type == "Video":
        st.caption(f"Analyzed {len(result['frames'])} sampled frames. This is frame-based analysis, not temporal video forensics.")
        with st.expander("View frame-level results"):
            for item in result["frames"]:
                st.write(f"Frame {item['frame']}: {item['fake_probability']*100:.1f}% estimated manipulation score")
    st.info("This AI output is an estimate, not forensic proof. Compression, lighting, image quality, unfamiliar generators and model limitations can affect results.")

st.markdown("""
<div class="hero">
  <div class="eyebrow">AI-powered media analysis</div>
  <h1>See beyond the surface.</h1>
  <p>Analyze images and video frames for signs of synthetic or manipulated media with an AI-assisted detection workflow.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🛡️ VeriMedia")
    st.caption("Synthetic Media Intelligence")
    st.markdown("---")
    page = st.radio("Workspace", ["Analyze media", "About the project"])
    st.markdown("---")
    st.markdown("**Supported formats**")
    st.caption("Images: JPG, JPEG, PNG, WEBP")
    st.caption("Video: MP4, MOV, AVI, MKV")
    st.caption("Maximum upload: 100 MB")
    st.markdown("---")
    st.caption("Student project prototype · Python + Transformers + OpenCV")

if page == "About the project":
    st.title("About this project")
    st.write("VeriMedia is a student project prototype exploring AI-assisted detection of deepfake and synthetic media.")
    st.markdown("""
    **Project modules**
    1. AI model — loads a pretrained image classifier.
    2. Image processing — validates, converts and preprocesses image input.
    3. Video processing — samples frames and analyzes each frame.
    4. Backend logic — runs inference and combines results.
    5. Frontend and integration — provides this interactive web interface.
    """)
    st.warning("The current video workflow averages predictions from sampled still frames. It does not analyze temporal consistency, audio, metadata or provenance.")
else:
    st.title("Media analysis")
    st.write("Select a media type, upload a file, and start an AI-assisted scan.")
    kind = st.segmented_control("Media type", ["Image", "Video"], default="Image")
    if kind is None:
        kind = "Image"
    allowed = ["jpg", "jpeg", "png", "webp"] if kind == "Image" else ["mp4", "mov", "avi", "mkv"]
    upload = st.file_uploader("Upload media", type=allowed, help="Your file is processed for this analysis session.")
    if upload:
        if upload.size > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"File exceeds the {MAX_UPLOAD_MB} MB upload limit.")
        else:
            if kind == "Image":
                try:
                    preview = Image.open(upload).convert("RGB")
                    st.image(preview, caption=upload.name, use_container_width=True)
                except (UnidentifiedImageError, OSError):
                    st.error("This image file could not be opened.")
                    preview = None
            else:
                st.video(upload)
                preview = None

            if st.button("Run AI analysis", type="primary", use_container_width=True):
                try:
                    with st.spinner("Loading AI model and analyzing media. The first run may take a few minutes..."):
                        processor, model = load_detector()
                        if kind == "Image":
                            if preview is None:
                                st.stop()
                            result = predict_image(preview, processor, model)
                        else:
                            suffix = Path(upload.name).suffix.lower()
                            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                                tmp.write(upload.getvalue())
                                temp_path = tmp.name
                            try:
                                result = analyze_video(temp_path, processor, model)
                            finally:
                                if os.path.exists(temp_path):
                                    os.remove(temp_path)
                    show_result(result, kind)
                except Exception as exc:
                    st.error(f"Analysis could not be completed: {exc}")
                    st.caption("Check your internet connection, model availability and deployment logs, then try again.")

st.markdown("---")
st.caption("VeriMedia · Deepfake & Synthetic Media Detection · For educational and research demonstration only.")
