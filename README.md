# VeriMedia — Deepfake & Synthetic Media Detection Website

A Streamlit website for an educational AI media-detection prototype.

## Run locally
Python 3.10 or 3.11 recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy a public website with Streamlit Community Cloud

1. Create/sign in to GitHub and create a **public repository**.
2. Upload `app.py`, `requirements.txt`, `README.md`, and `.streamlit/config.toml`.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Choose **Create app**, select your repository, branch, and `app.py`.
5. Click **Deploy**. Streamlit will build the app and provide a public `*.streamlit.app` URL.

Deployment is performed in your own account; this project package does not itself create a public URL.

## Important model limitations
This starter uses `Hemg/Deepfake-Detection`, a community image classifier. Inspect the model card and verify class labels and dataset details before relying on its output. The model card reports 96.09% evaluation accuracy but does not document the dataset details/limitations sufficiently for that figure to be treated as real-world performance.

Video processing samples up to 12 evenly spaced frames and averages image-model scores. It is **not** a temporal video-forensics model and does not analyze audio, motion consistency, metadata or provenance.

When class labels are generic (such as `LABEL_0` and `LABEL_1`), the code flags the class order as unverified. Verify it from the model's training documentation before presenting the score as a fake/real probability.

## Project modules
- AI model: `load_detector()` and `predict_image()` in `app.py`
- Image processing: image validation/conversion and processor preprocessing
- Video processing: OpenCV frame sampling and frame-level inference
- Backend: inference and result aggregation functions
- Frontend/integration: Streamlit interface in `app.py`
