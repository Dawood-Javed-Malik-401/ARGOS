import json
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
import torch
from PIL import Image

from src.data import get_eval_transforms
from src.model import build_resnet18

st.set_page_config(page_title="ARGOS — Image Forensics", layout="centered")

MODEL_PATH = Path("models/best_argos.pt")
CLASSES_PATH = Path("models/class_names.json")
LOGO_PATH = Path("docs/ARGOS_SE_Diagrams/00_ARGOS_Logo.jpg")


@st.cache_resource
def load_model():
    if CLASSES_PATH.exists():
        class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    else:
        class_names = ["Real", "AI_Generated", "Deepfake_Face"]

    model = build_resnet18(num_classes=len(class_names), pretrained=False)
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    return model, class_names


if LOGO_PATH.exists():
    st.image(str(LOGO_PATH), width=180)

st.title("A  R  G  O  S")
st.caption("PyTorch 3-Class Image Forensics — Real · AI-Generated · Deepfake Face")

if not MODEL_PATH.exists():
    st.warning("Model checkpoint not found at `models/best_argos.pt`. Train on Colab and drop your exported model into `models/`.")
    st.stop()

model, class_names = load_model()
transform = get_eval_transforms()

uploaded = st.file_uploader("Upload an image (JPG / PNG)", type=["jpg", "jpeg", "png"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].numpy()

    pred_idx = int(probs.argmax())
    st.subheader(f"Prediction: {class_names[pred_idx]} ({probs[pred_idx] * 100:.1f}%)")

    fig, ax = plt.subplots(figsize=(6, 2.8))
    colors = ["#22c55e" if i == pred_idx else "#475569" for i in range(len(class_names))]
    ax.barh(class_names, probs * 100, color=colors)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Confidence (%)")
    ax.invert_yaxis()
    fig.tight_layout()
    st.pyplot(fig)
