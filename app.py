"""
app.py
Streamlit app: Plant Disease Detector.
Models contain their own Rescaling layer, so we feed raw [0, 255] pixels.
Run with: streamlit run app.py
"""
import os
import json
import numpy as np
import tensorflow as tf
import streamlit as st
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
)

# ------------------------------------------------------------------
# Cached loaders
# ------------------------------------------------------------------
@st.cache_resource
def load_gatekeeper():
    return tf.keras.models.load_model(
        os.path.join(MODEL_DIR, "leaf_gatekeeper (4).keras")
    )

@st.cache_resource
def load_disease_model():
    return tf.keras.models.load_model(
        os.path.join(MODEL_DIR, "plant_disease_model_final.keras")
    )

@st.cache_data
def load_class_indices():
    with open(os.path.join(MODEL_DIR, "class_indices.json")) as f:
        mapping = json.load(f)
    return {v: k for k, v in mapping.items()}   # idx -> name

@st.cache_data
def load_knowledge_base():
    with open(os.path.join(BASE_DIR, "treatments.json")) as f:
        return json.load(f)

gatekeeper = load_gatekeeper()
disease_model = load_disease_model()
idx_to_class = load_class_indices()
knowledge_base = load_knowledge_base()

# ------------------------------------------------------------------
# The ONLY preprocessing: raw [0, 255] float array.
# The model's Rescaling layer does the rest.
# ------------------------------------------------------------------
def to_model_input(image: Image.Image, size=(224, 224)) -> np.ndarray:
    image = image.convert("RGB").resize(size)
    arr = np.asarray(image, dtype=np.float32)   # [0, 255]
    return np.expand_dims(arr, axis=0)

# ------------------------------------------------------------------
# Gatekeeper interpretation
# ------------------------------------------------------------------
# Gatekeeper class_indices during training: {'leaf': 0, 'non_leaf': 1}
# so sigmoid=1 -> class 1 -> non_leaf, sigmoid=0 -> class 0 -> leaf.
# We treat sigmoid output as P(non_leaf) accordingly.
# If you retrained with reversed folder ordering, flip LEAF_IS_POSITIVE.
LEAF_IS_POSITIVE = False   # set True if printout said "'leaf' is class index 1"
LEAF_THRESHOLD = 0.30

def is_leaf(sigmoid_output: float) -> bool:
    p_non_leaf = sigmoid_output if not LEAF_IS_POSITIVE else 1.0 - sigmoid_output
    return p_non_leaf < LEAF_THRESHOLD

# ------------------------------------------------------------------
# UI
# ------------------------------------------------------------------
st.title("🌿 Plant Disease Detector")
st.markdown(
    "Upload a leaf image. The system first verifies it is a leaf, "
    "then diagnoses the disease and shows treatment advice."
)

uploaded = st.file_uploader(
    "Choose a leaf image...", type=["jpg", "jpeg", "png"]
)

if uploaded is not None:
    image = Image.open(uploaded)
    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(image, caption="Uploaded Image", width="stretch")

    with col2:
        with st.spinner("Analyzing..."):
            arr = to_model_input(image)

            # --- Stage 1: gatekeeper ---
            sig = float(gatekeeper.predict(arr, verbose=0)[0][0])
            if not is_leaf(sig):
                st.error(
                    "⚠️ This does not appear to be a leaf. "
                    "Please upload a clear photo of a plant leaf."
                    f"....... (score {sig:.3f})"
                )
                st.stop()

            st.success(f"✅ Leaf detected (score {sig:.3f})")

            # --- Stage 2: disease classifier ---
            preds = disease_model.predict(arr, verbose=0)[0]
            pred_idx = int(np.argmax(preds))
            confidence = float(preds[pred_idx]) * 100
            class_name = idx_to_class[pred_idx]
            display = class_name.replace("___", " — ").replace("_", " ")

            st.subheader("🩺 Diagnosis")
            st.metric("Detected Condition", display)
            st.metric("Model Confidence", f"{confidence:.2f}%")

            # --- Stage 3: suggestion engine ---
            if class_name in knowledge_base:
                info = knowledge_base[class_name]
                st.subheader("📋 Details & Recommendations")
                st.markdown(f"**Disease:** {info['disease_name']}")
                st.markdown(f"**Cause:** {info['cause']}")
                st.markdown(f"**Symptoms:** {info['symptoms']}")
                st.info(f"💊 **Treatment:** {info['treatment']}")
                st.warning(f"🛡️ **Prevention:** {info['prevention']}")
            else:
                st.warning(
                    "No detailed advice for this class yet — "
                    "extend treatments.json."
                )

            # --- Top-3 ---
            st.subheader("🔍 Top Predictions")
            for i in np.argsort(preds)[-3:][::-1]:
                st.write(
                    f"- **{idx_to_class[int(i)].replace('___', ' — ')}**: "
                    f"{preds[int(i)]*100:.2f}%"
                )

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
st.sidebar.header("About")
st.sidebar.info(
    "Two-stage pipeline:\n"
    "1. **Leaf Gatekeeper** — rejects non-leaf images.\n"
    "2. **Disease Classifier** — 38-class PlantVillage model.\n\n"
    "Preprocessing (normalization) is baked into each model, "
    "so the app feeds raw pixels."
)
st.sidebar.write(f"Classes: {len(idx_to_class)}")