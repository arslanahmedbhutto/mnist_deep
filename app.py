import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import os
import tensorflow as tf
from tensorflow import keras
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="MNIST Digit Recognizer", page_icon="🧠", layout="centered")


@st.cache_resource
def load_model():
    candidate_paths = [
        "mnist_model.keras",
        "mnist_model.h5",
        os.path.join(os.path.dirname(__file__), "mnist_model.keras"),
        os.path.join(os.path.dirname(__file__), "saved_model", "mnist_model.keras"),
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            try:
                return keras.models.load_model(path), path
            except Exception:
                continue
    return None, None


def preprocess_image(img: Image.Image) -> np.ndarray:
    """Convert a PIL image to the (1, 784) float array the model expects."""
    img = img.convert("L")                          # Grayscale
    img = img.resize((28, 28), Image.LANCZOS)       # 28x28
    arr = np.array(img).astype("float32") / 255.0  # Normalize
    return arr.reshape(1, 784)


def predict(model, img_array: np.ndarray):
    probs = model.predict(img_array, verbose=0)[0]
    digit = int(np.argmax(probs))
    confidence = float(probs[digit]) * 100
    return digit, confidence, probs


# ── Load model ──
st.title("🧠 MNIST Digit Recognizer")
model, model_path = load_model()

if model is None:
    st.error("Model file not found. Place `mnist_model.keras` in the same folder and restart.")
    st.stop()

st.success(f"Model loaded from: `{model_path}`")
st.divider()

# ── Input tabs ──
tab_draw, tab_upload = st.tabs(["✏️ Draw", "📂 Upload Image"])

input_image = None  # Will hold a PIL Image when ready

with tab_draw:
    if "canvas_key" not in st.session_state:
        st.session_state.canvas_key = 0

    canvas_result = st_canvas(
        fill_color="rgba(0,0,0,0)",
        stroke_width=20,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key=f"canvas_{st.session_state.canvas_key}",
        display_toolbar=False,
    )

    col1, col2 = st.columns(2)
    with col1:
        predict_draw = st.button("Predict", key="btn_draw", use_container_width=True, type="primary")
    with col2:
        if st.button("Clear", key="btn_clear", use_container_width=True):
            st.session_state.canvas_key += 1
            st.rerun()

    if predict_draw and canvas_result.image_data is not None:
        if canvas_result.image_data[:, :, :3].sum() < 100:
            st.warning("Canvas is empty — draw a digit first.")
        else:
            input_image = Image.fromarray(canvas_result.image_data.astype("uint8"), mode="RGBA")

with tab_upload:
    uploaded = st.file_uploader("Upload a digit image", type=["png", "jpg", "jpeg"])
    predict_upload = st.button("Predict", key="btn_upload", use_container_width=True, type="primary")

    if predict_upload:
        if uploaded is None:
            st.warning("Please upload an image first.")
        else:
            input_image = Image.open(uploaded)

# ── Show prediction ──
if input_image is not None:
    st.divider()
    arr = preprocess_image(input_image)
    digit, confidence, probs = predict(model, arr)

    st.subheader("Result")
    col_a, col_b = st.columns([1, 2])

    with col_a:
        st.metric("Predicted Digit", str(digit), f"{confidence:.1f}% confidence")
        if confidence >= 90:
            st.success(f"Very confident ({confidence:.1f}%)")
        elif confidence >= 70:
            st.warning(f"Moderately confident ({confidence:.1f}%)")
        else:
            st.error(f"Low confidence ({confidence:.1f}%) — try a clearer drawing")

    with col_b:
        # Show the 28x28 preview
        preview = Image.fromarray((arr.reshape(28, 28) * 255).astype("uint8"), mode="L")
        preview = preview.resize((112, 112), Image.NEAREST)
        st.image(preview, caption="What the model sees (28×28)", width=112)

    st.divider()
    st.subheader("All Probabilities")
    import pandas as pd
import utils.transport
import utils.session
    df = pd.DataFrame({
        "Digit": [str(i) for i in range(10)],
        "Probability (%)": [round(p * 100, 2) for p in probs]
    }).set_index("Digit")
    st.bar_chart(df, height=250)
