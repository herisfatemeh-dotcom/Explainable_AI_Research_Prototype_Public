"""
Pneumonia Detection — Streamlit demo
Upload a chest X-ray (or pick a bundled sample); the app predicts NORMAL / PNEUMONIA
and shows a Grad-CAM heatmap of the regions that drove the decision.

Run locally:  streamlit run app/app.py
Deploy:       Streamlit Community Cloud → main file = app/app.py
"""
import os
import glob
import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib.cm as cm
from PIL import Image

IMG = 224
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_CANDIDATES = [
    os.path.join(HERE, "pneumonia_efficientnet.keras"),
    os.path.join(HERE, "..", "outputs", "pneumonia_efficientnet.keras"),
]
SAMPLES_DIR = os.path.join(HERE, "..", "samples")
st.set_page_config(
    page_title="Explainable AI for Pneumonia Detection",
    page_icon="🫁",
    layout="wide"
)
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    for p in MODEL_CANDIDATES:
        if os.path.exists(p):
            return tf.keras.models.load_model(p)
    return None


def last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    return None


def grad_cam(arr, model, last_conv):
    grad_model = tf.keras.Model(model.inputs, [model.get_layer(last_conv).output, model.output])
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(arr[None, ...])
        loss = preds[:, 0]
    grads = tape.gradient(loss, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heat = tf.squeeze(conv_out[0] @ pooled[..., tf.newaxis])
    heat = tf.maximum(heat, 0) / (tf.reduce_max(heat) + 1e-8)
    return tf.image.resize(heat[..., None], (IMG, IMG)).numpy().squeeze()


def overlay(arr, heat, alpha=0.4):
    colored = cm.jet(heat)[..., :3] * 255.0
    return np.clip((1-alpha)*arr + alpha*colored, 0, 255).astype("uint8")
st.title("Explainable AI for Pneumonia Detection")

st.subheader("A Human-Centered AI Research Prototype")

st.caption("Explainable AI | Human-AI Interaction | User Trust")

st.write(
    "This research prototype explores how visual explanations "
    "and uncertainty communication can support human understanding "
    "and trust in AI-assisted chest X-ray analysis."
)

st.info("For research and educational purposes only. Not for clinical diagnosis.")

model = load_model()
if model is None:
    st.error("Model file not found. Place `pneumonia_efficientnet.keras` in the `app/` folder.")
    st.stop()
last_conv = last_conv_layer(model)

samples = sorted(
    glob.glob(os.path.join(SAMPLES_DIR, "*.jpeg"))
    + glob.glob(os.path.join(SAMPLES_DIR, "*.jpg"))
    + glob.glob(os.path.join(SAMPLES_DIR, "*.png"))
)
st.divider()
st.header("1. Chest X-Ray Selection")
st.write("Upload a chest X-ray or select a sample image to begin the analysis.")
file = st.file_uploader("Upload a chest X-ray (JPEG/PNG)", type=["jpg", "jpeg", "png"])
pick = None
if samples:
    sel = st.selectbox("…or try a bundled sample X-ray", ["(none)"] + [os.path.basename(s) for s in samples])
    if sel != "(none)":
        pick = os.path.join(SAMPLES_DIR, sel)

src = file if file is not None else pick
if src is not None:
    st.divider()
    st.header("2. AI Prediction and Visual Explanation")
    img = Image.open(src).convert("RGB").resize((IMG, IMG))
    arr = np.array(img, dtype="float32")
    prob = float(model.predict(arr[None, ...], verbose=0)[0, 0])
    label = "PNEUMONIA" if prob >= 0.5 else "NORMAL"
    conf = prob if prob >= 0.5 else 1 - prob

    alpha = st.slider("Heatmap Opacity", 0.0, 1.0, 0.4, 0.05)
    c1, c2 = st.columns(2)
    c1.image(img, caption="Input X-ray", use_container_width=True)
    c2.image(overlay(arr, grad_cam(arr, model, last_conv), alpha), caption="Grad-CAM (model focus)", use_container_width=True)
    st.markdown("### Understanding the Heatmap")
    st.markdown("""
<div style="height:20px; border-radius:6px;
background:linear-gradient(to right, navy, blue, cyan, yellow, red);">
</div>
""", unsafe_allow_html=True)
    st.caption("Low contribution — High contribution")
    st.write("Red and yellow: Higher contribution to the pneumonia score.")
    st.write("Blue: Lower contribution to the pneumonia score.")
    st.caption("These colors do not indicate disease severity.")
    color = "#d62728" if label == "PNEUMONIA" else "#2ca02c"
    st.markdown(f"### Prediction: <span style='color:{color}'>{label}</span>", unsafe_allow_html=True)
    st.progress(min(conf, 1.0))
    st.write(f"Confidence: **{conf*100:.1f}%**  ·  P(pneumonia) = {prob:.3f}")
    st.markdown("### Model Uncertainty")

    if conf < 0.75:
        st.warning("Low model confidence. Interpret the prediction with caution.")
    else:
        st.info("Higher model confidence does not guarantee a correct prediction.")

    st.caption("For educational purposes only. Not a medical diagnosis.")    
    st.divider()
    st.header("3. Human Feedback and Trust Evaluation")
    feedback = st.radio(
        "Do you agree with the AI prediction?",
        ["I agree", "I disagree", "I am not sure"],
        index=2
    )
    explanation_rating = st.slider(
        "How helpful was the visual explanation?",
        1, 5, 3
    )
    trust_rating = st.slider(
        "How much do you trust the AI prediction?",
        1, 5, 3
    )
    user_comment = st.text_area(
        "Why do you agree or disagree with the AI prediction?"
    )
    if st.button("Submit Feedback"):
        import csv
        from datetime import datetime

        with open("feedback.csv", "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if f.tell() == 0:
                           writer.writerow([       
                    "Timestamp",
                    "Prediction",
                    "Confidence",
                    "Agreement",
                    "Explanation Rating",
                    "Trust Rating",
                    "User Comment"
                ])
                writer.writerow([
                datetime.now().isoformat(),
                label,
                round(conf * 100, 2),
                feedback,
                explanation_rating,
               trust_rating,
               user_comment.strip()
            ])
        st.success("Your feedback has been saved successfully.")
else:
    st.info("Upload a chest X-ray — or pick a bundled sample above.")
import pandas as pd
import os

st.divider()
st.header("4. Research Feedback Dashboard")

if os.path.exists("feedback.csv"):
    df = pd.read_csv("feedback.csv")
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Feedback", len(df))

    col2.metric(
        "Average Trust",
        f"{df['Trust Rating'].mean():.1f}/5"
    )

    col3.metric(
        "Average Explanation Rating",
        f"{df['Explanation Rating'].mean():.1f}/5"
    )

    st.dataframe(df)
    st.subheader("User Agreement with AI")

    agreement_counts = df["Agreement"].value_counts().reindex(
        ["I agree", "I disagree", "I am not sure"],
        fill_value=0
    )

    st.bar_chart(agreement_counts)
    st.subheader("User Trust Distribution")

    trust_counts = df["Trust Rating"].value_counts().reindex(
        [1, 2, 3, 4, 5],
        fill_value=0
    )

    st.bar_chart(trust_counts)
    st.subheader("Explanation Helpfulness")

    explanation_counts = df["Explanation Rating"].value_counts().reindex(
        [1, 2, 3, 4, 5],
        fill_value=0
    )

    st.bar_chart(explanation_counts)
    st.download_button(
        label="Download Feedback Data",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="research_feedback.csv",
        mime="text/csv"
    )
else:
    st.info("No feedback has been collected yet.")
