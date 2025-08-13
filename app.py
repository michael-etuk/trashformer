import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pandas as pd
import os

# -----------------------
# LOAD MODEL
# -----------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model.h5")

model = load_model()
output_shape = model.output_shape[-1]
model_type = "sigmoid" if output_shape == 1 else "softmax"

# -----------------------
# PREPROCESS FUNCTION
# -----------------------
def preprocess_image(image):
    target_size = (224, 224)
    img = image.resize(target_size)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# -----------------------
# SAVE FEEDBACK
# -----------------------
def save_feedback(filename, predicted_label, is_correct):
    feedback_file = "feedback.csv"
    result = "correct" if is_correct else "incorrect"

    # Create DataFrame for new row
    new_row = pd.DataFrame([{
        "image_filename": filename,
        "predicted_label": predicted_label,
        "result": result
    }])

    if os.path.exists(feedback_file):
        df = pd.read_csv(feedback_file)
        df = pd.concat([df, new_row], ignore_index=True)
    else:
        df = new_row

    df.to_csv(feedback_file, index=False)

# -----------------------
# STREAMLIT UI
# -----------------------
st.title("🗑️ TRASHFORMER - Trash Classifier")
st.write("Upload an image to see if it's **Trash** or **Not Trash**")

threshold = st.slider("Classification threshold", 0.0, 1.0, 0.5, 0.01)
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    processed_img = preprocess_image(image)
    raw_prediction = model.predict(processed_img, verbose=0)[0]

    if model_type == "sigmoid":
        prob_trash = float(raw_prediction)
        label = "Trash" if prob_trash >= threshold else "Not Trash"
        confidence = prob_trash if label == "Trash" else 1 - prob_trash
    else:
        prob_trash = float(raw_prediction[1])
        label = "Trash" if prob_trash >= threshold else "Not Trash"
        confidence = prob_trash if label == "Trash" else float(raw_prediction[0])

    st.subheader(f"Prediction: {label}")
    st.write(f"Confidence: {confidence * 100:.2f}%")
    st.write("**Raw model output:**", raw_prediction)
    st.write(f"**Model type detected:** {model_type}")

    # Feedback buttons
    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Correct"):
            save_feedback(uploaded_file.name, label, True)
            st.success("Feedback saved: Correct ✅")

    with col2:
        if st.button("❌ Incorrect"):
            save_feedback(uploaded_file.name, label, False)
            st.error("Feedback saved: Incorrect ❌")
