import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="Smart Waste Classification",
    page_icon="♻️",
    layout="centered",
)

MODEL_PATH = Path(__file__).parent / "final_waste_classification_model.keras"
CLASS_NAMES_PATH = Path(__file__).parent / "class_names.json"

@st.cache_resource
def get_model():
    return load_model(MODEL_PATH, compile=False)

def preprocess_image(image, target_size=(224, 224)):
    # Match the preprocessing used in the training notebook:
    # RGB conversion, thumbnail resize, centered black padding, [0, 1] scaling.
    image = image.convert("RGB")
    image.thumbnail(target_size)
    canvas = Image.new("RGB", target_size, (0, 0, 0))
    x = (target_size[0] - image.width) // 2
    y = (target_size[1] - image.height) // 2
    canvas.paste(image, (x, y))
    return np.asarray(canvas, dtype=np.float32) / 255.0

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

st.title("♻️ Smart Waste Classification")
st.write(
    "Upload a picture of waste and the trained MobileNetV2 model "
    "will predict its category."
)
st.caption("Categories: Cardboard, Glass, Metal, Paper, Plastic, Trash")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded image", use_container_width=True)

    if st.button("Classify image", type="primary", use_container_width=True):
        with st.spinner("Analyzing image..."):
            try:
                model = get_model()
                input_array = preprocess_image(image)
                input_array = np.expand_dims(input_array, axis=0)
                probabilities = model.predict(input_array, verbose=0)[0]

                predicted_index = int(np.argmax(probabilities))
                predicted_class = class_names[predicted_index]
                confidence = float(probabilities[predicted_index]) * 100

                st.success(f"Predicted category: **{predicted_class.capitalize()}**")
                st.metric("Confidence", f"{confidence:.2f}%")

                st.subheader("Class probabilities")
                sorted_indices = np.argsort(probabilities)[::-1]
                for index in sorted_indices:
                    label = class_names[int(index)].capitalize()
                    probability = float(probabilities[index])
                    st.write(f"**{label}** — {probability * 100:.2f}%")
                    st.progress(probability)

            except Exception as error:
                st.error("The model could not be loaded or prediction failed.")
                st.exception(error)

st.divider()
st.caption("Deep Learning project • MobileNetV2 • 6 waste categories")
