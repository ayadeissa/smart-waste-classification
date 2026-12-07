import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="Smart Waste Classification",
    page_icon="♻️",
    layout="centered"
)

# =========================
# MINIMAL UI + ANIMATIONS
# =========================

st.markdown("""
<style>
:root {
    --sage: #6f927d;
    --sage-dark: #456b55;
    --sage-soft: #e8f0e9;
    --ink: #25332b;
    --muted: #718076;
    --paper: #f7faf7;
}

.stApp {
    background:
        radial-gradient(
            ellipse at 8% 0%,
            rgba(216,233,219,.48),
            transparent 38%
        ),
        var(--paper);
    color: var(--ink);
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 900px;
    padding-top: 2.4rem;
    padding-bottom: 3rem;
}

/* Smooth entrance animation */
@keyframes softRise {
    from {
        opacity: 0;
        transform: translateY(12px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* Hero section */
.hero {
    text-align: center;
    padding: .6rem 0 1.5rem;
    animation: softRise .7s ease-out both;
}

.hero .eyebrow {
    display: inline-block;
    background: var(--sage-soft);
    color: var(--sage-dark);
    border: 1px solid #d6e4d8;
    border-radius: 999px;
    padding: .32rem .8rem;
    font-size: .82rem;
    letter-spacing: .03em;
    margin-bottom: .85rem;
}

.hero h1 {
    color: var(--ink);
    font-size: clamp(2rem, 5vw, 3rem);
    font-weight: 700;
    letter-spacing: -.04em;
    line-height: 1.12;
    margin: 0 0 .65rem;
}

.hero h1 span {
    color: var(--sage-dark);
}

.hero p {
    color: var(--muted);
    font-size: 1.02rem;
    margin: 0 auto;
    max-width: 570px;
}

/* Upload box */
[data-testid="stFileUploader"] {
    background: rgba(232,240,233,.48);
    border: 1px solid #d8e5da;
    border-radius: 18px;
    padding: 1rem;
    transition:
        border-color .25s ease,
        background .25s ease,
        transform .25s ease;
    animation: softRise .85s ease-out both;
}

[data-testid="stFileUploader"]:hover {
    border-color: #9bb7a2;
    background: rgba(232,240,233,.72);
    transform: translateY(-2px);
}

/* Button */
.stButton > button {
    background: var(--sage-dark);
    color: white;
    border: 1px solid var(--sage-dark);
    border-radius: 12px;
    padding: .62rem 1.1rem;
    font-weight: 600;
    transition:
        background .2s ease,
        transform .2s ease,
        box-shadow .2s ease;
}

.stButton > button:hover {
    background: #355640;
    border-color: #355640;
    transform: translateY(-1px);
    box-shadow: 0 5px 14px rgba(69,107,85,.16);
    color: white;
}

/* Confidence card */
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e0e9e1;
    border-radius: 14px;
    padding: .9rem 1rem;
    animation: softRise .45s ease-out both;
}

/* Progress bars */
[data-testid="stProgress"] > div > div {
    background-color: var(--sage);
    border-radius: 999px;
}

/* Prediction result */
.result-card {
    background: white;
    border: 1px solid #dce8de;
    border-left: 4px solid var(--sage);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    animation: softRise .5s ease-out both;
    margin: .5rem 0 1rem;
}

.result-card .label {
    color: var(--muted);
    font-size: .84rem;
    margin-bottom: .25rem;
}

.result-card .prediction {
    color: var(--sage-dark);
    font-size: 1.55rem;
    font-weight: 700;
}

/* Footer */
.footer-note {
    color: #8a978d;
    text-align: center;
    font-size: .82rem;
    padding-top: 1.5rem;
}

/* Accessibility: reduce motion when requested */
@media (prefers-reduced-motion: reduce) {
    *,
    *::before,
    *::after {
        animation-duration: .01ms !important;
        transition-duration: .01ms !important;
    }
}
</style>

<div class="hero">
    <div class="eyebrow">♻️ Sustainable AI</div>

    <h1>
        Smart Waste<br>
        <span>Classification</span>
    </h1>

    <p>
        Upload a waste image and let AI identify
        its category for a cleaner planet.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================
# MODEL CONFIGURATION
# =========================

MODEL_PATH = (
    Path(__file__).parent /
    "final_waste_classification_model.keras"
)

CLASS_NAMES_PATH = (
    Path(__file__).parent /
    "class_names.json"
)


@st.cache_resource
def get_model():
    return load_model(
        MODEL_PATH,
        compile=False
    )


# =========================
# IMAGE PREPROCESSING
# =========================

def preprocess_image(
    image,
    target_size=(224, 224)
):
    image = image.convert("RGB")
    image.thumbnail(target_size)

    canvas = Image.new(
        "RGB",
        target_size,
        (0, 0, 0)
    )

    x = (
        target_size[0] -
        image.width
    ) // 2

    y = (
        target_size[1] -
        image.height
    ) // 2

    canvas.paste(image, (x, y))

    return np.asarray(
        canvas,
        dtype=np.float32
    ) / 255.0


# =========================
# LOAD CLASS NAMES
# =========================

with open(
    CLASS_NAMES_PATH,
    "r",
    encoding="utf-8"
) as f:
    class_names = json.load(f)


# =========================
# IMAGE UPLOAD
# =========================

uploaded_file = st.file_uploader(
    "Upload an image",
    type=[
        "jpg",
        "jpeg",
        "png",
        "webp"
    ],
    help="Supported formats: JPG, PNG, WEBP"
)


# =========================
# CLASSIFICATION
# =========================

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Your uploaded image",
        use_container_width=True
    )

    if st.button(
        "Classify image",
        type="primary",
        use_container_width=True
    ):

        with st.spinner("Analyzing image…"):

            try:

                model = get_model()

                input_array = preprocess_image(
                    image
                )

                input_array = np.expand_dims(
                    input_array,
                    axis=0
                )

                probabilities = model.predict(
                    input_array,
                    verbose=0
                )[0]

                predicted_index = int(
                    np.argmax(probabilities)
                )

                predicted_class = (
                    class_names[predicted_index]
                )

                confidence = (
                    float(
                        probabilities[
                            predicted_index
                        ]
                    ) * 100
                )

                # =========================
                # RESULT CARD
                # =========================

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="label">
                            Predicted category
                        </div>

                        <div class="prediction">
                            {predicted_class.capitalize()}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.metric(
                    "Confidence",
                    f"{confidence:.2f}%"
                )

                # =========================
                # CLASS PROBABILITIES
                # =========================

                st.subheader(
                    "Class probabilities"
                )

                sorted_indices = np.argsort(
                    probabilities
                )[::-1]

                for index in sorted_indices:

                    label = (
                        class_names[
                            int(index)
                        ].capitalize()
                    )

                    probability = float(
                        probabilities[index]
                    )

                    st.write(
                        f"**{label}** · "
                        f"{probability * 100:.2f}%"
                    )

                    st.progress(
                        probability
                    )

            except Exception as error:

                st.error(
                    "The model could not be loaded "
                    "or prediction failed."
                )

                st.exception(error)


# =========================
# FOOTER
# =========================

st.markdown("""
<div class="hero">
<div class="eyebrow">♻️ Sustainable AI</div>
<h1>Smart Waste<br><span>Classification</span></h1>
<p>Upload a waste image and let AI identify its category for a cleaner planet.</p>
</div>
""", unsafe_allow_html=True)
