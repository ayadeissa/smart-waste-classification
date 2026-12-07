import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Smart Waste Classification",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# =====================================================
# FOREST GREEN THEME + ANIMATIONS
# =====================================================

st.markdown(
    """
<style>

/* ---------- COLORS ---------- */

:root {
    --forest: #174D35;
    --forest-dark: #103824;
    --forest-light: #2F704B;
    --leaf: #78A878;
    --sage: #E5EFE3;
    --cream: #F7F9F4;
    --white: #FFFFFF;
    --text: #24392B;
    --muted: #718071;
    --border: #D8E5D5;
}


/* ---------- BACKGROUND ---------- */

.stApp {
    background:
        radial-gradient(
            circle at 10% 5%,
            rgba(120, 168, 120, 0.15),
            transparent 30%
        ),
        radial-gradient(
            circle at 90% 80%,
            rgba(47, 112, 75, 0.08),
            transparent 35%
        ),
        var(--cream) !important;

    color: var(--text) !important;
}


/* ---------- MAIN LAYOUT ---------- */

[data-testid="stHeader"] {
    background: transparent !important;
}

.block-container {
    max-width: 850px;
    padding-top: 2.5rem;
    padding-bottom: 2.5rem;
}


/* ---------- ANIMATIONS ---------- */

@keyframes fadeUp {
    0% {
        opacity: 0;
        transform: translateY(18px);
    }

    100% {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes fadeIn {
    0% {
        opacity: 0;
    }

    100% {
        opacity: 1;
    }
}

@keyframes leafFloat {
    0%, 100% {
        transform: translateY(0px);
    }

    50% {
        transform: translateY(-5px);
    }
}

@keyframes softGlow {
    0%, 100% {
        box-shadow: 0 0 0 0 rgba(47, 112, 75, 0.04);
    }

    50% {
        box-shadow: 0 0 18px rgba(47, 112, 75, 0.08);
    }
}


/* ---------- HERO ---------- */

.hero {
    text-align: center;
    padding: 1.2rem 0 2rem;
    animation: fadeUp 0.8s ease-out both;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;

    background: #E5EFE3;
    color: #174D35;

    border: 1px solid #D1E2CE;
    border-radius: 50px;

    padding: 9px 18px;

    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.5px;

    margin-bottom: 22px;

    animation: leafFloat 4s ease-in-out infinite;
}

.hero-title {
    color: #174D35;

    font-size: clamp(32px, 5vw, 48px);
    font-weight: 800;

    line-height: 1.15;
    letter-spacing: -1.5px;

    margin: 0;
}

.hero-title span {
    color: #78A878;
}

.hero-description {
    color: #718071;

    font-size: 16px;
    line-height: 1.8;

    max-width: 520px;
    margin: 18px auto 0;
}


/* ---------- SECTION LABELS ---------- */

.section-label {
    color: #174D35;
    font-size: 15px;
    font-weight: 700;

    margin-bottom: 12px;
}


/* ---------- UPLOADER ---------- */

[data-testid="stFileUploader"] {
    background: #FFFFFF !important;

    border: 1px solid #D8E5D5 !important;
    border-radius: 18px !important;

    padding: 15px !important;

    animation: fadeUp 0.8s ease-out both;

    transition:
        border-color 0.3s ease,
        transform 0.3s ease,
        box-shadow 0.3s ease;
}

[data-testid="stFileUploader"]:hover {
    border-color: #78A878 !important;

    transform: translateY(-2px);

    box-shadow: 0 8px 24px rgba(23, 77, 53, 0.06);
}

[data-testid="stFileUploader"] label {
    color: #174D35 !important;
    font-weight: 600 !important;
}

[data-testid="stFileUploader"] section {
    background: #F7F9F4 !important;

    border: 1px dashed #B8CEB5 !important;
    border-radius: 13px !important;
}

[data-testid="stFileUploader"] section:hover {
    background: #EEF5EB !important;
}

[data-testid="stFileUploader"] button {
    background: #E5EFE3 !important;

    color: #174D35 !important;

    border: 1px solid #D1E2CE !important;
    border-radius: 10px !important;

    transition: all 0.25s ease !important;
}

[data-testid="stFileUploader"] button:hover {
    background: #D5E6D2 !important;

    border-color: #78A878 !important;
}

[data-testid="stFileUploader"] small {
    color: #718071 !important;
}


/* ---------- IMAGE PREVIEW ---------- */

[data-testid="stImage"] {
    animation: fadeIn 0.6s ease-out both;
}

[data-testid="stImage"] img {
    border-radius: 16px;
}


/* ---------- BUTTON ---------- */

.stButton > button {
    background: #174D35 !important;

    color: #FFFFFF !important;

    border: 1px solid #174D35 !important;
    border-radius: 12px !important;

    font-weight: 600 !important;

    padding: 12px 18px !important;

    transition:
        background 0.25s ease,
        transform 0.25s ease,
        box-shadow 0.25s ease !important;
}

.stButton > button:hover {
    background: #2F704B !important;

    border-color: #2F704B !important;

    transform: translateY(-2px);

    box-shadow: 0 6px 16px rgba(23, 77, 53, 0.15);
}

.stButton > button:active {
    transform: scale(0.98);
}


/* ---------- RESULT CARD ---------- */

.result-card {
    background: #FFFFFF;

    border: 1px solid #D8E5D5;
    border-left: 5px solid #2F704B;

    border-radius: 16px;

    padding: 22px 24px;

    margin: 18px 0;

    animation: fadeUp 0.6s ease-out both;

    box-shadow: 0 5px 20px rgba(23, 77, 53, 0.04);
}

.result-label {
    color: #718071;

    font-size: 13px;
    font-weight: 600;

    margin-bottom: 8px;
}

.result-name {
    color: #174D35;

    font-size: 28px;
    font-weight: 800;

    text-transform: capitalize;
}


/* ---------- METRIC ---------- */

[data-testid="stMetric"] {
    background: #FFFFFF !important;

    border: 1px solid #D8E5D5 !important;
    border-radius: 14px !important;

    padding: 16px !important;

    animation: fadeUp 0.6s ease-out both;
}

[data-testid="stMetricLabel"] {
    color: #718071 !important;
}

[data-testid="stMetricValue"] {
    color: #174D35 !important;
}


/* ---------- PROGRESS ---------- */

[data-testid="stProgress"] {
    background: #E5EFE3 !important;
    border-radius: 50px !important;
}

[data-testid="stProgress"] > div > div {
    background: linear-gradient(
        90deg,
        #78A878,
        #174D35
    ) !important;

    border-radius: 50px !important;
}


/* ---------- HEADINGS ---------- */

h1, h2, h3 {
    color: #174D35 !important;
}


/* ---------- FOOTER ---------- */

.footer {
    text-align: center;

    color: #829182;

    font-size: 13px;

    margin-top: 35px;
    padding: 15px 0;

    animation: fadeIn 1.2s ease-out both;
}

.footer span {
    color: #2F704B;
    font-weight: 600;
}


/* ---------- ACCESSIBILITY ---------- */

@media (prefers-reduced-motion: reduce) {
    *,
    *::before,
    *::after {
        animation-duration: 0.01ms !important;
        transition-duration: 0.01ms !important;
    }
}


/* ---------- MOBILE ---------- */

@media screen and (max-width: 600px) {

    .block-container {
        padding-top: 1.5rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .hero-title {
        font-size: 34px;
    }

    .hero-description {
        font-size: 14px;
    }

    .result-name {
        font-size: 24px;
    }

}

</style>
""",
    unsafe_allow_html=True
)


# =====================================================
# MODEL CONFIGURATION
# =====================================================

MODEL_PATH = (
    Path(__file__).parent
    / "final_waste_classification_model.keras"
)

CLASS_NAMES_PATH = (
    Path(__file__).parent
    / "class_names.json"
)


@st.cache_resource
def get_model():
    return load_model(
        MODEL_PATH,
        compile=False
    )


# =====================================================
# IMAGE PREPROCESSING
# =====================================================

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
        target_size[0]
        - image.width
    ) // 2

    y = (
        target_size[1]
        - image.height
    ) // 2

    canvas.paste(
        image,
        (x, y)
    )

    return np.asarray(
        canvas,
        dtype=np.float32
    ) / 255.0


# =====================================================
# LOAD CLASS NAMES
# =====================================================

with open(
    CLASS_NAMES_PATH,
    "r",
    encoding="utf-8"
) as f:

    class_names = json.load(f)


# =====================================================
# HERO SECTION
# =====================================================

st.markdown(
    """
<div class="hero">

    <div class="hero-badge">
        🌿 Sustainable AI
    </div>

    <h1 class="hero-title">
        Smart Waste<br>
        <span>Classification</span>
    </h1>

    <p class="hero-description">
        A smarter way to identify waste.
        Upload an image and let artificial intelligence
        help create a cleaner, greener planet.
    </p>

</div>
""",
    unsafe_allow_html=True
)


# =====================================================
# UPLOAD SECTION
# =====================================================

st.markdown(
    '<div class="section-label">Upload your waste image</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    label="Choose an image",
    type=[
        "jpg",
        "jpeg",
        "png",
        "webp"
    ],
    help="Supported formats: JPG, PNG, WEBP"
)


# =====================================================
# CLASSIFICATION
# =====================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded image",
        use_container_width=True
    )

    st.write("")

    if st.button(
        "🌱  Classify Image",
        type="primary",
        use_container_width=True
    ):

        with st.spinner(
            "Analyzing your image..."
        ):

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


                # Prediction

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


                # Result

                st.markdown(
                    f"""
<div class="result-card">

    <div class="result-label">
        🌿 PREDICTED WASTE CATEGORY
    </div>

    <div class="result-name">
        {predicted_class.capitalize()}
    </div>

</div>
""",
                    unsafe_allow_html=True
                )


                # Confidence

                st.metric(
                    label="Model Confidence",
                    value=f"{confidence:.2f}%"
                )


                # Probability chart

                st.markdown(
                    "### Classification Probabilities"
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
                        f"**{label}**"
                    )

                    st.progress(
                        probability,
                        text=f"{probability * 100:.2f}%"
                    )


            except Exception as error:

                st.error(
                    "The model could not be loaded "
                    "or prediction failed."
                )

                st.exception(error)


# =====================================================
# FOOTER
# =====================================================

st.markdown(
    """
<div class="footer">

    🌿 Powered by <span>MobileNetV2</span>

    <br>

    Smart Waste Classification ·
    Six waste categories

</div>
""",
    unsafe_allow_html=True
)
