import json
from pathlib import Path
from textwrap import dedent

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model


# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Smart Waste Classification",
    page_icon="♻️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
.main-title {
    width: fit-content;
    margin: 0 auto 25px auto;
    font-size: 42px;
    font-weight: 800;
    line-height: 1.2;
    color: #2ECC71;
    text-align: left;
}

.main-title span {
    display: block;
}
</style>

<div class="main-title">
    <span>Smart Waste</span>
    <span>Classification</span>
</div>
""", unsafe_allow_html=True)

# =====================================================
# FOREST GREEN THEME + ANIMATIONS
# =====================================================

st.markdown(
    """
<style>
:root {
    --forest: #0B3D2E;
    --forest-dark: #061B15;
    --forest-deep: #020B08;
    --forest-light: #176B45;
    --neon-leaf: #48D597;
    --leaf: #91E6B8;
    --panel: rgba(10, 29, 22, 0.88);
    --panel-soft: rgba(18, 48, 35, 0.72);
    --text: #EAF7EF;
    --muted: #A4BCAF;
    --border: rgba(72, 213, 151, 0.22);
}

.stApp {
    background:
        radial-gradient(ellipse at 12% 8%, rgba(28, 119, 75, 0.28), transparent 34%),
        radial-gradient(ellipse at 88% 78%, rgba(21, 83, 54, 0.24), transparent 38%),
        linear-gradient(145deg, var(--forest-deep), #071710 48%, #020806) !important;
    color: var(--text) !important;
    animation: backgroundPulse 12s ease-in-out infinite alternate;
}

[data-testid="stHeader"] {
    background: rgba(2, 11, 8, 0.35) !important;
}

[data-testid="stToolbar"] {
    right: 1rem;
}

.block-container {
    max-width: 900px;
    padding-top: 2.2rem;
    padding-bottom: 2.5rem;
}

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(24px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes fadeIn {
    from { opacity: 0; }
    to { opacity: 1; }
}
@keyframes floatLeaf {
    0%, 100% { transform: translateY(0) rotate(-1deg); }
    50% { transform: translateY(-8px) rotate(1deg); }
}
@keyframes glowPulse {
    0%, 100% { box-shadow: 0 0 18px rgba(72, 213, 151, 0.08); }
    50% { box-shadow: 0 0 30px rgba(72, 213, 151, 0.2); }
}
@keyframes backgroundPulse {
    from { filter: saturate(0.95); }
    to { filter: saturate(1.12); }
}
@keyframes borderGlow {
    0%, 100% { border-color: rgba(72, 213, 151, 0.22); }
    50% { border-color: rgba(72, 213, 151, 0.55); }
}

.hero {
    text-align: center;
    padding: 1.35rem 0 2.2rem;
    animation: fadeUp 0.9s cubic-bezier(.2,.7,.2,1) both;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    color: #B9F8D7;
    background: rgba(25, 105, 67, 0.24);
    border: 1px solid rgba(72, 213, 151, 0.38);
    border-radius: 999px;
    padding: 9px 18px;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 22px;
    backdrop-filter: blur(12px);
    animation: floatLeaf 4s ease-in-out infinite, glowPulse 4s ease-in-out infinite;
}
.hero-title {
    background: linear-gradient(110deg, #F0FFF6 8%, #91E6B8 48%, #35C982 88%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent !important;
    font-size: clamp(34px, 5.5vw, 54px);
    font-weight: 900;
    line-height: 1.12;
    letter-spacing: -1.8px;
    margin: 0;
    text-shadow: 0 0 32px rgba(72, 213, 151, 0.08);
}
.hero-title span {
    color: #48D597 !important;
}
.hero-description {
    color: var(--muted);
    font-size: 16px;
    line-height: 1.85;
    max-width: 560px;
    margin: 18px auto 0;
}

.section-label {
    color: #B9F8D7;
    font-size: 15px;
    font-weight: 750;
    margin-bottom: 12px;
    letter-spacing: 0.2px;
}

[data-testid="stFileUploader"] {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 20px !important;
    padding: 16px !important;
    animation: fadeUp 0.8s ease-out both, borderGlow 5s ease-in-out infinite;
    box-shadow: 0 12px 35px rgba(0, 0, 0, 0.22);
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}
[data-testid="stFileUploader"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 15px 38px rgba(20, 130, 78, 0.16);
}
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] small {
    color: var(--text) !important;
}
[data-testid="stFileUploader"] section {
    background: rgba(3, 15, 10, 0.7) !important;
    border: 1px dashed rgba(72, 213, 151, 0.42) !important;
    border-radius: 14px !important;
}
[data-testid="stFileUploader"] section:hover {
    background: rgba(17, 57, 37, 0.72) !important;
}
[data-testid="stFileUploader"] button {
    background: #123F2B !important;
    color: #DFFFF0 !important;
    border: 1px solid rgba(72, 213, 151, 0.35) !important;
    border-radius: 10px !important;
    transition: all 0.25s ease !important;
}
[data-testid="stFileUploader"] button:hover {
    background: #1A7048 !important;
    border-color: var(--neon-leaf) !important;
    transform: translateY(-1px);
}

[data-testid="stImage"] {
    animation: fadeIn 0.7s ease-out both;
}
[data-testid="stImage"] img {
    border-radius: 18px;
    border: 1px solid rgba(72, 213, 151, 0.2);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
}

.stButton > button {
    background: linear-gradient(110deg, #0D4A30, #16804F 55%, #20A66A) !important;
    color: #F2FFF7 !important;
    border: 1px solid rgba(91, 239, 171, 0.42) !important;
    border-radius: 14px !important;
    font-weight: 750 !important;
    padding: 13px 20px !important;
    letter-spacing: 0.2px;
    box-shadow: 0 7px 22px rgba(18, 128, 79, 0.18);
    transition: transform 0.25s ease, box-shadow 0.25s ease, filter 0.25s ease !important;
}
.stButton > button:hover {
    filter: brightness(1.13);
    transform: translateY(-3px);
    box-shadow: 0 10px 28px rgba(42, 210, 131, 0.25);
}
.stButton > button:active {
    transform: scale(0.98);
}

.result-card {
    background: linear-gradient(135deg, rgba(15, 53, 35, 0.94), rgba(5, 21, 14, 0.96));
    border: 1px solid rgba(72, 213, 151, 0.32);
    border-left: 5px solid #48D597;
    border-radius: 18px;
    padding: 24px;
    margin: 18px 0;
    animation: fadeUp 0.65s ease-out both, glowPulse 5s ease-in-out infinite;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
}
.result-label {
    color: #A4BCAF;
    font-size: 12px;
    font-weight: 750;
    letter-spacing: 1.3px;
    margin-bottom: 9px;
}
.result-name {
    color: #C6FFE0;
    font-size: 30px;
    font-weight: 900;
    text-transform: capitalize;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(13, 47, 31, 0.9), rgba(4, 18, 12, 0.92)) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 17px !important;
    animation: fadeUp 0.65s ease-out both;
}
[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
}
[data-testid="stMetricValue"] {
    color: #7CE8B1 !important;
    font-weight: 800 !important;
}

[data-testid="stProgress"] {
    background: rgba(22, 63, 42, 0.8) !important;
    border-radius: 999px !important;
    overflow: hidden;
}
[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #176B45, #48D597, #B9F8D7) !important;
    border-radius: 999px !important;
    box-shadow: 0 0 12px rgba(72, 213, 151, 0.28);
}

/* Probability bars: aligned labels, full-width tracks, and percentages */
.probability-row {
    display: grid;
    grid-template-columns: minmax(105px, 150px) minmax(80px, 1fr) 72px;
    align-items: center;
    gap: 14px;
    margin: 12px 0;
    padding: 10px 12px;
    background: rgba(8, 30, 20, 0.72);
    border: 1px solid rgba(72, 213, 151, 0.14);
    border-radius: 12px;
    animation: fadeUp 0.45s ease-out both;
}
.probability-label {
    color: #DDF7E8;
    font-size: 14px;
    font-weight: 650;
    overflow-wrap: anywhere;
}
.probability-track {
    width: 100%;
    height: 12px;
    background: rgba(32, 75, 51, 0.8);
    border-radius: 999px;
    overflow: hidden;
}
.probability-fill {
    display: block;
    height: 100%;
    min-width: 0;
    background: linear-gradient(90deg, #176B45, #48D597, #B9F8D7);
    border-radius: inherit;
    box-shadow: 0 0 12px rgba(72, 213, 151, 0.3);
    transition: width 0.8s cubic-bezier(.2,.7,.2,1);
}
.probability-number {
    color: #91E6B8;
    font-size: 14px;
    font-weight: 800;
    text-align: right;
    white-space: nowrap;
    padding-left: 6px;
    font-variant-numeric: tabular-nums;
}
@media screen and (max-width: 600px) {
    .probability-row {
        grid-template-columns: minmax(78px, 105px) minmax(50px, 1fr) 60px;
        gap: 8px;
        padding: 9px;
    }
    .probability-label, .probability-number { font-size: 12px; }
}

h1, h2, h3, h4 {
    color: #C6FFE0 !important;
}
p, label, [data-testid="stMarkdownContainer"] {
    color: inherit;
}
.stSpinner > div {
    border-top-color: #48D597 !important;
}

.footer {
    text-align: center;
    color: #789889;
    font-size: 13px;
    margin-top: 38px;
    padding: 18px 0;
    animation: fadeIn 1.2s ease-out both;
}
.footer span {
    color: #48D597;
    font-weight: 800;
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        transition-duration: 0.01ms !important;
    }
}
@media screen and (max-width: 600px) {
    .block-container {
        padding-top: 1.4rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .hero-title {
        font-size: 35px;
        letter-spacing: -1px;
    }
    .hero-description {
        font-size: 14px;
    }
    .result-name {
        font-size: 25px;
    }
}
/* Hide Streamlit element toolbar */
[data-testid="stElementToolbar"] {
    display: none !important;
    visibility: hidden !important;
}

/* Hide copy buttons */
[data-testid="stCopyButton"],
[data-testid="stCodeCopyButton"],
button[aria-label*="Copy"],
button[title*="Copy"] {
    display: none !important;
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
    dedent("""
<div class="hero">


<h1 class="hero-title">
        Smart Waste<br>
        <span>Classification</span>
</h1>

<p class="hero-description">
        A smarter way to identify waste.
        Upload an image and let artificial intelligence
        help.
</p>

</div>
"""),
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
        "♻️  Classify Image",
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
                    dedent(f"""
<div class="result-card">

<div class="result-label">
        ♻️ PREDICTED WASTE CATEGORY
</div>

<div class="result-name">
        {predicted_class.capitalize()}
</div>

</div>
"""),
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

                    safe_label = (
                        label.replace("&", "&amp;")
                        .replace("<", "&lt;")
                        .replace(">", "&gt;")
                        .replace('"', "&quot;")
                        .replace("'", "&#x27;")
                    )

                    probability_percent = max(
                        0.0,
                        min(probability * 100.0, 100.0)
                    )

                    st.markdown(
                        dedent(f'''
<div class="probability-row">
    <div class="probability-label">{safe_label}</div>
    <div class="probability-track">
        <div class="probability-fill" style="width: {probability_percent:.4f}%;"></div>
    </div>
    <div class="probability-number">{probability_percent:.2f}%</div>
</div>
'''),
                        unsafe_allow_html=True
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
    dedent("""
<div class="footer">

    ♻️ Computer Vision Project

<br>

    Smart Waste Classification ·
    Six waste categories

</div>
"""),
    unsafe_allow_html=True
)
