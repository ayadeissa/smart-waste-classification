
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
