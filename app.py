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
