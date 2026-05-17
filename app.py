"""
Mobile Price Classification System
Author: Aarush Bansal
A Streamlit web application that predicts mobile phone price categories
using a KNN classifier trained on Kaggle's Mobile Price Classification dataset.
"""

import streamlit as st
import numpy as np
import joblib

# ── Page Configuration ──────────────────────────────────────────────
st.set_page_config(
    page_title="Mobile Price Classifier",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Import Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    /* ── Global ── */
    html, body, [class*="css"],
    h1, h2, h3, h4, h5, h6, p, span, div, a, li, td, th,
    input, textarea, select, button, label {
        font-family: 'Inter', sans-serif !important;
    }

    /* Preserve Streamlit icon fonts */
    [data-testid="stIconMaterial"],
    .material-symbols-rounded,
    .material-icons {
        font-family: 'Material Symbols Rounded', 'Material Icons' !important;
    }

    .stApp {
        background: #FFFFFF;
    }

    /* ── Header Banner ── */
    .hero-banner {
        background: linear-gradient(135deg, #FF4B2B 0%, #FF8C42 30%, #FF4B2B 60%, #D32F2F 100%);
        border-radius: 20px;
        padding: 2.5rem 3rem;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
        box-shadow: 0 20px 60px rgba(255, 75, 43, 0.3);
    }

    .hero-banner::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 400px;
        height: 400px;
        background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
        border-radius: 50%;
    }

    .hero-banner::after {
        content: '';
        position: absolute;
        bottom: -30%;
        left: 10%;
        width: 300px;
        height: 300px;
        background: radial-gradient(circle, rgba(255,255,255,0.05) 0%, transparent 70%);
        border-radius: 50%;
    }

    .hero-title {
        font-size: 2.5rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0;
        letter-spacing: -1px;
        text-shadow: 0 2px 10px rgba(0,0,0,0.2);
        position: relative;
        z-index: 1;
    }

    .hero-subtitle {
        font-size: 1.1rem;
        font-weight: 400;
        color: rgba(255,255,255,0.85);
        margin-top: 0.5rem;
        position: relative;
        z-index: 1;
    }

    /* ── Section Cards ── */
    .section-card {
        background: #FFFFFF;
        border: 1px solid #E0E0E0;
        border-radius: 16px;
        padding: 2rem;
        margin-bottom: 1.5rem;
        transition: all 0.3s ease;
        box-shadow: 0 2px 12px rgba(0,0,0,0.04);
    }

    .section-card:hover {
        border-color: #FF4B2B;
        box-shadow: 0 8px 30px rgba(255, 75, 43, 0.1);
    }

    .section-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #111111;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    .section-title span {
        background: linear-gradient(135deg, #FF4B2B, #FF8C42);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }

    /* ── Feature Labels ── */
    .feature-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #666;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.3rem;
    }

    .feature-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #FF4B2B;
    }

    /* ── Result Box ── */
    .result-box {
        border-radius: 20px;
        padding: 2.5rem;
        text-align: center;
        margin-top: 1rem;
        position: relative;
        overflow: hidden;
    }

    .result-box::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0; bottom: 0;
        background: inherit;
        filter: blur(40px);
        opacity: 0.3;
        z-index: 0;
    }

    .result-category {
        font-size: 2.2rem;
        font-weight: 800;
        color: #FFFFFF;
        text-shadow: 0 2px 15px rgba(0,0,0,0.2);
        position: relative;
        z-index: 1;
    }

    .result-label {
        font-size: 0.9rem;
        font-weight: 500;
        color: rgba(255,255,255,0.8);
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 0.5rem;
        position: relative;
        z-index: 1;
    }

    .result-emoji {
        font-size: 3.5rem;
        margin-bottom: 0.5rem;
        position: relative;
        z-index: 1;
    }

    /* Color variants for results */
    .result-low {
        background: linear-gradient(135deg, #333333, #222222);
        border: 2px solid #555;
        box-shadow: 0 15px 40px rgba(0,0,0,0.15);
    }

    .result-mid {
        background: linear-gradient(135deg, #2E7D32, #1B5E20);
        border: 2px solid #4CAF50;
        box-shadow: 0 15px 40px rgba(76,175,80,0.25);
    }

    .result-premium {
        background: linear-gradient(135deg, #E65100, #BF360C);
        border: 2px solid #FF8C42;
        box-shadow: 0 15px 40px rgba(255,140,66,0.25);
    }

    .result-ultra {
        background: linear-gradient(135deg, #FF4B2B, #D32F2F);
        border: 2px solid #FF4B2B;
        box-shadow: 0 15px 40px rgba(255,75,43,0.3);
    }

    /* ── Hide Sidebar ── */
    section[data-testid="stSidebar"] {
        display: none !important;
    }

    /* ── Slider Styling ── */
    .stSlider > div > div > div > div {
        background: #FF4B2B !important;
    }

    .stSlider > div > div > div > div > div {
        background: #FF4B2B !important;
        border: 3px solid #FFFFFF !important;
        box-shadow: 0 2px 8px rgba(255, 75, 43, 0.3) !important;
    }

    /* ── Button ── */
    .stButton > button {
        background: linear-gradient(135deg, #FF4B2B, #FF8C42) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.8rem 2rem !important;
        font-weight: 700 !important;
        font-size: 1.1rem !important;
        letter-spacing: 0.5px !important;
        width: 100% !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 8px 25px rgba(255, 75, 43, 0.3) !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 12px 35px rgba(255, 75, 43, 0.5) !important;
    }

    .stButton > button:active {
        transform: translateY(0) !important;
    }


    /* ── Divider ── */
    .custom-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #FF4B2B, transparent);
        margin: 2rem 0;
        border: none;
    }

    /* ── Footer ── */
    .footer {
        text-align: center;
        color: #999;
        font-size: 0.8rem;
        padding: 2rem 0 1rem;
        margin-top: 3rem;
        border-top: 1px solid #E0E0E0;
    }

    .footer a {
        color: #FF4B2B;
        text-decoration: none;
    }

    /* Hide Streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* ── Animations ── */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .animate-in {
        animation: fadeInUp 0.6s ease-out forwards;
    }

    /* Feature info grid */
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 1rem;
    }

    .feature-card {
        background: #F9F9F9;
        border: 1px solid #E8E8E8;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        transition: all 0.3s ease;
    }

    .feature-card:hover {
        border-color: #FF4B2B;
        transform: translateY(-3px);
        box-shadow: 0 10px 25px rgba(255, 75, 43, 0.1);
    }

    .feature-icon {
        font-size: 1.8rem;
        margin-bottom: 0.3rem;
    }

    .feature-name {
        font-size: 0.75rem;
        color: #888;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
    }

    .feature-val {
        font-size: 1.3rem;
        font-weight: 700;
        color: #FF4B2B;
        margin-top: 0.2rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Load Model & Scaler ────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

try:
    model, scaler = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"⚠️ Model files not found. Please run `python train_model.py` first.\n\nError: {e}")




# ── Hero Banner ─────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner animate-in">
    <div class="hero-title">📱 Mobile Price Classifier</div>
    <div class="hero-subtitle">
        Predict mobile phone price range using machine learning — powered by KNN algorithm
    </div>
</div>
""", unsafe_allow_html=True)


# ── Input Section ───────────────────────────────────────────────────
st.markdown("""
<div class="section-card animate-in">
    <div class="section-title">⚙️ <span>Configure Phone Specifications</span></div>
</div>
""", unsafe_allow_html=True)

# Feature sliders — arranged in 2 columns
col1, col2 = st.columns(2)

with col1:
    ram = st.slider(
        "🧠 RAM (MB)",
        min_value=256, max_value=3998, value=2048, step=1,
        help="Higher RAM usually means higher price"
    )
    battery_power = st.slider(
        "🔋 Battery Power (mAh)",
        min_value=501, max_value=1998, value=1200, step=1,
        help="Total energy a battery can store"
    )
    fc = st.slider(
        "📸 Front Camera (MP)",
        min_value=0, max_value=19, value=5, step=1,
        help="Front camera megapixels"
    )

with col2:
    int_memory = st.slider(
        "💾 Internal Memory (GB)",
        min_value=2, max_value=64, value=32, step=1,
        help="Internal storage capacity"
    )
    px_height = st.slider(
        "📐 Pixel Height (px)",
        min_value=0, max_value=1960, value=800, step=1,
        help="Screen pixel resolution height"
    )
    mobile_wt = st.slider(
        "⚖️ Weight (grams)",
        min_value=80, max_value=200, value=140, step=1,
        help="Weight of the mobile phone"
    )


# ── Selected Features Summary ──────────────────────────────────────
st.markdown(f"""
<div class="section-card">
    <div class="section-title">📋 <span>Your Configuration</span></div>
    <div class="feature-grid">
        <div class="feature-card">
            <div class="feature-icon">🧠</div>
            <div class="feature-name">RAM</div>
            <div class="feature-val">{ram} MB</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">🔋</div>
            <div class="feature-name">Battery</div>
            <div class="feature-val">{battery_power} mAh</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">📸</div>
            <div class="feature-name">Front Cam</div>
            <div class="feature-val">{fc} MP</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">💾</div>
            <div class="feature-name">Storage</div>
            <div class="feature-val">{int_memory} GB</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">📐</div>
            <div class="feature-name">Pixel Height</div>
            <div class="feature-val">{px_height} px</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">⚖️</div>
            <div class="feature-name">Weight</div>
            <div class="feature-val">{mobile_wt} g</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ── Divider ─────────────────────────────────────────────────────────
st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)


# ── Predict Button ──────────────────────────────────────────────────
predict_clicked = st.button("🔮  Predict Price Category", use_container_width=True)

if predict_clicked and model_loaded:
    # Prepare input: order must match training — ram, battery_power, fc, int_memory, px_height, mobile_wt
    input_data = np.array([[ram, battery_power, fc, int_memory, px_height, mobile_wt]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    # Category mapping
    categories = {
        0: {"name": "Low-end", "emoji": "💰", "css": "result-low",
            "desc": "Budget-friendly phone with basic features"},
        1: {"name": "Mid-range", "emoji": "💵", "css": "result-mid",
            "desc": "Good balance of performance and price"},
        2: {"name": "Premium", "emoji": "💎", "css": "result-premium",
            "desc": "High-end features with top-tier specs"},
        3: {"name": "Ultra", "emoji": "🚀", "css": "result-ultra",
            "desc": "Flagship device with cutting-edge technology"}
    }

    cat = categories[prediction]

    # Success animation
    st.balloons()

    # Result card
    st.markdown(f"""
    <div class="result-box {cat['css']} animate-in">
        <div class="result-emoji">{cat['emoji']}</div>
        <div class="result-label">Predicted Price Category</div>
        <div class="result-category">{cat['name']}</div>
        <div style="color: rgba(255,255,255,0.6); margin-top: 0.8rem; font-size: 0.95rem; position: relative; z-index: 1;">
            {cat['desc']}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Show prediction details in an expander
    with st.expander("🔍 View Prediction Details"):
        st.markdown("**Input Features (raw):**")
        input_dict = {
            "RAM (MB)": ram,
            "Battery Power (mAh)": battery_power,
            "Front Camera (MP)": fc,
            "Internal Memory (GB)": int_memory,
            "Pixel Height (px)": px_height,
            "Weight (g)": mobile_wt
        }
        for k, v in input_dict.items():
            st.write(f"  • **{k}:** {v}")

        st.markdown("**Scaled Input:**")
        st.write(input_scaled[0].tolist())

        st.markdown(f"**Predicted Class:** `{prediction}` → **{cat['name']}**")

elif predict_clicked and not model_loaded:
    st.error("❌ Model not loaded. Run `python train_model.py` first!")


# ── Footer ──────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Built with ❤️ by <strong>Aarush Bansal</strong> · Powered by 
    <strong>Streamlit</strong> & <strong>Scikit-learn</strong> · 
    Dataset from <a href="https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification" target="_blank">Kaggle</a>
</div>
""", unsafe_allow_html=True)
