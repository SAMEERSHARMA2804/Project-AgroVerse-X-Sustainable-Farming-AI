import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from pathlib import Path
from sustainability import score

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AgroVerse-X | Sustainable Farming AI",
    page_icon="🌾",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "yield_model.pkl"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        from train_model import train_model
        train_model()
    return joblib.load(MODEL_PATH)

model = load_model()

# ---------------- CUSTOM CSS + BACKGROUND ----------------
st.markdown("""
<style>
body {
    background-image: url("https://images.unsplash.com/photo-1501004318641-b39e6451bec6");
    background-size: cover;
    background-attachment: fixed;
}
.main {
    background: rgba(14,17,23,0.88);
    padding: 30px;
}
.glass {
    background: rgba(255, 255, 255, 0.07);
    border-radius: 20px;
    padding: 25px;
    border: 1px solid rgba(255,255,255,0.1);
    box-shadow: 0 10px 40px rgba(0,0,0,0.4);
}
.metric {
    font-size: 36px;
    font-weight: 700;
}
.footer {
    text-align: center;
    color: #9ca3af;
    margin-top: 50px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("""
<div class="glass">
<h1>🌍 AgroVerse-X</h1>
<h3>AI Platform for Sustainable & Climate-Smart Agriculture</h3>
<p>Machine Learning, Data Science & Satellite Intelligence to empower farmers</p>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------- INPUT SECTION ----------------
col1, col2 = st.columns([1, 2])

with col1:
    st.markdown("<div class='glass'>", unsafe_allow_html=True)
    st.subheader("🌱 Farm Input Parameters")

    rainfall = st.slider("🌧 Rainfall (mm)", 300, 1200, 600)
    temperature = st.slider("🌡 Temperature (°C)", 15, 40, 28)
    fertilizer = st.slider("🧪 Fertilizer (kg/acre)", 20, 100, 50)
    soil = st.slider("🟤 Soil Quality (1–5)", 1, 5, 3)

    run = st.button("🚀 Run AI Analysis")
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- AI OUTPUTS ----------------
with col2:
    if run:
        prediction = model.predict([[rainfall, temperature, fertilizer, soil]])[0]
        sustain = score(fertilizer, rainfall)

        st.markdown("<div class='glass'>", unsafe_allow_html=True)
        st.subheader("📊 AI Predictions")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"<div class='metric'>🌾 {prediction:.2f}</div>", unsafe_allow_html=True)
            st.caption("Predicted Yield (tons / acre)")

        with c2:
            st.markdown(f"<div class='metric'>🌱 {sustain:.1f}</div>", unsafe_allow_html=True)
            st.caption("Sustainability Score / 100")

        st.markdown("</div>", unsafe_allow_html=True)

        # ---------------- INPUT IMPACT BAR CHART ----------------
        chart_data = pd.DataFrame({
            "Factor": ["Rainfall", "Temperature", "Fertilizer", "Soil Quality"],
            "Value": [rainfall, temperature, fertilizer, soil * 20]
        })

        fig_bar = go.Figure(
            data=[go.Bar(
                x=chart_data["Factor"],
                y=chart_data["Value"],
                marker=dict(color=["#22c55e", "#38bdf8", "#f97316", "#a855f7"])
            )]
        )

        fig_bar.update_layout(
            title="🌦 Input Impact Overview",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="white"
        )

        st.markdown("<div class='glass'>", unsafe_allow_html=True)
        st.plotly_chart(fig_bar, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # ---------------- SATELLITE IMAGE SIMULATION ----------------
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<div class='glass'><h2>🛰 Satellite Vegetation Health (NDVI Simulation)</h2></div>", unsafe_allow_html=True)

        np.random.seed(42)
        ndvi = np.random.uniform(0.2, 0.9, (30, 30))

        fig_ndvi, ax = plt.subplots(figsize=(6, 6))
        cax = ax.imshow(ndvi, cmap="YlGn")
        ax.set_title("Simulated NDVI Crop Health Map")
        ax.axis("off")
        fig_ndvi.colorbar(cax, label="Vegetation Index (NDVI)")

        st.markdown("<div class='glass'>", unsafe_allow_html=True)
        st.pyplot(fig_ndvi)
        st.markdown("</div>", unsafe_allow_html=True)

        # ---------------- CLIMATE TIME-SERIES FORECAST ----------------
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<div class='glass'><h2>📈 Climate Time-Series Forecast (Rainfall)</h2></div>", unsafe_allow_html=True)

        months = pd.date_range("2023-01", periods=24, freq="ME")
        historical_rainfall = np.random.randint(400, 900, 24)

        future_months = pd.date_range(months[-1], periods=7, freq="M")[1:]
        forecast_rainfall = historical_rainfall[-6:] + np.random.randint(-50, 80, 6)

        df_hist = pd.DataFrame({"Month": months, "Rainfall": historical_rainfall})
        df_fore = pd.DataFrame({"Month": future_months, "Rainfall": forecast_rainfall})

        fig_climate = go.Figure()
        fig_climate.add_trace(go.Scatter(
            x=df_hist["Month"], y=df_hist["Rainfall"],
            mode="lines+markers", name="Historical Rainfall"
        ))
        fig_climate.add_trace(go.Scatter(
            x=df_fore["Month"], y=df_fore["Rainfall"],
            mode="lines+markers", name="Forecast Rainfall",
            line=dict(dash="dash")
        ))
        fig_climate.update_layout(
            title="Rainfall Time-Series Forecast",
            xaxis_title="Month",
            yaxis_title="Rainfall (mm)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="white"
        )

        st.markdown("<div class='glass'>", unsafe_allow_html=True)
        st.plotly_chart(fig_climate, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
AgroVerse-X © 2025 | Final Year CSE Project | AI • Data Science • Sustainability
</div>
""", unsafe_allow_html=True)
