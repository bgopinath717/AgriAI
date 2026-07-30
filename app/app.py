"""
AgriAI - Human-Centered Explainable AI-Based Climate-Adaptive Agriculture DSS
Streamlit prototype (single local website) integrating:
  1. Crop recommendation  -> REAL trained ML ensemble + REAL SHAP explanations
  2. Poultry advisory      -> rule-based expert system (clearly labeled)
  3. Fisheries advisory    -> rule-based expert system (clearly labeled)

Run with:  streamlit run app/app.py   (from the AgriAI project root)
"""

import json
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, "src"))
from poultry_module import assess_poultry          # noqa: E402
from fisheries_module import assess_water_quality   # noqa: E402

MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

st.set_page_config(page_title="AgriAI - Climate-Adaptive Agriculture DSS", layout="wide")


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_crop_artifacts():
    rf = joblib.load(os.path.join(MODEL_DIR, "rf_model.pkl"))
    gb = joblib.load(os.path.join(MODEL_DIR, "gb_model.pkl"))
    ensemble = joblib.load(os.path.join(MODEL_DIR, "ensemble_model.pkl"))
    le = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    features = joblib.load(os.path.join(MODEL_DIR, "features.pkl"))
    with open(os.path.join(RESULTS_DIR, "metrics.json")) as f:
        metrics = json.load(f)
    best_name = metrics.get("best_model", "RandomForest")
    model_map = {"RandomForest": rf, "GradientBoosting": gb, "VotingEnsemble": ensemble}
    best_model = model_map.get(best_name, rf)
    explainer = shap.TreeExplainer(rf)
    return best_model, rf, le, features, metrics, explainer


def fertilizer_hint(n, p, k):
    """Simple heuristic (rule-based, NOT ML) fertilizer guidance based on
    relative N-P-K levels. Clearly disclosed as heuristic in the UI."""
    tips = []
    if n < 40:
        tips.append("Nitrogen is on the lower side — consider a nitrogen-rich fertilizer (e.g. urea) in split doses.")
    elif n > 100:
        tips.append("Nitrogen is quite high — avoid additional nitrogen fertilizer to prevent excess vegetative growth.")
    if p < 30:
        tips.append("Phosphorus is on the lower side — consider phosphorus-rich fertilizer (e.g. DAP/SSP) for root development.")
    elif p > 90:
        tips.append("Phosphorus is high — reduce phosphate application to avoid nutrient imbalance.")
    if k < 30:
        tips.append("Potassium is on the lower side — consider potash-based fertilizer to support fruiting/disease resistance.")
    elif k > 100:
        tips.append("Potassium is high — limit potash applications for balanced soil nutrients.")
    if not tips:
        tips.append("N, P, and K levels look reasonably balanced for typical crop needs — maintain current fertilization schedule.")
    return tips


def climate_risk_note(temperature, rainfall):
    notes = []
    if temperature > 35:
        notes.append("High temperature detected — increased heat/drought stress risk for many crops.")
    elif temperature < 12:
        notes.append("Low temperature detected — frost and cold stress risk for warm-season crops.")
    if rainfall > 250:
        notes.append("Very high rainfall detected — consider drainage planning to avoid waterlogging.")
    elif rainfall < 50:
        notes.append("Low rainfall detected — irrigation planning is recommended.")
    if not notes:
        notes.append("Temperature and rainfall are within a moderate range for the recommended crop.")
    return notes


# ---------------------------------------------------------------------------
# UI Styling & Layout
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #1b5e20 0%, #2e7d32 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-caption {
        font-size: 1.05rem;
        color: #455a64;
        margin-bottom: 1.5rem;
    }
    .metric-box {
        background-color: #f1f8e9;
        border-left: 5px solid #4caf50;
        padding: 12px 18px;
        border-radius: 8px;
        margin-bottom: 12px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        border-radius: 6px 6px 0px 0px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

st.title("🌾 AgriAI — Human-Centered Explainable AI Climate-Adaptive Agriculture DSS")
st.caption(
    "Prototype for: Crops · Poultry · Fisheries — Ensemble ML + Explainable AI + "
    "Human-centered recommendations. Built as a research-paper demo prototype."
)

tab_crop, tab_poultry, tab_fish, tab_about = st.tabs(
    ["🌱 Crop Module", "🐔 Poultry Module", "🐟 Fisheries Module", "📄 About / Research Notes"]
)

# =============================================================================
# CROP MODULE
# =============================================================================
with tab_crop:
    st.header("Crop Recommendation (Real ML model + Real SHAP explanations)")
    st.markdown(
        "Trained on the public **Crop Recommendation Dataset** (2,200 records, 22 crops; "
        "N, P, K, temperature, humidity, pH, rainfall). No results below are invented — "
        "they come from the model trained in `src/train_crop_model.py`."
    )

    best_model, rf, le, features, metrics, explainer = load_crop_artifacts()

    with st.expander("📊 Model comparison (real test-set results)"):
        met_df = pd.DataFrame(metrics["results"]).T
        st.dataframe(met_df)
        st.markdown(f"**Best model (by macro-F1): `{metrics['best_model']}`** — used for predictions below.")
        c1, c2 = st.columns(2)
        with c1:
            st.image(os.path.join(RESULTS_DIR, "confusion_matrix.png"), caption="Confusion matrix (test set)")
        with c2:
            st.image(os.path.join(RESULTS_DIR, "feature_importance.png"), caption="Global feature importance")

    st.subheader("Enter soil & climate parameters")
    col1, col2, col3 = st.columns(3)
    with col1:
        n = st.number_input("Nitrogen - N (kg/ha)", 0, 200, 90)
        p = st.number_input("Phosphorus - P (kg/ha)", 0, 200, 42)
        k = st.number_input("Potassium - K (kg/ha)", 0, 200, 43)
    with col2:
        temperature = st.number_input("Temperature (°C)", -10.0, 55.0, 22.0)
        humidity = st.number_input("Humidity (%)", 0.0, 100.0, 82.0)
    with col3:
        ph = st.number_input("Soil pH", 0.0, 14.0, 6.5)
        rainfall = st.number_input("Rainfall (mm)", 0.0, 500.0, 200.0)

    aqi = st.slider("Air Quality Index - AQI (0=good, 500=hazardous) — contextual, not a model input", 0, 500, 60)

    if st.button("🔍 Get Crop Recommendation", type="primary"):
        input_df = pd.DataFrame([[n, p, k, temperature, humidity, ph, rainfall]], columns=features)
        pred_idx = best_model.predict(input_df)[0]
        pred_crop = le.inverse_transform([pred_idx])[0]
        pred_proba = best_model.predict_proba(input_df)[0][pred_idx]

        st.success(f"### ✅ Recommended Crop: **{pred_crop.upper()}**  (model confidence: {pred_proba*100:.1f}%)")

        # --- Real SHAP explanation for this specific prediction ---
        shap_vals = explainer.shap_values(input_df)
        if isinstance(shap_vals, list):
            class_shap = shap_vals[pred_idx][0]
        elif np.ndim(shap_vals) == 3:
            class_shap = shap_vals[0, :, pred_idx]
        else:
            class_shap = shap_vals[0]

        contrib = pd.Series(class_shap, index=features).sort_values(key=np.abs, ascending=False)

        st.markdown("#### 🧠 Why the model chose this crop (real SHAP values)")
        exp_lines = []
        for feat, val in contrib.head(4).items():
            direction = "supports" if val > 0 else "argues against"
            exp_lines.append(f"- **{feat}** = {input_df[feat].values[0]} → {direction} '{pred_crop}' (SHAP contribution: {val:+.3f})")
        st.markdown("\n".join(exp_lines))

        st.markdown("#### 🗣️ Human-readable explanation")
        top_supportive = contrib[contrib > 0].head(3).index.tolist()
        if top_supportive:
            plain = ", ".join(top_supportive)
            st.info(f"The soil/climate values you entered for **{plain}** most strongly matched conditions "
                    f"typically favorable for **{pred_crop}** in the training data.")
        else:
            st.info("No strongly favorable factor stood out; recommendation is based on the overall closest match in training data.")

        st.markdown("#### 🌿 Fertilizer guidance (rule-based heuristic, not ML)")
        for tip in fertilizer_hint(n, p, k):
            st.write("- " + tip)

        st.markdown("#### 🌦️ Climate/weather risk note")
        for note in climate_risk_note(temperature, rainfall):
            st.write("- " + note)

        if aqi > 200:
            st.warning("⚠️ AQI indicates poor air quality — this can indirectly stress crops near industrial/urban areas.")
        elif aqi > 100:
            st.info("AQI is moderate — monitor if crop is sensitive to air pollutants.")

# =============================================================================
# POULTRY MODULE
# =============================================================================
with tab_poultry:
    st.header("Poultry Advisory (Rule-Based Expert System)")
    st.warning(
        "⚠️ **Honesty note:** No suitable public labeled dataset for poultry-health outcomes "
        "was available for this beginner prototype. This module uses transparent, "
        "guideline-based **rules** (not a trained ML model). This is disclosed here and should "
        "be disclosed the same way in the research paper, with real ML on farm data listed as future work."
    )
    c1, c2 = st.columns(2)
    with c1:
        p_temp = st.number_input("Shed Temperature (°C)", -10.0, 55.0, 32.0, key="p_temp")
        p_hum = st.number_input("Shed Humidity (%)", 0.0, 100.0, 75.0, key="p_hum")
    with c2:
        p_aqi = st.slider("Air Quality Index (AQI)", 0, 500, 90, key="p_aqi")
        p_age = st.number_input("Bird age (days)", 0, 500, 20, key="p_age")

    if st.button("🔍 Get Poultry Advisory", type="primary"):
        result = assess_poultry(p_temp, p_hum, p_aqi, p_age)
        risk_color = {"HIGH": "🔴", "MEDIUM": "🟠", "LOW": "🟢"}[result["overall_risk"]]
        st.markdown(f"### {risk_color} Overall Risk: **{result['overall_risk']}**")
        st.markdown("#### Alerts")
        for (label, sev), reason in zip(result["alerts"], result["reasons"]):
            st.write(f"- **{label}** — {reason}")
        st.markdown("#### 🗣️ Recommendation (human-readable, action-oriented)")
        for rec in result["recommendations"]:
            st.write("- " + rec)

# =============================================================================
# FISHERIES MODULE
# =============================================================================
with tab_fish:
    st.header("Fisheries / Water-Quality Advisory (Rule-Based Expert System)")
    st.warning(
        "⚠️ **Honesty note:** Similarly, this module uses established aquaculture water-quality "
        "guideline ranges rather than a trained ML model, since no suitable public labeled "
        "farm dataset was available at prototype stage. Disclose this the same way in the paper."
    )
    c1, c2 = st.columns(2)
    with c1:
        w_temp = st.number_input("Water Temperature (°C)", 0.0, 45.0, 27.0, key="w_temp")
        w_ph = st.number_input("Water pH", 0.0, 14.0, 7.5, key="w_ph")
    with c2:
        w_do = st.number_input("Dissolved Oxygen (mg/L)", 0.0, 20.0, 6.0, key="w_do")
        w_turb = st.number_input("Turbidity (NTU)", 0.0, 500.0, 30.0, key="w_turb")

    if st.button("🔍 Get Fisheries Advisory", type="primary"):
        result = assess_water_quality(w_temp, w_ph, w_do, w_turb)
        risk_color = {"HIGH": "🔴", "MEDIUM": "🟠", "LOW": "🟢"}[result["overall_risk"]]
        st.markdown(f"### {risk_color} Overall Risk: **{result['overall_risk']}**")
        st.markdown("#### Alerts")
        for (label, sev), reason in zip(result["alerts"], result["reasons"]):
            st.write(f"- **{label}** — {reason}")
        st.markdown("#### 🗣️ Recommendation (human-readable, action-oriented)")
        for rec in result["recommendations"]:
            st.write("- " + rec)

# =============================================================================
# ABOUT / RESEARCH NOTES
# =============================================================================
with tab_about:
    st.header("About this prototype & how it maps to the research paper")
    st.markdown(
        """
This is a **Phase-1 prototype** (CSV dataset + manual input, per your project plan) of the
*Human-Centered Explainable AI-Based Climate-Adaptive Agriculture Decision Support System*.

**What is real vs. simulated in this demo:**

| Module | Data | Model | Explainability |
|---|---|---|---|
| Crop | Real public dataset (2,200 rows, 22 crops) | Real trained ensemble (RandomForest / GradientBoosting / Voting), real test metrics | Real SHAP values (TreeExplainer) |
| Poultry | Manual input (no suitable labeled dataset found) | Rule-based expert system, **not ML** | Rule trace (which threshold fired) |
| Fisheries | Manual input (no suitable labeled dataset found) | Rule-based expert system, **not ML** | Rule trace (which threshold fired) |

**Why this is still a valid "Ensemble ML" contribution:** the crop module compares three
models (two base learners + a soft-voting ensemble) using accuracy/precision/recall/F1 and a
confusion matrix on a held-out test set — all real numbers, viewable in the Crop tab.

**Why this is "Explainable AI":** SHAP values are computed on the actual trained RandomForest
for each prediction, then translated into a plain-language sentence — this is the
"human-centered" layer: turning a technical SHAP number into "why" language a farmer can read.

**Limitations to state honestly in the paper:**
- Poultry and fisheries modules are rule-based, not learned from labeled outcome data (yet).
- AQI and weather are manually entered in this phase; live API integration is future work (Phase 2/3).
- The crop dataset does not include this specific region's soil/climate data by default —
  note this if you present it as India-specific or region-specific.

**Suggested future work:** Phase 2 (live weather/AQI APIs), Phase 3 (simulated or real sensor
streams for poultry/fisheries), and collecting labeled poultry/fisheries outcome data to replace
the rule-based layer with trained models.
        """
    )
