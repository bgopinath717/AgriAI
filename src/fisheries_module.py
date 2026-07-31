import os
import joblib
import numpy as np
import pandas as pd
import shap

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")


def load_fisheries_artifacts():
    """Loads trained fisheries ML model artifacts, encoder, and SHAP explainer."""
    rf = joblib.load(os.path.join(MODEL_DIR, "fisheries_rf_model.pkl"))
    gb = joblib.load(os.path.join(MODEL_DIR, "fisheries_gb_model.pkl"))
    ensemble = joblib.load(os.path.join(MODEL_DIR, "fisheries_ensemble_model.pkl"))
    le = joblib.load(os.path.join(MODEL_DIR, "fisheries_label_encoder.pkl"))
    features = joblib.load(os.path.join(MODEL_DIR, "fisheries_features.pkl"))
    explainer = shap.TreeExplainer(rf)
    return ensemble, rf, gb, le, features, explainer


def assess_water_quality_ml(water_temp: float, ph: float, dissolved_oxygen: float, turbidity: float, ammonia: float, salinity: float,
                            model=None, le=None, features=None, explainer=None):
    """Predicts fisheries water quality status using trained ML ensemble and returns real SHAP attributions."""
    if model is None or le is None or features is None or explainer is None:
        model, _, _, le, features, explainer = load_fisheries_artifacts()
    
    input_df = pd.DataFrame([[water_temp, ph, dissolved_oxygen, turbidity, ammonia, salinity]], columns=features)
    pred_idx = model.predict(input_df)[0]
    pred_status = le.inverse_transform([pred_idx])[0]
    pred_proba = model.predict_proba(input_df)[0][pred_idx]

    # Safe SHAP value extraction for multi-class tree explainers & Explanation objects
    raw_shap = explainer(input_df) if callable(explainer) and hasattr(explainer, "__call__") else explainer.shap_values(input_df)
    if hasattr(raw_shap, "values"):
        raw_shap = getattr(raw_shap, "values")

    if isinstance(raw_shap, list):
        class_shap = raw_shap[pred_idx][0]
    else:
        shap_arr = np.asarray(raw_shap)
        if shap_arr.ndim == 3:
            class_shap = shap_arr[0, :, pred_idx]
        else:
            class_shap = shap_arr[0]

    contrib = pd.Series(class_shap, index=features).sort_values(key=np.abs, ascending=False)
    
    # Generate human-centered recommendations based on ML prediction
    recommendations = []
    if "Anoxia" in pred_status or "DO" in pred_status:
        recommendations.append("Turn on paddle-wheel aerators/splashers immediately to raise dissolved oxygen levels above 5 mg/L.")
        recommendations.append("Suspend feeding temporarily to prevent oxygen consumption by uneaten feed breakdown.")
    elif "pH Imbalance" in pred_status:
        recommendations.append("Test source water pH and apply gradual liming (calcium carbonate) for low pH or agricultural gypsum for high pH.")
        recommendations.append("Avoid sudden water exchanges to prevent osmotic shock in fish.")
    elif "Turbidity" in pred_status:
        recommendations.append("Inspect runoff channels and inlet filters; allow clay/silt particles to settle.")
        recommendations.append("Consider applying alum/flocculants if turbidity stays above 100 NTU for extended periods.")
    elif "Ammonia" in pred_status:
        recommendations.append("Perform partial water exchange (20-30%) immediately to dilute toxic un-ionized ammonia.")
        recommendations.append("Reduce stocking density and feed ration until ammonia drops below 0.1 mg/L.")
    else:
        recommendations.append("Water quality parameters are optimal; maintain regular aeration and feeding schedule.")

    overall_risk = "HIGH" if "Anoxia" in pred_status or "Ammonia" in pred_status or "Stress" in pred_status or "Risk" in pred_status else "LOW"

    return {
        "predicted_status": pred_status,
        "confidence": float(pred_proba),
        "overall_risk": overall_risk,
        "shap_contributions": contrib,
        "input_features": input_df,
        "recommendations": recommendations
    }


def assess_water_quality(water_temp: float, ph: float, dissolved_oxygen: float, turbidity: float):
    """Fallback rule-based assessment."""
    alerts = []
    reasons = []

    if dissolved_oxygen < 3:
        alerts.append(("Dissolved oxygen: CRITICAL - fish kill risk", "high"))
        reasons.append(f"DO {dissolved_oxygen} mg/L is below 3 mg/L, a level associated with fish stress/mortality.")
    elif dissolved_oxygen < 5:
        alerts.append(("Dissolved oxygen: LOW", "medium"))
        reasons.append(f"DO {dissolved_oxygen} mg/L is below the commonly recommended 5 mg/L minimum for healthy growth.")

    if ph < 6.0 or ph > 9.0:
        alerts.append(("Water pH: OUT OF SAFE RANGE", "high"))
        reasons.append(f"pH {ph} is outside the 6.0-9.0 tolerable range for most farmed freshwater fish.")
    elif ph < 6.5 or ph > 8.5:
        alerts.append(("Water pH: borderline", "medium"))
        reasons.append(f"pH {ph} is outside the ideal 6.5-8.5 band, though still tolerable short-term.")

    if turbidity > 200:
        alerts.append(("Turbidity: EXTREMELY HIGH - severe gill stress risk", "high"))
        reasons.append(f"Turbidity {turbidity} NTU is extremely high, posing high risk of clogging gills and inhibiting photosynthesis.")
    elif turbidity > 100:
        alerts.append(("Turbidity: HIGH - gill stress risk", "medium"))
        reasons.append(f"Turbidity {turbidity} NTU is high, which can clog gills and block light for aquatic plants.")

    if water_temp > 32:
        alerts.append(("Water temperature: HIGH - lowers oxygen solubility", "medium"))
        reasons.append(f"Water temperature {water_temp}°C is high; warmer water holds less dissolved oxygen.")
    elif water_temp < 10:
        alerts.append(("Water temperature: CRITICAL LOW - hypothermia/dormancy risk", "high"))
        reasons.append(f"Water temperature {water_temp}°C is critically low, threatening fish survival and feeding.")
    elif water_temp < 15:
        alerts.append(("Water temperature: LOW - slows metabolism/feeding", "medium"))
        reasons.append(f"Water temperature {water_temp}°C is low, which slows feeding and growth for warm-water species.")

    if not alerts:
        alerts.append(("Water quality within normal range", "low"))
        reasons.append("All monitored parameters are within typical safe ranges for freshwater aquaculture.")

    recommendations = []
    severities = [a[1] for a in alerts]
    labels_lower = [a[0].lower() for a in alerts]
    if any("oxygen" in lab for lab in labels_lower):
        recommendations.append("Turn on aerators/paddle wheels; avoid overfeeding until dissolved oxygen recovers.")
    if any("ph" in lab for lab in labels_lower):
        recommendations.append("Test water source and consider gradual pH correction (e.g., liming for low pH).")
    if any("turbidity" in lab for lab in labels_lower):
        recommendations.append("Check for runoff/sediment sources; consider settling or filtration.")
    if any("temperature" in lab for lab in labels_lower):
        recommendations.append("Monitor feeding rate — adjust for reduced oxygen (if hot) or slower metabolism (if cold).")
    if not recommendations:
        recommendations.append("Continue routine monitoring; no immediate action required.")

    overall_risk = "HIGH" if "high" in severities else ("MEDIUM" if "medium" in severities else "LOW")

    return {
        "overall_risk": overall_risk,
        "alerts": alerts,
        "reasons": reasons,
        "recommendations": recommendations,
    }

