import os
import joblib
import numpy as np
import pandas as pd
import shap

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")


def load_poultry_artifacts():
    """Loads trained poultry ML model artifacts, encoder, and SHAP explainer."""
    rf = joblib.load(os.path.join(MODEL_DIR, "poultry_rf_model.pkl"))
    gb = joblib.load(os.path.join(MODEL_DIR, "poultry_gb_model.pkl"))
    ensemble = joblib.load(os.path.join(MODEL_DIR, "poultry_ensemble_model.pkl"))
    le = joblib.load(os.path.join(MODEL_DIR, "poultry_label_encoder.pkl"))
    features = joblib.load(os.path.join(MODEL_DIR, "poultry_features.pkl"))
    explainer = shap.TreeExplainer(rf)
    return ensemble, rf, gb, le, features, explainer


def assess_poultry_ml(temperature: float, humidity: float, aqi: float, bird_age: float, feed_intake: float, water_intake: float,
                       model=None, le=None, features=None, explainer=None):
    """Predicts poultry health status using trained ML ensemble and returns real SHAP attributions."""
    if model is None or le is None or features is None or explainer is None:
        model, _, _, le, features, explainer = load_poultry_artifacts()
    
    input_df = pd.DataFrame([[temperature, humidity, aqi, bird_age, feed_intake, water_intake]], columns=features)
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
    if "Heat Stress" in pred_status:
        recommendations.append("Increase shed ventilation/fans immediately and ensure constant cold drinking water.")
        recommendations.append("Activate misting/foggers if shed temperature remains above 32°C.")
    elif "Cold Stress" in pred_status:
        recommendations.append("Increase brooder heating and close side curtains to prevent cold drafts.")
        recommendations.append("Monitor young chick huddling behavior near heat sources.")
    elif "Respiratory" in pred_status:
        recommendations.append("Improve exhaust ventilation rate to exhaust ammonia and airborne dust particles.")
        recommendations.append("Check litter moisture and replace damp bedding to reduce gas emissions.")
    elif "Dehydration" in pred_status:
        recommendations.append("Inspect drinker lines/nipples for blockages and supplement electrolyte solution.")
        recommendations.append("Verify water temperature and intake rates across all drinker lines.")
    else:
        recommendations.append("Maintain optimal shed climate parameters and routine feeding schedule.")

    overall_risk = "HIGH" if "Stress" in pred_status or "Risk" in pred_status else "LOW"

    return {
        "predicted_status": pred_status,
        "confidence": float(pred_proba),
        "overall_risk": overall_risk,
        "shap_contributions": contrib,
        "input_features": input_df,
        "recommendations": recommendations
    }


def assess_poultry(temperature: float, humidity: float, aqi: float, bird_age_days: int):
    """Fallback rule-based assessment."""
    alerts = []
    reasons = []

    if bird_age_days <= 7:
        if temperature < 30:
            alerts.append(("Cold stress risk for young chicks: HIGH", "high"))
            reasons.append(f"Chicks under 7 days old require brooder temperatures of 32-35°C; {temperature}°C is too cold.")
        elif temperature > 36:
            alerts.append(("Heat stress risk for chicks: SEVERE", "high"))
            reasons.append(f"Temperature {temperature}°C exceeds safe brooding limit (36°C) for young chicks.")
    else:
        if temperature >= 35:
            alerts.append(("Heat stress risk: SEVERE", "high"))
            reasons.append(f"Temperature {temperature}°C is at/above 35°C, a severe heat-stress threshold for poultry.")
        elif temperature >= 30:
            alerts.append(("Heat stress risk: MODERATE", "medium"))
            reasons.append(f"Temperature {temperature}°C is in the 30-35°C range where birds start panting and reducing feed intake.")
        elif temperature < 15:
            alerts.append(("Cold stress risk: MODERATE", "medium"))
            reasons.append(f"Temperature {temperature}°C is below 15°C, causing cold stress for adult birds.")

    if humidity > 80:
        alerts.append(("High humidity: ammonia/litter risk", "medium"))
        reasons.append(f"Humidity {humidity}% is above 80%, increasing litter dampness and ammonia build-up risk.")
    elif humidity < 40:
        alerts.append(("Low humidity: dust/respiratory risk", "low"))
        reasons.append(f"Humidity {humidity}% is below 40%, which can increase dust and dehydration risk.")

    if aqi > 200:
        alerts.append(("Air quality: POOR - ventilation action needed", "high"))
        reasons.append(f"AQI {aqi} is in the 'Very Poor/Severe' range, harmful to bird respiratory health.")
    elif aqi > 100:
        alerts.append(("Air quality: MODERATE concern", "medium"))
        reasons.append(f"AQI {aqi} is above 100 ('Moderate/Poor'), ventilation should be checked.")

    if not alerts:
        alerts.append(("Conditions within normal range", "low"))
        reasons.append("All monitored parameters are within typical comfortable ranges for poultry.")

    recommendations = []
    severities = [a[1] for a in alerts]
    labels_lower = [a[0].lower() for a in alerts]
    if any("heat stress" in lab for lab in labels_lower):
        recommendations.append("Increase ventilation/fans and ensure constant cool water availability; consider misting/cooling pads if severe.")
    if any("cold stress" in lab for lab in labels_lower):
        recommendations.append("Provide supplemental brooder heat and reduce drafts, especially for young chicks.")
    if any("humidity" in lab for lab in labels_lower):
        recommendations.append("Improve litter management and airflow to reduce ammonia build-up.")
    if any("air quality" in lab for lab in labels_lower):
        recommendations.append("Increase fresh-air exchange/ventilation to reduce indoor pollutant build-up.")
    if not recommendations:
        recommendations.append("Continue routine monitoring; no immediate action required.")

    overall_risk = "HIGH" if "high" in severities else ("MEDIUM" if "medium" in severities else "LOW")

    return {
        "overall_risk": overall_risk,
        "alerts": alerts,
        "reasons": reasons,
        "recommendations": recommendations,
    }

