"""
poultry_module.py
------------------
POULTRY ADVISORY MODULE.

IMPORTANT / HONESTY NOTE (must be reflected in the paper too):
No public, reliable, labeled dataset mapping (temperature, humidity, AQI, bird age)
-> a validated poultry-health outcome was found for a beginner-level prototype.
Rather than inventing one, this module uses a transparent, literature-informed
RULE-BASED expert system (thresholds drawn from common poultry-farming guidance
on heat stress, cold stress and air quality). This is explicitly NOT a trained
machine-learning model, and the paper should describe it as a rule-based
decision layer used to demonstrate the "poultry" arm of the integrated DSS,
with real ML for this arm listed as future work once a suitable dataset/farm
data is available.
"""

def assess_poultry(temperature: float, humidity: float, aqi: float, bird_age_days: int):
    alerts = []
    reasons = []

    # Heat stress & Cold stress with chick brooding age consideration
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

    # Humidity
    if humidity > 80:
        alerts.append(("High humidity: ammonia/litter risk", "medium"))
        reasons.append(f"Humidity {humidity}% is above 80%, increasing litter dampness and ammonia build-up risk.")
    elif humidity < 40:
        alerts.append(("Low humidity: dust/respiratory risk", "low"))
        reasons.append(f"Humidity {humidity}% is below 40%, which can increase dust and dehydration risk.")

    # Air quality (AQI, standard 0-500 scale)
    if aqi > 200:
        alerts.append(("Air quality: POOR - ventilation action needed", "high"))
        reasons.append(f"AQI {aqi} is in the 'Very Poor/Severe' range, harmful to bird respiratory health.")
    elif aqi > 100:
        alerts.append(("Air quality: MODERATE concern", "medium"))
        reasons.append(f"AQI {aqi} is above 100 ('Moderate/Poor'), ventilation should be checked.")

    if not alerts:
        alerts.append(("Conditions within normal range", "low"))
        reasons.append("All monitored parameters are within typical comfortable ranges for poultry.")

    # Human-readable recommendation (human-centered layer: plain language, action-oriented)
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
