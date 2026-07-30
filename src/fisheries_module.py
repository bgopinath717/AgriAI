"""
fisheries_module.py
--------------------
FISHERIES / WATER-QUALITY ADVISORY MODULE.

HONESTY NOTE (must be reflected in the paper):
This module is a transparent RULE-BASED expert system using widely-cited
aquaculture water-quality guideline ranges (dissolved oxygen, pH, turbidity,
water temperature) for freshwater fish farming. It is NOT a trained ML model.
It demonstrates the "fisheries" arm of the integrated DSS at prototype stage;
a supervised model trained on real farm/sensor logs is listed as future work.
"""

def assess_water_quality(water_temp: float, ph: float, dissolved_oxygen: float, turbidity: float):
    alerts = []
    reasons = []

    # Dissolved oxygen (mg/L) - most critical parameter for fish survival
    if dissolved_oxygen < 3:
        alerts.append(("Dissolved oxygen: CRITICAL - fish kill risk", "high"))
        reasons.append(f"DO {dissolved_oxygen} mg/L is below 3 mg/L, a level associated with fish stress/mortality.")
    elif dissolved_oxygen < 5:
        alerts.append(("Dissolved oxygen: LOW", "medium"))
        reasons.append(f"DO {dissolved_oxygen} mg/L is below the commonly recommended 5 mg/L minimum for healthy growth.")

    # pH (most freshwater fish thrive 6.5-8.5)
    if ph < 6.0 or ph > 9.0:
        alerts.append(("Water pH: OUT OF SAFE RANGE", "high"))
        reasons.append(f"pH {ph} is outside the 6.0-9.0 tolerable range for most farmed freshwater fish.")
    elif ph < 6.5 or ph > 8.5:
        alerts.append(("Water pH: borderline", "medium"))
        reasons.append(f"pH {ph} is outside the ideal 6.5-8.5 band, though still tolerable short-term.")

    # Turbidity (NTU) - high turbidity reduces oxygen/gill function
    if turbidity > 200:
        alerts.append(("Turbidity: EXTREMELY HIGH - severe gill stress risk", "high"))
        reasons.append(f"Turbidity {turbidity} NTU is extremely high, posing high risk of clogging gills and inhibiting photosynthesis.")
    elif turbidity > 100:
        alerts.append(("Turbidity: HIGH - gill stress risk", "medium"))
        reasons.append(f"Turbidity {turbidity} NTU is high, which can clog gills and block light for aquatic plants.")

    # Water temperature - species-general guidance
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
