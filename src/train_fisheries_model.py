"""
train_fisheries_model.py
-------------------------
Generates the fisheries dataset (if missing) and trains fisheries water quality
classification models (RandomForest, GradientBoosting, VotingEnsemble).
Evaluates models, saves model artifacts, confusion matrix, feature importances, and SHAP explainer values.
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns  # type: ignore[import-untyped]
import shap
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "datasets", "Fisheries_water_quality.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FEATURES = ["water_temp", "ph", "dissolved_oxygen", "turbidity", "ammonia", "salinity"]
TARGET = "water_quality_status"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)


def generate_fisheries_dataset(n_samples=1800):
    np.random.seed(42)
    records = []
    
    classes = ["Optimal", "Low DO Anoxia Risk", "pH Imbalance Stress", "High Turbidity Stress", "Critical Ammonia Risk"]
    per_class = n_samples // len(classes)
    
    for _ in range(per_class):
        # Optimal
        w_temp = np.random.uniform(22.0, 28.0)
        ph = np.random.uniform(6.8, 8.2)
        do = np.random.uniform(6.0, 9.5)
        turb = np.random.uniform(10.0, 50.0)
        amm = np.random.uniform(0.01, 0.15)
        sal = np.random.uniform(1.0, 5.0)
        records.append([w_temp, ph, do, turb, amm, sal, "Optimal"])
        
    for _ in range(per_class):
        # Low DO Anoxia Risk
        w_temp = np.random.uniform(26.0, 36.0)
        ph = np.random.uniform(6.5, 8.5)
        do = np.random.uniform(1.0, 3.8)
        turb = np.random.uniform(20.0, 100.0)
        amm = np.random.uniform(0.1, 0.5)
        sal = np.random.uniform(0.5, 8.0)
        records.append([w_temp, ph, do, turb, amm, sal, "Low DO Anoxia Risk"])

    for _ in range(per_class):
        # pH Imbalance Stress
        w_temp = np.random.uniform(20.0, 30.0)
        ph = float(np.random.choice([np.random.uniform(5.0, 6.1), np.random.uniform(8.9, 10.2)]))
        do = np.random.uniform(5.0, 8.5)
        turb = np.random.uniform(15.0, 80.0)
        amm = np.random.uniform(0.05, 0.4)
        sal = np.random.uniform(1.0, 6.0)
        records.append([w_temp, ph, do, turb, amm, sal, "pH Imbalance Stress"])

    for _ in range(per_class):
        # High Turbidity Stress
        w_temp = np.random.uniform(18.0, 32.0)
        ph = np.random.uniform(6.5, 8.3)
        do = np.random.uniform(4.5, 7.5)
        turb = np.random.uniform(130.0, 280.0)
        amm = np.random.uniform(0.05, 0.3)
        sal = np.random.uniform(1.0, 8.0)
        records.append([w_temp, ph, do, turb, amm, sal, "High Turbidity Stress"])

    for _ in range(per_class):
        # Critical Ammonia Risk
        w_temp = np.random.uniform(25.0, 35.0)
        ph = np.random.uniform(7.8, 9.2)
        do = np.random.uniform(4.0, 7.0)
        turb = np.random.uniform(20.0, 110.0)
        amm = np.random.uniform(1.2, 3.5)
        sal = np.random.uniform(0.5, 7.0)
        records.append([w_temp, ph, do, turb, amm, sal, "Critical Ammonia Risk"])

    df = pd.DataFrame(records, columns=FEATURES + [TARGET])
    for col in FEATURES:
        df[col] = df[col] + np.random.normal(0, 0.02 * df[col].std(), size=len(df))
        df[col] = df[col].round(2)
    
    df.to_csv(DATA_PATH, index=False)
    print(f"Generated {len(df)} fisheries water quality records -> {DATA_PATH}")
    return df


def load_data():
    if not os.path.exists(DATA_PATH):
        df = generate_fisheries_dataset()
    else:
        df = pd.read_csv(DATA_PATH)
    return df.dropna()


def main():
    print("STEP 1: Loading fisheries dataset...")
    df = load_data()
    print(f"Loaded {len(df)} rows, {df[TARGET].nunique()} fisheries water quality classes.")

    X = df[FEATURES]
    y_raw = df[TARGET]

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("STEP 2: Training individual fisheries models...")
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    gb = GradientBoostingClassifier(n_estimators=150, random_state=42)

    rf.fit(X_train, y_train)
    gb.fit(X_train, y_train)

    print("STEP 3: Training soft-voting ensemble...")
    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("gb", gb)], voting="soft"
    )
    ensemble.fit(X_train, y_train)

    print("STEP 4: Evaluating fisheries models...")
    results = {}
    for name, model in [("RandomForest", rf), ("GradientBoosting", gb), ("VotingEnsemble", ensemble)]:
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, average="macro", zero_division=0)
        rec = recall_score(y_test, preds, average="macro", zero_division=0)
        f1 = f1_score(y_test, preds, average="macro", zero_division=0)
        results[name] = {
            "accuracy": round(float(acc), 4),
            "precision_macro": round(float(prec), 4),
            "recall_macro": round(float(rec), 4),
            "f1_macro": round(float(f1), 4),
        }
        print(f"  {name}: acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f}")

    best_name = max(results, key=lambda k: results[k]["f1_macro"])
    best_model = {"RandomForest": rf, "GradientBoosting": gb, "VotingEnsemble": ensemble}[best_name]
    print(f"Best model by macro-F1: {best_name}")

    # Confusion matrix
    preds_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, preds_best)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f"Fisheries Confusion Matrix - {best_name} (Test Set, n={len(y_test)})")
    plt.xlabel("Predicted status")
    plt.ylabel("Actual status")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "fisheries_confusion_matrix.png"), dpi=150)
    plt.close()

    # Feature importances
    importances = rf.feature_importances_
    fi_df = pd.DataFrame({"feature": FEATURES, "importance": importances}).sort_values(
        "importance", ascending=False
    )
    plt.figure(figsize=(8, 5))
    sns.barplot(data=fi_df, x="importance", y="feature", color="#0277bd")
    plt.title("Fisheries Feature Importance - Random Forest")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "fisheries_feature_importance.png"), dpi=150)
    plt.close()
    fi_df.to_csv(os.path.join(RESULTS_DIR, "fisheries_feature_importance.csv"), index=False)

    # SHAP explanations
    print("STEP 5: Computing SHAP values...")
    explainer = shap.TreeExplainer(rf)
    sample = X_test.sample(n=min(200, len(X_test)), random_state=42)
    shap_values = explainer.shap_values(sample)

    if isinstance(shap_values, list):
        mean_abs = np.mean([np.abs(sv) for sv in shap_values], axis=0)
    else:
        mean_abs = np.abs(shap_values).mean(axis=-1) if shap_values.ndim == 3 else np.abs(shap_values)
    shap_summary = pd.DataFrame(mean_abs, columns=FEATURES).mean().sort_values(ascending=False)
    shap_summary.to_csv(os.path.join(RESULTS_DIR, "fisheries_shap_feature_importance.csv"))

    plt.figure(figsize=(8, 5))
    sns.barplot(x=shap_summary.values, y=shap_summary.index, color="#0288d1")
    plt.title("Fisheries Mean |SHAP value| across test sample")
    plt.xlabel("Mean |SHAP value|")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "fisheries_shap_summary.png"), dpi=150)
    plt.close()

    # Save model artifacts
    joblib.dump(rf, os.path.join(MODEL_DIR, "fisheries_rf_model.pkl"))
    joblib.dump(gb, os.path.join(MODEL_DIR, "fisheries_gb_model.pkl"))
    joblib.dump(ensemble, os.path.join(MODEL_DIR, "fisheries_ensemble_model.pkl"))
    joblib.dump(le, os.path.join(MODEL_DIR, "fisheries_label_encoder.pkl"))
    joblib.dump(FEATURES, os.path.join(MODEL_DIR, "fisheries_features.pkl"))

    with open(os.path.join(RESULTS_DIR, "fisheries_metrics.json"), "w") as f:
        json.dump({"results": results, "best_model": best_name, "test_size": len(y_test),
                    "train_size": len(y_train), "num_classes": len(le.classes_)}, f, indent=2)

    print("\nFisheries model training finished successfully.")


if __name__ == "__main__":
    main()
