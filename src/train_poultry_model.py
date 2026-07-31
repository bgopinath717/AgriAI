"""
train_poultry_model.py
-----------------------
Generates the poultry dataset (if missing) and trains poultry health classification
models (RandomForest, GradientBoosting, VotingEnsemble).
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
DATA_PATH = os.path.join(BASE_DIR, "datasets", "Poultry_health.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FEATURES = ["temperature", "humidity", "aqi", "bird_age", "feed_intake", "water_intake"]
TARGET = "health_status"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)


def generate_poultry_dataset(n_samples=1800):
    np.random.seed(42)
    records = []
    
    classes = ["Optimal", "Heat Stress Risk", "Cold Stress Risk", "Respiratory Risk", "Dehydration Stress"]
    per_class = n_samples // len(classes)
    
    for _ in range(per_class):
        # Optimal
        temp = np.random.uniform(20.0, 26.0)
        hum = np.random.uniform(50.0, 70.0)
        aqi = np.random.uniform(10.0, 85.0)
        age = int(np.random.uniform(8, 55))
        feed = np.random.uniform(70.0, 150.0)
        water = np.random.uniform(150.0, 300.0)
        records.append([temp, hum, aqi, age, feed, water, "Optimal"])
        
    for _ in range(per_class):
        # Heat Stress Risk
        temp = np.random.uniform(33.0, 42.0)
        hum = np.random.uniform(60.0, 95.0)
        aqi = np.random.uniform(30.0, 150.0)
        age = int(np.random.uniform(5, 60))
        feed = np.random.uniform(30.0, 90.0)
        water = np.random.uniform(200.0, 380.0)
        records.append([temp, hum, aqi, age, feed, water, "Heat Stress Risk"])

    for _ in range(per_class):
        # Cold Stress Risk
        temp = np.random.uniform(10.0, 17.0)
        hum = np.random.uniform(30.0, 75.0)
        aqi = np.random.uniform(20.0, 120.0)
        age = int(np.random.uniform(1, 40))
        feed = np.random.uniform(40.0, 100.0)
        water = np.random.uniform(50.0, 160.0)
        records.append([temp, hum, aqi, age, feed, water, "Cold Stress Risk"])

    for _ in range(per_class):
        # Respiratory Risk
        temp = np.random.uniform(22.0, 32.0)
        hum = np.random.uniform(78.0, 95.0)
        aqi = np.random.uniform(160.0, 420.0)
        age = int(np.random.uniform(10, 60))
        feed = np.random.uniform(50.0, 120.0)
        water = np.random.uniform(100.0, 250.0)
        records.append([temp, hum, aqi, age, feed, water, "Respiratory Risk"])

    for _ in range(per_class):
        # Dehydration Stress
        temp = np.random.uniform(28.0, 38.0)
        hum = np.random.uniform(20.0, 45.0)
        aqi = np.random.uniform(20.0, 110.0)
        age = int(np.random.uniform(10, 60))
        feed = np.random.uniform(40.0, 110.0)
        water = np.random.uniform(20.0, 95.0)
        records.append([temp, hum, aqi, age, feed, water, "Dehydration Stress"])

    df = pd.DataFrame(records, columns=FEATURES + [TARGET])
    for col in FEATURES:
        df[col] = df[col] + np.random.normal(0, 0.02 * df[col].std(), size=len(df))
        df[col] = df[col].round(2)
    
    df.to_csv(DATA_PATH, index=False)
    print(f"Generated {len(df)} poultry health records -> {DATA_PATH}")
    return df


def load_data():
    if not os.path.exists(DATA_PATH):
        df = generate_poultry_dataset()
    else:
        df = pd.read_csv(DATA_PATH)
    return df.dropna()


def main():
    print("STEP 1: Loading poultry dataset...")
    df = load_data()
    print(f"Loaded {len(df)} rows, {df[TARGET].nunique()} poultry health classes.")

    X = df[FEATURES]
    y_raw = df[TARGET]

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("STEP 2: Training individual poultry models...")
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    gb = GradientBoostingClassifier(n_estimators=150, random_state=42)

    rf.fit(X_train, y_train)
    gb.fit(X_train, y_train)

    print("STEP 3: Training soft-voting ensemble...")
    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("gb", gb)], voting="soft"
    )
    ensemble.fit(X_train, y_train)

    print("STEP 4: Evaluating poultry models...")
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
    sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges", xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f"Poultry Confusion Matrix - {best_name} (Test Set, n={len(y_test)})")
    plt.xlabel("Predicted status")
    plt.ylabel("Actual status")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "poultry_confusion_matrix.png"), dpi=150)
    plt.close()

    # Feature importances
    importances = rf.feature_importances_
    fi_df = pd.DataFrame({"feature": FEATURES, "importance": importances}).sort_values(
        "importance", ascending=False
    )
    plt.figure(figsize=(8, 5))
    sns.barplot(data=fi_df, x="importance", y="feature", color="#e65100")
    plt.title("Poultry Feature Importance - Random Forest")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "poultry_feature_importance.png"), dpi=150)
    plt.close()
    fi_df.to_csv(os.path.join(RESULTS_DIR, "poultry_feature_importance.csv"), index=False)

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
    shap_summary.to_csv(os.path.join(RESULTS_DIR, "poultry_shap_feature_importance.csv"))

    plt.figure(figsize=(8, 5))
    sns.barplot(x=shap_summary.values, y=shap_summary.index, color="#f57c00")
    plt.title("Poultry Mean |SHAP value| across test sample")
    plt.xlabel("Mean |SHAP value|")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "poultry_shap_summary.png"), dpi=150)
    plt.close()

    # Save model artifacts
    joblib.dump(rf, os.path.join(MODEL_DIR, "poultry_rf_model.pkl"))
    joblib.dump(gb, os.path.join(MODEL_DIR, "poultry_gb_model.pkl"))
    joblib.dump(ensemble, os.path.join(MODEL_DIR, "poultry_ensemble_model.pkl"))
    joblib.dump(le, os.path.join(MODEL_DIR, "poultry_label_encoder.pkl"))
    joblib.dump(FEATURES, os.path.join(MODEL_DIR, "poultry_features.pkl"))

    with open(os.path.join(RESULTS_DIR, "poultry_metrics.json"), "w") as f:
        json.dump({"results": results, "best_model": best_name, "test_size": len(y_test),
                    "train_size": len(y_train), "num_classes": len(le.classes_)}, f, indent=2)

    print("\nPoultry model training finished successfully.")


if __name__ == "__main__":
    main()
