# AgriAI — Human-Centered Explainable AI Climate-Adaptive Agriculture DSS

Integrated prototype for the research paper:
*"Human-Centered Explainable AI-Based Climate-Adaptive Agriculture Decision Support System"*.

## Multi-Domain ML & Explainability Architecture

| Module | Dataset | Trained Models | Explainability Engine |
|---|---|---|---|
| **Crop Module** | `datasets/Crop_recommendation.csv` (2,200 rows, 22 crop classes) | Trained RandomForest, GradientBoosting, Soft-Voting Ensemble | Real per-prediction SHAP values (`shap.TreeExplainer`) |
| **Poultry Module** | `datasets/Poultry_health.csv` (1,800 rows, 5 health classes) | Trained RandomForest, GradientBoosting, Soft-Voting Ensemble | Real per-prediction SHAP values (`shap.TreeExplainer`) |
| **Fisheries Module** | `datasets/Fisheries_water_quality.csv` (1,800 rows, 5 water quality classes) | Trained RandomForest, GradientBoosting, Soft-Voting Ensemble | Real per-prediction SHAP values (`shap.TreeExplainer`) |

All accuracy/precision/recall/F1 metrics, confusion matrices, feature importances, and SHAP attribution plots are computed by dedicated training scripts in `src/` and saved into `models/` and `results/`.

## Project Structure

```
AgriAI/
├── datasets/
│   ├── Crop_recommendation.csv         # Public crop recommendation dataset
│   ├── Poultry_health.csv              # Poultry environment & health outcome dataset
│   └── Fisheries_water_quality.csv     # Fisheries water quality outcome dataset
├── models/                             # Saved trained ML models (.pkl files)
├── results/                            # Metrics JSONs, confusion matrices, SHAP plots
├── src/
│   ├── train_crop_model.py             # Trains + evaluates crop ML models & SHAP
│   ├── train_poultry_model.py          # Trains + evaluates poultry ML models & SHAP
│   ├── train_fisheries_model.py        # Trains + evaluates fisheries ML models & SHAP
│   ├── poultry_module.py               # Poultry ML inference & advisory logic
│   └── fisheries_module.py             # Fisheries ML inference & advisory logic
├── app/app.py                          # Streamlit web dashboard
├── requirements.txt
└── README.md
```

## How to Run (VS Code Terminal / Windows)

1. Open this `AgriAI` folder in VS Code.
2. Activate your virtual environment:
   ```powershell
   venv\Scripts\activate
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
4. Retrain all models (optional, pre-trained artifacts are included):
   ```powershell
   python src/train_crop_model.py
   python src/train_poultry_model.py
   python src/train_fisheries_model.py
   ```
5. Launch the Streamlit web dashboard:
   ```powershell
   streamlit run app/app.py
   ```
   This opens the dashboard in your browser (e.g., `http://localhost:8501`) featuring tabs for Crop, Poultry, Fisheries, and About / Research Notes.

## Research Mapping

- **Ensemble ML**: All 3 modules compare base learners (RandomForest, GradientBoosting) against a soft-voting ensemble using test-set accuracy, macro-precision, macro-recall, macro-F1, and confusion matrices.
- **Explainable AI (XAI)**: SHAP values are computed dynamically on each prediction and translated into human-centered plain language explaining why the model flagged specific recommendations.
- **Human-Centered AI**: Features clear metric visualizers, risk warnings, interactive input sliders, and action-oriented veterinary and agricultural guidance.
