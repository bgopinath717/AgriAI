# AgriAI — Human-Centered Explainable AI Climate-Adaptive Agriculture DSS (Prototype)

Phase-1 prototype (CSV dataset + manual input) for the research paper:
*"Human-Centered Explainable AI-Based Climate-Adaptive Agriculture Decision Support System"*.

## What's real vs. simulated

| Module | Data | Model | Explainability |
|---|---|---|---|
| **Crop** | Real public dataset, 2,200 rows / 22 crops (`datasets/Crop_recommendation.csv`) | Real trained models: RandomForest, GradientBoosting, soft-voting Ensemble — real test metrics | Real SHAP values (`shap.TreeExplainer`) |
| **Poultry** | Manual input | Rule-based expert system (**not ML** — no suitable labeled dataset found) | Rule trace (which threshold fired, shown in plain language) |
| **Fisheries** | Manual input | Rule-based expert system (**not ML** — no suitable labeled dataset found) | Rule trace (which threshold fired, shown in plain language) |

Nothing here is fabricated: crop accuracy/precision/recall/F1, the confusion matrix, feature
importance, and SHAP values are all computed by `src/train_crop_model.py` and saved to `results/`.

## Project structure

```
AgriAI/
├── datasets/Crop_recommendation.csv   # real public dataset
├── models/                            # saved trained models (generated)
├── results/                           # metrics.json, confusion matrix, SHAP plots (generated)
├── src/
│   ├── train_crop_model.py            # trains + evaluates crop models, saves everything
│   ├── poultry_module.py              # rule-based poultry advisory
│   └── fisheries_module.py            # rule-based fisheries advisory
├── app/app.py                         # Streamlit website (the demo you show your teacher)
├── requirements.txt
└── README.md
```

## How to run (VS Code terminal, Windows)

1. Open this `AgriAI` folder in VS Code.
2. Create and activate a virtual environment (first time only):
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. (Only needed if you want to retrain — the trained models are already included)
   ```
   python src/train_crop_model.py
   ```
   This regenerates `models/*.pkl` and `results/*` from the real dataset.
5. Launch the website:
   ```
   streamlit run app/app.py
   ```
   This opens a local website (e.g. `http://localhost:8501`) in your browser — this is what
   you demo to your teacher. It has four tabs: Crop, Poultry, Fisheries, and About/Research Notes.

## Mapping to your research paper

- **Ensemble ML**: Crop tab compares RandomForest vs GradientBoosting vs a soft-voting
  ensemble on a held-out test set (accuracy, precision, recall, F1, confusion matrix — all real).
- **Explainable AI (XAI)**: real per-prediction SHAP values are translated into a plain-language
  sentence (e.g. "rainfall and nitrogen most strongly supported this recommendation").
- **Human-Centered AI**: implemented as (a) simple form inputs, (b) plain-language explanations
  instead of raw model output, (c) action-oriented recommendations, (d) risk alerts with color
  coding. This is a **design layer**, not a cognitive architecture — describe it that way in the paper.
- **Climate-adaptive**: temperature/humidity/rainfall/AQI drive both the crop model's features
  and the poultry/fisheries rule thresholds.
- **Integration across crops/poultry/fisheries**: one unified dashboard, common pipeline
  (Input → Analysis → Prediction/Rules → Explanation → Recommendation → Alert).

## Honest limitations (state these in your paper)

1. Poultry and fisheries currently use rule-based logic, not trained ML — no suitable public
   labeled outcome dataset was available at prototype stage. Framed as future work once
   farm/sensor data is collected.
2. Weather/AQI are manually entered in this phase (Phase 1). Live API integration is Phase 2.
3. The crop dataset is a general public dataset, not specific to any one region — say so if you
   present it as region-specific.
4. SHAP explanations are computed on the RandomForest component (used for the final
   prediction here, since it was the best-performing model on this dataset) rather than on the
   voting ensemble directly, since SHAP's TreeExplainer needs a single tree-based model.

## Future work (Phases 2–4, as planned)

- Phase 2: live weather + AQI API integration.
- Phase 3: simulated or real sensor streams for poultry/fisheries (clearly labeled if simulated).
- Phase 4: IoT integration only if genuinely needed/available.
