# Telecom Customer Churn Predictor

End-to-end machine learning project predicting customer churn for a telecom company. Covers the full data science workflow: exploratory analysis, feature engineering, model training with class-imbalance handling, threshold tuning, SHAP explainability, and a business-facing Streamlit dashboard with a retention ROI calculator.

**Live demo:** _coming soon_

---

## Results

Models trained on the IBM Telco Customer Churn dataset (7,043 customers, 27% churn rate). Decision thresholds tuned per model to maximise F1 on a held-out validation set.

| Rank | Model | Threshold | Accuracy | F1 | ROC-AUC | Log Loss |
|------|-------|-----------|----------|----|---------|----------|
| 1 | Logistic Regression | 0.56 | 0.8036 | 0.6317 | **0.8474** | 0.4298 |
| 2 | XGBoost | 0.38 | 0.8107 | 0.6352 | 0.8450 | 0.3994 |
| 3 | Random Forest | 0.40 | 0.7950 | 0.6101 | 0.8397 | 0.4401 |

Logistic Regression wins on ROC-AUC because the Telco churn signal is largely linear — longer tenure, annual contracts, and lower monthly charges are each independently protective. SMOTE-balanced training combined with threshold tuning gives it well-calibrated probabilities that outperform tree ensembles on this dataset.

---

## Dashboard

Three-tab Streamlit app:

**Customer Predictor** — enter customer details (contract type, tenure, monthly charges, services) and get a churn probability card with a per-feature SHAP waterfall explanation.

**ROI Calculator** — model the business impact of a retention campaign. Set monthly revenue per customer, intervention cost, and success rate. A Plotly chart shows net benefit across all targeting volumes so you can find the optimal N.

**Model Insights** — side-by-side model comparison table, ROC curves, confusion matrices, and SHAP summary/bar plots.

---

## Tech stack

| Layer | Tools |
|-------|-------|
| Data | pandas, NumPy |
| ML | scikit-learn, XGBoost, imbalanced-learn (SMOTE) |
| Explainability | SHAP |
| Dashboard | Streamlit, Plotly |
| Testing | pytest |
| Python | 3.12 |

---

## Project structure

```
churn-predictor/
├── data/
│   └── telco_churn.csv          # IBM Telco dataset (place here)
├── models/
│   ├── best_model.pkl           # Winning trained model
│   └── shap_explainer.pkl       # Fitted SHAP explainer
├── reports/
│   ├── model_comparison.csv
│   ├── roc_curves.png
│   ├── confusion_matrix_*.png
│   ├── shap_summary.png
│   ├── shap_bar.png
│   └── shap_waterfall.png
├── src/
│   ├── data/
│   │   └── preprocessing.py     # Load, encode, split, save
│   └── models/
│       ├── train.py             # SMOTE + train + threshold tuning
│       ├── evaluate.py          # Metrics, confusion matrices, ROC
│       └── explain.py           # SHAP values and plots
├── tests/
│   ├── test_preprocessing.py
│   └── test_train.py
├── app.py                       # Streamlit dashboard
├── requirements.txt
└── pyproject.toml
```

---

## Running locally

**1. Clone and install**

```bash
git clone https://github.com/a99el/churn-predictor.git
cd churn-predictor
pip install -r requirements.txt
```

**2. Add the dataset**

Download the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place it at `data/telco_churn.csv`.

**3. Run the pipeline**

```bash
python -m src.data.preprocessing   # encode features, split, save arrays
python -m src.models.train         # SMOTE, train 3 models, tune thresholds
python -m src.models.evaluate      # metrics table + report plots
python -m src.models.explain       # SHAP values + plots
```

**4. Launch the dashboard**

```bash
streamlit run app.py
```

**5. Run tests**

```bash
pytest
```

---

## Author

**Aseel Alomiri**
[LinkedIn](https://linkedin.com/in/aseelalomiri) · [GitHub](https://github.com/a99el)
