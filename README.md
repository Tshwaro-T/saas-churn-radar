# 📡 SaaS Churn Radar & Revenue-at-Risk Simulator

An interactive, SQLite-backed machine learning web application built with **Python, Streamlit, scikit-learn, XGBoost, SHAP, and Plotly**. It scores B2B SaaS customer churn probability, ranks top revenue-at-risk accounts, explains individual churn drivers, and simulates retention interventions in real time.

## Key Features
- **SQL Cohort Explorer:** Query a 2,500-customer SQLite database (`saas_churn.db`) for churn and MRR cohorts.
- **Automated ML Pipeline:** `scikit-learn` preprocessing `Pipeline` + `XGBoost` classifier with ROC-AUC and Precision-Recall evaluation cards.
- **SHAP Explainability:** Per-account horizontal bar chart highlighting the top 3 behavioral drivers of churn risk.
- **What-If Retention Simulator:** Real-time sliders for retention discounts, onboarding calls, and contract upgrades that recalculate churn probability and expected saved MRR.
- **CSV Batch Scoring:** Upload any custom customer CSV and download a prioritized retention outreach list.

## Run Locally
```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1 | Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py