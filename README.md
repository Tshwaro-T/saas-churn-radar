# 📡 SaaS Churn Radar & Revenue-at-Risk Simulator

An interactive, SQLite-backed machine learning web application built with **Python, Streamlit, scikit-learn, XGBoost, SHAP, and Plotly**. It scores B2B SaaS customer churn probability, ranks top revenue-at-risk accounts, explains individual churn drivers, and simulates retention interventions in real time.

## Key Features
- **SQL Cohort Explorer:** Query a 2,500-customer SQLite database (`saas_churn.db`) for churn and MRR cohorts.
- **Automated ML Pipeline:** `scikit-learn` preprocessing `Pipeline` + `XGBoost` classifier with ROC-AUC and Precision-Recall evaluation cards.
- **SHAP Explainability:** Per-account horizontal bar chart highlighting the top 3 behavioral drivers of churn risk.
- **What-If Retention Simulator:** Real-time sliders for retention discounts, onboarding calls, and contract upgrades that recalculate churn probability and expected saved MRR.
- **CSV Batch Scoring:** Upload any custom customer CSV and download a prioritized retention outreach list.

## System Architecture

```mermaid
flowchart LR
    subgraph Data["1. Data Layer"]
        A[data_generator.py] -->|Generates 2,500 accounts| B[(SQLite: saas_churn.db)]
        U[Custom CSV Upload] -->|Batch Scoring| E
    end

    subgraph ML["2. ML & Explainability Layer (model_pipeline.py)"]
        B -->|SQL Query| C[scikit-learn Pipeline<br/>Imputer + Scaler + OneHotEncoder]
        C --> D[XGBoost Classifier]
        D --> E[Churn Scoring &<br/>Revenue-at-Risk Engine]
        D --> F[SHAP TreeExplainer]
    end

    subgraph UI["3. Interactive Streamlit App (app.py)"]
        E --> G[🎯 Churn Radar &<br/>What-If Retention Simulator]
        F --> G
        B --> H[🗄️ SQL Cohort Explorer]
        D --> I[📊 ROC-AUC & PR-AUC<br/>Evaluation Cards]
        E --> J[📂 Prioritized CSV<br/>Outreach Export]
    end
```

## Run Locally
```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1 | Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py