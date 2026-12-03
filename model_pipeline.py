import sqlite3
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from data_generator import DB_PATH, init_database

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_spend",
    "support_tickets_30d",
    "login_dropoff_pct",
    "onboarding_completed",
    "discount_pct",
    "nps_score",
]

CATEGORICAL_FEATURES = [
    "plan_tier",
    "contract_type",
]

REQUIRED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "churned"

FEATURE_LABELS = {
    "tenure_months": "Tenure (Months)",
    "monthly_spend": "Monthly Spend (MRR)",
    "support_tickets_30d": "Support Tickets (30d)",
    "login_dropoff_pct": "Login Drop-off (%)",
    "onboarding_completed": "Onboarding Completed",
    "discount_pct": "Discount (%)",
    "nps_score": "NPS Score",
    "plan_tier_Starter": "Plan: Starter",
    "plan_tier_Growth": "Plan: Growth",
    "plan_tier_Enterprise": "Plan: Enterprise",
    "contract_type_Month-to-Month": "Contract: Month-to-Month",
    "contract_type_Annual": "Contract: Annual",
    "contract_type_Two-Year": "Contract: Two-Year",
}


def load_data_from_db(db_path: str = DB_PATH) -> pd.DataFrame:
    """Load the customers table from SQLite, auto-generating it if missing."""
    init_database(db_path=db_path, force_rebuild=False)
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM customers;", conn)
    return df


def build_pipeline() -> Pipeline:
    """Create the scikit-learn preprocessing + XGBoost classification pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    classifier = XGBClassifier(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def _clean_feature_names(raw_names: list[str]) -> list[str]:
    """Convert ColumnTransformer feature names into readable labels."""
    cleaned = []
    for name in raw_names:
        short = name.replace("num__", "").replace("cat__", "")
        cleaned.append(FEATURE_LABELS.get(short, short))
    return cleaned


def train_churn_model(df: pd.DataFrame) -> dict:
    """Train the pipeline, compute evaluation metrics, and build a SHAP explainer."""
    X = df[REQUIRED_FEATURES].copy()
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.50).astype(int)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "test_size": int(len(y_test)),
        "churn_rate_test": float(y_test.mean()),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_curve": {"precision": prec_curve.tolist(), "recall": rec_curve.tolist()},
    }

    preprocessor = pipeline.named_steps["preprocessor"]
    xgb_model = pipeline.named_steps["classifier"]
    raw_feature_names = list(preprocessor.get_feature_names_out())
    readable_feature_names = _clean_feature_names(raw_feature_names)

    explainer = shap.TreeExplainer(xgb_model)

    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "feature_names": readable_feature_names,
        "explainer": explainer,
    }


def score_customers(pipeline: Pipeline, df: pd.DataFrame) -> pd.DataFrame:
    """Score a customer DataFrame with churn probability, revenue at risk, and risk tier."""
    scored = df.copy()
    probs = pipeline.predict_proba(scored[REQUIRED_FEATURES])[:, 1]
    scored["churn_probability"] = np.round(probs, 4)
    scored["revenue_at_risk"] = np.round(scored["monthly_spend"] * scored["churn_probability"], 2)
    scored["risk_tier"] = pd.cut(
        scored["churn_probability"],
        bins=[-0.01, 0.35, 0.65, 1.01],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    return scored


def explain_single_customer(
    model_bundle: dict,
    customer_row_df: pd.DataFrame,
    top_n: int = 3,
) -> pd.DataFrame:
    """Return the top N SHAP drivers explaining a single customer's churn risk."""
    pipeline = model_bundle["pipeline"]
    explainer = model_bundle["explainer"]
    feature_names = model_bundle["feature_names"]

    preprocessor = pipeline.named_steps["preprocessor"]
    X_transformed = preprocessor.transform(customer_row_df[REQUIRED_FEATURES])

    shap_vals = explainer.shap_values(X_transformed)
    if isinstance(shap_vals, list):
        row_shap = np.array(shap_vals[1])[0]
    elif np.ndim(shap_vals) == 3:
        row_shap = shap_vals[0, :, 1]
    else:
        row_shap = shap_vals[0]

    explanation_df = pd.DataFrame(
        {
            "feature": feature_names,
            "shap_impact": row_shap,
            "abs_impact": np.abs(row_shap),
        }
    )
    explanation_df["direction"] = np.where(
        explanation_df["shap_impact"] >= 0,
        "Increases Churn Risk",
        "Reduces Churn Risk",
    )

    return (
        explanation_df.sort_values("abs_impact", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def simulate_what_if(
    pipeline: Pipeline,
    customer_row_df: pd.DataFrame,
    discount_pct: int,
    onboarding_completed: int,
    contract_type: str,
) -> dict:
    """Recalculate churn probability and saved MRR under a retention scenario."""
    original_prob = float(pipeline.predict_proba(customer_row_df[REQUIRED_FEATURES])[:, 1][0])
    mrr = float(customer_row_df["monthly_spend"].iloc[0])
    original_rar = mrr * original_prob

    modified = customer_row_df.copy()
    modified["discount_pct"] = int(discount_pct)
    modified["onboarding_completed"] = int(onboarding_completed)
    modified["contract_type"] = str(contract_type)

    new_prob = float(pipeline.predict_proba(modified[REQUIRED_FEATURES])[:, 1][0])
    effective_mrr = mrr * (1.0 - (discount_pct / 100.0))
    new_rar = effective_mrr * new_prob

    return {
        "original_prob": round(original_prob, 4),
        "new_prob": round(new_prob, 4),
        "prob_delta": round(new_prob - original_prob, 4),
        "original_rar": round(original_rar, 2),
        "new_rar": round(new_rar, 2),
        "saved_mrr": round(original_rar - new_rar, 2),
    }


if __name__ == "__main__":
    print("Loading data from saas_churn.db...")
    df = load_data_from_db()

    print("Training scikit-learn Pipeline + XGBoost classifier...")
    bundle = train_churn_model(df)
    m = bundle["metrics"]

    print("\n=== MODEL EVALUATION CARDS (20% Holdout Test Set) ===")
    print(f"ROC-AUC Score : {m['roc_auc']:.4f}")
    print(f"PR-AUC Score  : {m['pr_auc']:.4f}")
    print(f"Precision     : {m['precision']:.4f}")
    print(f"Recall        : {m['recall']:.4f}")
    print(f"F1 Score      : {m['f1']:.4f}")

    scored_df = score_customers(bundle["pipeline"], df)
    top_risk = scored_df.sort_values("revenue_at_risk", ascending=False).head(1)

    print("\n=== TOP REVENUE-AT-RISK ACCOUNT ===")
    print(
        top_risk[
            ["customer_id", "company_name", "monthly_spend", "churn_probability", "revenue_at_risk"]
        ].to_string(index=False)
    )

    print("\n=== TOP 3 SHAP DRIVERS FOR THIS ACCOUNT ===")
    drivers = explain_single_customer(bundle, top_risk, top_n=3)
    print(drivers[["feature", "shap_impact", "direction"]].to_string(index=False))

    sim = simulate_what_if(
        bundle["pipeline"],
        top_risk,
        discount_pct=15,
        onboarding_completed=1,
        contract_type="Annual",
    )
    print("\n=== WHAT-IF SIMULATION (15% Discount + Onboarding + Annual) ===")
    print(
        f"Churn Risk: {sim['original_prob']*100:.1f}% -> {sim['new_prob']*100:.1f}% "
        f"| Expected Saved MRR: ${sim['saved_mrr']:,.2f}/mo"
    )