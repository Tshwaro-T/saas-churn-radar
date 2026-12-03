import sqlite3
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_generator import DB_PATH, init_database
from model_pipeline import (
    REQUIRED_FEATURES,
    explain_single_customer,
    load_data_from_db,
    score_customers,
    simulate_what_if,
    train_churn_model,
)

st.set_page_config(
    page_title="SaaS Churn Radar & Revenue-at-Risk Simulator",
    page_icon="📡",
    layout="wide",
)


@st.cache_data(show_spinner="Loading customer database...")
def get_base_data() -> pd.DataFrame:
    """Ensure SQLite DB exists and load the full customer table."""
    init_database(DB_PATH, force_rebuild=False)
    return load_data_from_db(DB_PATH)


@st.cache_resource(show_spinner="Training XGBoost pipeline & SHAP explainer...")
def get_model_bundle() -> dict:
    """Train the scikit-learn + XGBoost pipeline once and cache it."""
    df = get_base_data()
    return train_churn_model(df)


def run_sql_query(query: str) -> pd.DataFrame:
    """Execute a read-only SQL query against saas_churn.db."""
    init_database(DB_PATH, force_rebuild=False)
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(query, conn)


# --- Load Data & Model ---
raw_df = get_base_data()
model_bundle = get_model_bundle()
scored_df = score_customers(model_bundle["pipeline"], raw_df)
metrics = model_bundle["metrics"]

# --- Header & Executive KPI Strip ---
st.title("📡 SaaS Churn Radar & Revenue-at-Risk Simulator")
st.caption(
    "SQLite-backed XGBoost churn scoring, per-account SHAP explainability, "
    "real-time retention simulations, and batch CSV scoring."
)

total_mrr = scored_df["monthly_spend"].sum()
total_rar = scored_df["revenue_at_risk"].sum()
high_risk_count = int((scored_df["risk_tier"] == "High").sum())
avg_churn_prob = scored_df["churn_probability"].mean() * 100

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Monthly Recurring Revenue", f"${total_mrr:,.0f}")
k2.metric("Total Revenue at Risk (MRR)", f"${total_rar:,.0f}", f"{(total_rar / total_mrr) * 100:.1f}% of MRR")
k3.metric("High-Risk Accounts (>65%)", f"{high_risk_count:,}")
k4.metric("Portfolio Avg Churn Risk", f"{avg_churn_prob:.1f}%")

st.divider()

# --- Main Navigation Tabs ---
tab_radar, tab_sql, tab_model, tab_batch = st.tabs(
    [
        "🎯 Churn Radar & What-If Simulator",
        "🗄️ SQL Cohort Explorer",
        "📊 Model Performance (ROC & PR)",
        "📂 CSV Batch Scoring",
    ]
)

# ==============================================================================
# TAB 1: CHURN RADAR, SHAP DRIVERS & WHAT-IF RETENTION SIMULATOR
# ==============================================================================
with tab_radar:
    st.subheader("Top Revenue-at-Risk Accounts")

    f_col1, f_col2 = st.columns([1, 1])
    with f_col1:
        selected_tiers = st.multiselect(
            "Filter by Plan Tier",
            options=["Enterprise", "Growth", "Starter"],
            default=["Enterprise", "Growth", "Starter"],
        )
    with f_col2:
        selected_contracts = st.multiselect(
            "Filter by Contract Type",
            options=["Month-to-Month", "Annual", "Two-Year"],
            default=["Month-to-Month", "Annual", "Two-Year"],
        )

    filtered_df = scored_df[
        scored_df["plan_tier"].isin(selected_tiers)
        & scored_df["contract_type"].isin(selected_contracts)
    ].sort_values("revenue_at_risk", ascending=False)

    display_cols = [
        "customer_id",
        "company_name",
        "plan_tier",
        "contract_type",
        "monthly_spend",
        "churn_probability",
        "revenue_at_risk",
        "risk_tier",
    ]
    st.dataframe(
        filtered_df[display_cols].head(20).style.format(
            {
                "monthly_spend": "${:,.2f}",
                "churn_probability": "{:.1%}",
                "revenue_at_risk": "${:,.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.subheader("Account Deep-Dive: SHAP Drivers & What-If Retention Simulator")

    if filtered_df.empty:
        st.warning("No accounts match the selected filters. Select at least one Plan Tier and Contract Type.")
    else:
        top_50 = filtered_df.head(50)
        account_options = {
            f"{row.customer_id} — {row.company_name} (${row.revenue_at_risk:,.0f} at risk)": row.customer_id
            for row in top_50.itertuples()
        }
        chosen_label = st.selectbox("Select an Account to Inspect", list(account_options.keys()))
        chosen_id = account_options[chosen_label]
        account_row = filtered_df[filtered_df["customer_id"] == chosen_id].head(1)

        left_col, right_col = st.columns([1, 1], gap="large")

        # --- Left: Top 3 SHAP Drivers ---
        with left_col:
            st.markdown("#### 🔍 Top 3 Churn Drivers (SHAP)")
            drivers_df = explain_single_customer(model_bundle, account_row, top_n=3)

            fig_shap = px.bar(
                drivers_df.sort_values("abs_impact", ascending=True),
                x="shap_impact",
                y="feature",
                color="direction",
                orientation="h",
                color_discrete_map={
                    "Increases Churn Risk": "#EF4444",
                    "Reduces Churn Risk": "#10B981",
                },
                labels={"shap_impact": "SHAP Impact (Log-Odds)", "feature": ""},
            )
            fig_shap.update_layout(
                height=300,
                margin=dict(l=10, r=10, t=20, b=10),
                legend_title_text="",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_shap, use_container_width=True)

            st.caption(
                f"**Current Profile:** Tenure: {int(account_row['tenure_months'].iloc[0])} mo | "
                f"MRR: ${account_row['monthly_spend'].iloc[0]:,.2f} | "
                f"Tickets (30d): {int(account_row['support_tickets_30d'].iloc[0])} | "
                f"Login Drop-off: {account_row['login_dropoff_pct'].iloc[0]:.1f}% | "
                f"NPS: {int(account_row['nps_score'].iloc[0])}"
            )

        # --- Right: Interactive What-If Retention Simulator ---
        with right_col:
            st.markdown("#### 🧪 What-If Retention Simulator")

            curr_discount = int(account_row["discount_pct"].iloc[0])
            curr_onboarding = int(account_row["onboarding_completed"].iloc[0])
            curr_contract = str(account_row["contract_type"].iloc[0])

            sim_discount = st.slider(
                "Retention Discount (%)",
                min_value=0,
                max_value=30,
                value=curr_discount,
                step=5,
            )
            sim_onboarding = st.checkbox(
                "Complete Dedicated Onboarding Call",
                value=bool(curr_onboarding),
            )
            contract_choices = ["Month-to-Month", "Annual", "Two-Year"]
            sim_contract = st.selectbox(
                "Target Contract Upgrade",
                options=contract_choices,
                index=contract_choices.index(curr_contract),
            )

            sim_result = simulate_what_if(
                pipeline=model_bundle["pipeline"],
                customer_row_df=account_row,
                discount_pct=sim_discount,
                onboarding_completed=int(sim_onboarding),
                contract_type=sim_contract,
            )

            s1, s2, s3 = st.columns(3)
            s1.metric(
                "Simulated Churn Risk",
                f"{sim_result['new_prob'] * 100:.1f}%",
                f"{sim_result['prob_delta'] * 100:+.1f}%",
                delta_color="inverse",
            )
            s2.metric(
                "New Revenue at Risk",
                f"${sim_result['new_rar']:,.2f}",
                f"${sim_result['new_rar'] - sim_result['original_rar']:+,.2f}",
                delta_color="inverse",
            )
            s3.metric(
                "Expected Saved MRR",
                f"${sim_result['saved_mrr']:,.2f}/mo",
            )

# ==============================================================================
# TAB 2: SQL-BACKED COHORT EXPLORER
# ==============================================================================
with tab_sql:
    st.subheader("SQL-Backed Customer Cohort Metrics")

    preset_queries = {
        "Churn & MRR by Contract Type": """
SELECT
    contract_type,
    COUNT(*) AS customers,
    ROUND(AVG(monthly_spend), 2) AS avg_mrr,
    ROUND(SUM(monthly_spend), 2) AS total_mrr,
    ROUND(AVG(login_dropoff_pct), 1) AS avg_dropoff_pct,
    ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct
FROM customers
GROUP BY contract_type
ORDER BY churn_rate_pct DESC;
""".strip(),
        "Churn & Support Load by Plan Tier": """
SELECT
    plan_tier,
    COUNT(*) AS customers,
    ROUND(AVG(support_tickets_30d), 2) AS avg_tickets_30d,
    ROUND(AVG(nps_score), 2) AS avg_nps,
    ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct
FROM customers
GROUP BY plan_tier
ORDER BY churn_rate_pct DESC;
""".strip(),
        "Onboarding Impact on Churn": """
SELECT
    CASE WHEN onboarding_completed = 1 THEN 'Completed' ELSE 'Not Completed' END AS onboarding_status,
    COUNT(*) AS customers,
    ROUND(AVG(tenure_months), 1) AS avg_tenure_mo,
    ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct
FROM customers
GROUP BY onboarding_completed;
""".strip(),
    }

    selected_preset = st.selectbox("Choose a Preset SQL Cohort Query", list(preset_queries.keys()))
    sql_input = st.text_area("SQLite Query (Read-Only SELECT)", value=preset_queries[selected_preset], height=180)

    if st.button("Run SQL Query", type="primary"):
        cleaned_sql = sql_input.strip().lower()
        if not cleaned_sql.startswith("select"):
            st.error("Only read-only SELECT queries are permitted in this panel.")
        else:
            try:
                sql_df = run_sql_query(sql_input)
                st.dataframe(sql_df, use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"SQL Error: {exc}")
    else:
        st.dataframe(run_sql_query(preset_queries[selected_preset]), use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 3: MODEL PERFORMANCE (ROC-AUC & PRECISION-RECALL)
# ==============================================================================
with tab_model:
    st.subheader("XGBoost Pipeline Evaluation (20% Holdout Test Set)")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    m2.metric("PR-AUC", f"{metrics['pr_auc']:.3f}")
    m3.metric("Precision", f"{metrics['precision']:.3f}")
    m4.metric("Recall", f"{metrics['recall']:.3f}")
    m5.metric("F1 Score", f"{metrics['f1']:.3f}")

    c1, c2 = st.columns(2)
    with c1:
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=metrics["roc_curve"]["fpr"],
                y=metrics["roc_curve"]["tpr"],
                mode="lines",
                name=f"XGBoost (AUC = {metrics['roc_auc']:.3f})",
                line=dict(color="#2563EB", width=3),
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline",
                line=dict(color="#9CA3AF", dash="dash"),
            )
        )
        fig_roc.update_layout(
            title="ROC Curve",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=360,
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with c2:
        fig_pr = go.Figure()
        fig_pr.add_trace(
            go.Scatter(
                x=metrics["pr_curve"]["recall"],
                y=metrics["pr_curve"]["precision"],
                mode="lines",
                name=f"XGBoost (PR-AUC = {metrics['pr_auc']:.3f})",
                line=dict(color="#10B981", width=3),
            )
        )
        fig_pr.update_layout(
            title="Precision-Recall Curve",
            xaxis_title="Recall",
            yaxis_title="Precision",
            height=360,
        )
        st.plotly_chart(fig_pr, use_container_width=True)

# ==============================================================================
# TAB 4: CSV BATCH UPLOAD & PRIORITIZED OUTREACH EXPORT
# ==============================================================================
with tab_batch:
    st.subheader("Batch Score Any Custom Customer CSV")
    st.write(
        "Upload a CSV containing the required columns to score churn probabilities "
        "and download a prioritized retention outreach list."
    )

    sample_csv = raw_df.drop(columns=["churned"]).head(25).to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Sample CSV Template (25 Rows)",
        data=sample_csv,
        file_name="sample_saas_customers.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            batch_df = pd.read_csv(uploaded_file, encoding="latin1")

        missing_cols = [col for col in REQUIRED_FEATURES if col not in batch_df.columns]
        if missing_cols:
            st.error(f"Missing required columns: {', '.join(missing_cols)}")
        else:
            scored_batch = score_customers(model_bundle["pipeline"], batch_df).sort_values(
                "revenue_at_risk", ascending=False
            )
            st.success(f"Scored {len(scored_batch):,} accounts successfully!")
            st.dataframe(scored_batch.head(25), use_container_width=True, hide_index=True)

            outreach_csv = scored_batch.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Prioritized Outreach List (CSV)",
                data=outreach_csv,
                file_name="prioritized_churn_outreach.csv",
                mime="text/csv",
                type="primary",
            )