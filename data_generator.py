import os
import sqlite3
import numpy as np
import pandas as pd

DB_PATH = "saas_churn.db"


def generate_saas_data(n_customers: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic B2B SaaS customer dataset."""
    rng = np.random.default_rng(seed)

    customer_ids = [f"CUST-{10001 + i}" for i in range(n_customers)]

    prefixes = [
        "Apex", "Nova", "Cloud", "Vortex", "Pulse", "Stratos", "Metric",
        "Bright", "Core", "Summit", "Nexus", "Orbit", "Quantum", "Signal"
    ]
    suffixes = [
        "Labs", "Systems", "Tech", "Analytics", "Solutions", "HQ",
        "Works", "Dynamics", "Cloud", "Digital", "Group", "Software"
    ]
    company_names = [
        f"{rng.choice(prefixes)} {rng.choice(suffixes)} {i + 1}"
        for i in range(n_customers)
    ]

    plan_tiers = rng.choice(
        ["Starter", "Growth", "Enterprise"],
        size=n_customers,
        p=[0.50, 0.35, 0.15],
    )

    contract_types = rng.choice(
        ["Month-to-Month", "Annual", "Two-Year"],
        size=n_customers,
        p=[0.52, 0.33, 0.15],
    )

    tenure_months = rng.integers(1, 49, size=n_customers)

    # Monthly spend (MRR) scaled by plan tier
    base_spend = np.where(
        plan_tiers == "Starter",
        rng.uniform(49, 199, size=n_customers),
        np.where(
            plan_tiers == "Growth",
            rng.uniform(250, 899, size=n_customers),
            rng.uniform(1000, 3500, size=n_customers),
        ),
    )
    monthly_spend = np.round(base_spend, 2)

    # Behavioral & engagement signals
    support_tickets_30d = rng.poisson(lam=1.8, size=n_customers)
    login_dropoff_pct = np.round(np.clip(rng.normal(loc=22, scale=20, size=n_customers), 0, 95), 1)
    onboarding_completed = rng.choice([0, 1], size=n_customers, p=[0.28, 0.72])
    discount_pct = rng.choice([0, 5, 10, 15, 20], size=n_customers, p=[0.55, 0.15, 0.15, 0.10, 0.05])
    nps_score = np.clip(
        np.round(8.2 - (login_dropoff_pct / 25.0) - (support_tickets_30d * 0.45) + rng.normal(0, 1.2, size=n_customers)),
        0,
        10,
    ).astype(int)

    # Realistic churn log-odds model
    contract_effect = np.where(
        contract_types == "Month-to-Month", 0.95,
        np.where(contract_types == "Annual", -0.55, -1.15)
    )

    log_odds = (
        -2.35
        + 0.042 * login_dropoff_pct
        + 0.38 * support_tickets_30d
        + contract_effect
        - 0.85 * onboarding_completed
        - 0.045 * discount_pct
        - 0.03 * tenure_months
        - 0.12 * nps_score
        + rng.normal(0, 0.45, size=n_customers)
    )

    churn_prob = 1 / (1 + np.exp(-log_odds))
    churned = (rng.uniform(0, 1, size=n_customers) < churn_prob).astype(int)

    df = pd.DataFrame({
        "customer_id": customer_ids,
        "company_name": company_names,
        "plan_tier": plan_tiers,
        "contract_type": contract_types,
        "tenure_months": tenure_months,
        "monthly_spend": monthly_spend,
        "support_tickets_30d": support_tickets_30d,
        "login_dropoff_pct": login_dropoff_pct,
        "onboarding_completed": onboarding_completed,
        "discount_pct": discount_pct,
        "nps_score": nps_score,
        "churned": churned,
    })

    return df


def init_database(db_path: str = DB_PATH, force_rebuild: bool = False) -> str:
    """Create the SQLite database and populate the customers table if needed."""
    if os.path.exists(db_path) and not force_rebuild:
        return db_path

    df = generate_saas_data(n_customers=2500, seed=42)

    with sqlite3.connect(db_path) as conn:
        df.to_sql("customers", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_contract ON customers(contract_type);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_plan ON customers(plan_tier);")

    return db_path


def run_exploratory_sql_checks(db_path: str = DB_PATH) -> None:
    """Run basic cleaning and cohort verification queries against SQLite."""
    with sqlite3.connect(db_path) as conn:
        total_rows = pd.read_sql_query("SELECT COUNT(*) AS total_customers FROM customers;", conn)
        null_check = pd.read_sql_query(
            """
            SELECT
                SUM(CASE WHEN customer_id IS NULL THEN 1 ELSE 0 END) AS null_ids,
                SUM(CASE WHEN monthly_spend IS NULL THEN 1 ELSE 0 END) AS null_spend,
                SUM(CASE WHEN churned IS NULL THEN 1 ELSE 0 END) AS null_churn
            FROM customers;
            """,
            conn,
        )
        cohort_summary = pd.read_sql_query(
            """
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
            """,
            conn,
        )

    print("\n=== 1. DATABASE ROW COUNT ===")
    print(total_rows.to_string(index=False))

    print("\n=== 2. MISSING VALUE CHECK ===")
    print(null_check.to_string(index=False))

    print("\n=== 3. COHORT CHURN SUMMARY BY CONTRACT TYPE ===")
    print(cohort_summary.to_string(index=False))


if __name__ == "__main__":
    print("Building SQLite database (saas_churn.db) with 2,500 SaaS accounts...")
    init_database(DB_PATH, force_rebuild=True)
    run_exploratory_sql_checks(DB_PATH)
    print("\nDone! saas_churn.db is ready.")