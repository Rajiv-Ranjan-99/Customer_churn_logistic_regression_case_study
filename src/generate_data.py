"""
Generates a synthetic telecom customer churn dataset.

The data is SYNTHETIC (created for learning / portfolio purposes) but the
relationships are designed to mimic real telecom behaviour:
  - new customers on month-to-month contracts churn the most
  - fibre customers with high bills churn more
  - tech support, longer contracts and auto-pay reduce churn
  - many support calls and late payments increase churn

Run (from the project root):  python src/generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 5000

contract = rng.choice(["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.25, 0.20])
internet = rng.choice(["DSL", "Fiber", "No internet"], N, p=[0.35, 0.45, 0.20])

tenure = np.where(contract == "Month-to-month", rng.gamma(2.0, 8, N),
         np.where(contract == "One year", rng.gamma(3.0, 9, N), rng.gamma(4.0, 10, N)))
tenure = np.clip(tenure.round(), 1, 72).astype(int)

base = np.where(internet == "Fiber", 80, np.where(internet == "DSL", 55, 25))
monthly = np.clip(base + rng.normal(0, 10, N), 18, 120).round(2)

tech_support = np.where(internet == "No internet", "No internet",
                np.where(rng.random(N) < 0.40, "Yes", "No"))
autopay = rng.choice(["Yes", "No"], N, p=[0.45, 0.55])
senior = rng.choice([0, 1], N, p=[0.84, 0.16])
support_calls = rng.poisson(np.where(contract == "Month-to-month", 1.8, 1.0))
late_payments = rng.poisson(np.where(autopay == "Yes", 0.3, 0.9))

# True (hidden) churn process
z = (-0.4
     - 0.045 * tenure
     + 0.018 * (monthly - 60)
     + 0.35 * (internet == "Fiber")
     - 0.9 * (contract == "One year")
     - 1.8 * (contract == "Two year")
     - 0.7 * (tech_support == "Yes")
     - 0.5 * (autopay == "Yes")
     + 0.30 * support_calls
     + 0.25 * late_payments
     + 0.25 * senior
     + rng.normal(0, 0.6, N))
churn = (rng.random(N) < 1 / (1 + np.exp(-z))).astype(int)

df = pd.DataFrame({
    "customer_id": [f"CUST{i:05d}" for i in range(1, N + 1)],
    "tenure_months": tenure,
    "monthly_charges": monthly,
    "contract": contract,
    "internet_service": internet,
    "tech_support": tech_support,
    "auto_pay": autopay,
    "senior_citizen": senior,
    "support_calls_90d": support_calls,
    "late_payments_12m": late_payments,
    "churn": churn,
})
out_path = Path(__file__).resolve().parent.parent / "data" / "telecom_churn.csv"
out_path.parent.mkdir(exist_ok=True)
df.to_csv(out_path, index=False)
print(df.shape, "churn rate:", round(df.churn.mean(), 3))
