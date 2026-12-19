# Telecom Customer Churn Prediction | Binary Logistic Regression with statsmodels

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![statsmodels](https://img.shields.io/badge/Model-statsmodels%20Logit-informational)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

> **Which customers will leave, why do they leave, and who should the retention team call first?**

An end-to-end, business-focused case study that uses **binary logistic regression (statsmodels)** to predict customer churn, explain its drivers through **odds ratios**, and turn the model into an actionable **customer-targeting strategy**.

---

## Business Problem

A telecom company loses roughly **1 in 4 customers** (25.5% churn). Winning a new customer costs far more than keeping an existing one, and the retention team has a limited budget. The company needs to:

1. **Understand** what drives churn, so it can fix root causes
2. **Predict** each customer's churn probability, so the riskiest customers are contacted first

## Key Results

| Metric | Result |
|---|---|
| Dataset | 5,000 customers, 25.5% churn rate |
| **Test AUC** | **0.80** (train 0.81, so no overfitting) |
| McFadden pseudo R-squared | 0.215 |
| Recall at tuned threshold (0.27) | **72.2%** of churners caught |
| Precision at tuned threshold | 47.3% |
| Highest-risk 10% of customers | churn at **66%**, which is **2.6x** the average |
| Contacting the top 30% by risk | reaches **~62% of all churners** (vs 30% by random calling) |

## What Drives Churn? (Odds Ratios)

![Odds ratios](images/odds_ratios.png)

All effects are *holding the other variables constant*. Odds ratio below 1 means lower churn odds, above 1 means higher.

| Factor | Odds ratio (95% CI) | Meaning |
|---|---|---|
| Two-year contract (vs month-to-month) | 0.12 (0.08 to 0.19) | ~88% lower odds of churn |
| One-year contract (vs month-to-month) | 0.41 (0.32 to 0.51) | ~59% lower odds |
| Has tech support | 0.52 (0.44 to 0.63) | ~48% lower odds |
| Has auto-pay | 0.62 (0.52 to 0.74) | ~38% lower odds |
| Tenure, per extra month | 0.96 (0.95 to 0.97) | ~38% lower odds per extra **year** |
| Fiber (vs DSL) | 1.58 (1.20 to 2.08) | ~58% higher odds |
| Each support call in last 90 days | 1.30 (1.22 to 1.38) | ~30% higher odds |
| Each late payment in last 12 months | 1.24 (1.13 to 1.36) | ~24% higher odds |
| Monthly charges, per USD | 1.02 (1.01 to 1.02) | ~17% higher odds per **10 USD** |
| No internet (vs DSL) | 1.01 (0.71 to 1.44) | No significant difference |

> These are changes in *odds*, not probability, and they show association rather than proven causation.

## Business Recommendations

| Insight | Action |
|---|---|
| Month-to-month customers churn at ~38% vs ~4% on two-year contracts | Offer discounts or perks to move customers to 1 or 2-year plans |
| Tech support cuts churn odds by ~48% | Bundle a free tech-support trial, especially for fiber customers |
| Auto-pay cuts churn odds by ~38% | Give a small bill credit for enrolling in auto-pay |
| Each support call raises odds by ~30% | Trigger a proactive follow-up after 3 or more calls in 90 days |
| Fiber customers have ~58% higher odds | Investigate fiber service quality and pricing |
| Top 30% highest-risk customers hold ~62% of churners | Focus retention campaigns on this segment first |

## Visual Highlights

**Exploratory analysis**
![EDA](images/eda_overview.png)

**Model performance on unseen data**
![Performance](images/model_performance.png)

**Business impact: who to target**
![Gains](images/gains_chart.png)

## Approach

1. **Data quality checks**: missing values, duplicates, target balance
2. **EDA**: churn rate by contract, internet service, tenure and support calls
3. **Preparation**: avoided the dummy-variable trap, one-hot encoded categoricals with explicit reference groups, stratified 80/20 train/test split
4. **Assumption checks**: events per variable and Variance Inflation Factor (VIF) for multicollinearity
5. **Modelling with statsmodels `Logit`**: fitted a full model, found `senior_citizen` insignificant (p = 0.99), removed it, and confirmed with a **likelihood-ratio test** and **AIC/BIC** that the simpler model is just as good
6. **Interpretation**: odds ratios with 95% confidence intervals
7. **Evaluation**: ROC-AUC, confusion matrix, and a classification threshold tuned on the *training* data (to avoid test-set leakage) because the classes are imbalanced
8. **Business impact**: decile and cumulative-gains analysis to show how many churners a retention campaign reaches
9. **Scoring**: example of using the model on new customers

**Why logistic regression with statsmodels?** Unlike black-box models, it is fully explainable, and statsmodels provides the statistical inference (p-values, confidence intervals, likelihood tests) that scikit-learn does not. This is what you need when stakeholders ask *"why does the model say that?"*.

## Dataset

The dataset (`data/telecom_churn.csv`) is **synthetic**. It was generated with `src/generate_data.py` (fixed random seed, fully reproducible) so that it mimics real telecom behaviour. The same notebook works on real data such as the Kaggle *Telco Customer Churn* dataset.

| Column | Description |
|---|---|
| `customer_id` | Unique customer ID |
| `tenure_months` | Months with the company |
| `monthly_charges` | Monthly bill (USD) |
| `contract` | Month-to-month / One year / Two year |
| `internet_service` | DSL / Fiber / No internet |
| `tech_support` | Has tech support add-on (Yes / No / No internet) |
| `auto_pay` | Pays automatically (Yes / No) |
| `senior_citizen` | 1 = senior citizen |
| `support_calls_90d` | Customer-service calls in the last 90 days |
| `late_payments_12m` | Late payments in the last 12 months |
| `churn` | **Target**: 1 = churned, 0 = stayed |

## Project Structure

```
telecom-churn-logistic-regression/
├── data/
│   └── telecom_churn.csv                  # 5,000 customers (synthetic)
├── images/                                # Charts used in this README
├── notebooks/
│   └── churn_logistic_regression.ipynb    # Full analysis with outputs
├── src/
│   └── generate_data.py                   # Reproducible data generator
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone https://github.com/[your-username]/telecom-churn-logistic-regression.git
cd telecom-churn-logistic-regression

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook notebooks/churn_logistic_regression.ipynb
```

Optional, to regenerate the dataset: `python src/generate_data.py`

## Limitations and Next Steps

**Limitations**
- Synthetic data. Real data would be messier (missing values, outliers, drift).
- The results show association, not causation, so any discount strategy should be A/B tested.
- Continuous variables are assumed to be linear in the log-odds, and interactions were not explored.
- A single train/test split was used rather than cross-validation.

**Next steps**
- Test interaction terms and non-linear effects (e.g. splines for tenure)
- Compare with Random Forest / XGBoost to quantify the accuracy-vs-interpretability trade-off
- Add calibration checks and cost-based threshold selection
- Deploy the scoring model as a small Streamlit or FastAPI app

## Skills Demonstrated

Binary logistic regression (statsmodels) | Odds-ratio interpretation | Multicollinearity (VIF) | Likelihood-ratio test, AIC/BIC | ROC-AUC and threshold tuning on imbalanced data | Lift and gains analysis | Translating model output into business actions

## Author

**[Your Name]**
[LinkedIn](https://www.linkedin.com/in/[your-profile]) | [GitHub](https://github.com/[your-username])
