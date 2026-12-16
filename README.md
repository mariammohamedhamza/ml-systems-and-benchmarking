# Customer Intelligence & Retention Platform

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-LightGBM-green)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple)

An end-to-end, production-oriented **Customer Intelligence & Retention Platform** built on the **UCI Online Retail II** dataset (~1.06M transactions). Rather than stopping at offline model training, this system unifies **Leakage-Free Churn Prediction**, **Revenue Forecasting**, **Hybrid Product Recommendations**, **Behavioral Segmentation**, **Anomaly Detection**, **Business ROI Optimization**, **SHAP Explainability**, a **FastAPI** inference service, and an interactive **Streamlit** executive dashboard.

---

## Business Problem & Impact

In e-commerce and wholesale retail, treating all at-risk customers equally wastes retention budgets on low-value accounts or customers who would have stayed anyway. This platform solves three core business questions:

1. **Who is likely to churn, and how much revenue is at risk?** — Combines calibrated churn probabilities with customer spend (`PriorityScore = ChurnRiskScore × log1p(MonetaryTotal)`) to route accounts into actionable tiers (`VIP Urgent Retention`, `Automated Win-Back`, `Cross-Sell & Loyalty`, `Audit / Bulk & Return Review`).
2. **Why is a specific customer churning, and when should we intervene?** — Provides Global & Local **SHAP** explanations per customer alongside a **Profit-Curve Threshold Optimizer** that selects the decision cutoff maximizing expected campaign Net Profit.
3. **What should we recommend to re-engage them?** — Generates personalized top-K product recommendations using a **Hybrid Recommender** (Item-Item Collaborative Filtering + TF-IDF Content-Based Filtering).

---

## System Architecture

```text
UCI Online Retail II (~1.06M Raw Rows)
       │
       ▼
[1. Leakage-Free Ingestion & Cleaning]
  • Preserves Return/Cancellation rows ('C' / Quantity < 0) for ReturnRatio
  • Preserves High-Value VIP / Wholesale tail (no blind IQR deletion)
       │
       ├──► [2. EDA & Cohort Retention] ──► Monthly Retention Heatmap, Weekday/Hourly Trends
       ├──► [3. Time-Series Forecasting] ─► Daily Revenue Forecast (Lags, Rolling Stats, Temporal Split)
       │
       ▼ (Strict Temporal Cutoff: SnapshotDate + 90-Day Horizon)
[4. Feature Engineering]
  • RFM + Tenure + Velocity/Trend Ratios (14D/30D/90D) + Return Friction
       │
       ├──► [5. Churn Modeling & Survival] ──► Logistic Regression / LightGBM / XGBoost + PSI Drift Monitor
       │         └──► Calibration (Brier Score) + Business ROI Profit Curve + Global/Local SHAP
       │
       ├──► [6. Hybrid Recommender] ─────────► Item-Item CF (70%) + TF-IDF Content (30%) [Precision@K / Recall@K]
       │
       └──► [7. Segmentation & Anomalies] ───► Log1p + RobustScaler + KMeans Personas + Isolation Forest
                                                     │
                                                     ▼
                                [8. Unified Artifacts: platform_bundle.joblib]
                                        ┌────────────┴────────────┐
                                        ▼                         ▼
                             FastAPI Service (api/main.py)   Streamlit UI (dashboard/app.py)
                             • GET  /health                  • Executive KPIs
                             • GET  /customers/{id}          • Risk × Value Retention Queue
                             • POST /score (Real-Time)       • Segments & Anomaly Triage
                                                             • Real-Time What-If Simulator
