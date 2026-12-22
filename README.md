# AI-Powered Customer Churn Prediction System

## Overview
An end-to-end machine-learning project that estimates whether a telecom customer may leave a service. It demonstrates data preparation, model comparison, evaluation and a Streamlit prediction dashboard.

## Important dataset note
`data/customer_churn_demo.csv` is **synthetic demonstration data** generated for this project. It is not real customer information and its model scores are not evidence of real-world performance. For a stronger final submission, replace it with a properly licensed public telecom churn dataset (for example, the IBM Telco Customer Churn sample), map its columns to the fields used here, and retrain.

## Features
- Missing-value handling and categorical one-hot encoding
- Logistic Regression and Random Forest comparison
- Accuracy, precision, recall, F1 and ROC-AUC evaluation
- Saved preprocessing + model pipeline
- Interactive Streamlit customer-profile predictor

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Train
```bash
python src/train.py
```
This creates `models/churn_pipeline.joblib` and `models/metrics.json`.

## Launch dashboard
```bash
streamlit run app.py
```

## Project structure
```text
labmentix_customer_churn_project/
├── app.py
├── data/customer_churn_demo.csv
├── models/                 # generated after training
├── reports/
├── src/train.py
├── requirements.txt
└── README.md
```

## Responsible use
A churn score is a probabilistic estimate, not a fact. Do not use it as the sole basis for decisions affecting customers. Check data quality, privacy, fairness, calibration and performance on representative real data before deployment.
