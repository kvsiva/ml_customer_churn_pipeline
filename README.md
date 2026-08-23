# Practical Machine Learning Pipeline — Customer Churn

This project implements the 12 stages from the supplied Machine Learning Pipeline diagram.

## Business problem

Predict whether a customer will churn so the business can proactively take retention action.

## Pipeline

1. Define the problem
2. Collect the data
3. Explore & understand data
4. Preprocess the data
5. Split the data — 70% train / 15% validation / 15% test
6. Select & train models
7. Tune hyperparameters with GridSearchCV
8. Evaluate using Accuracy, Precision, Recall, F1 and ROC-AUC
9. Deploy the model as a FastAPI REST service
10. Monitor distribution changes, latency and labelled performance
11. Retrain with new labelled data
12. Convert predictions into retention actions

## Run

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt

python ml_pipeline.py
```

The first run creates:

- data/customer_churn.csv
- model/churn_model.joblib
- model/metrics.json

## Start the API

```bash
uvicorn api:app --reload
```

Open:

http://127.0.0.1:8000/docs

## Example POST /predict

```json
{
  "age": 34,
  "tenure_months": 8,
  "monthly_charges": 110,
  "support_calls": 5,
  "senior_customer": 0,
  "contract": "Month-to-month",
  "internet_service": "Fiber",
  "payment_method": "Electronic check"
}
```

Example business response:

```json
{
  "prediction": "CHURN",
  "churn_probability": 0.78,
  "retention_action": "Trigger retention campaign",
  "latency_ms": 4.2
}
```

## Production evolution

Replace the demo data generator with:

- PostgreSQL/MySQL/Oracle data ingestion
- REST/GraphQL APIs
- Kafka event streams
- Cloud object storage
- scheduled retraining
- MLflow/model registry
- Docker + Kubernetes
- Prometheus/Grafana monitoring
- CI/CD with GitHub Actions or Jenkins

The key principle is:

**A great ML model is not the goal. A great business solution is.**
# ml_customer_churn_pipeline
