# Explainable Customer Churn Prediction (BNN + SHAP + LIME)

Bayesian Neural Network (Bayes-by-Backprop in PyTorch) for IBM Telco Customer Churn prediction with epistemic uncertainty quantification, SHAP & LIME explanations, FastAPI backend (MongoDB + JSONL fallback), PDF reporting, and Streamlit dashboard.

## 1. Environment Setup

Requires Python 3.11 on macOS Intel (`x86_64`) or compatible CPU environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Train Model & Generate Artifacts

```bash
python -m src.train
```

## 3. Start FastAPI Backend

```bash
uvicorn src.api:app --port 8000
```

## 4. Launch Streamlit Frontend

```bash
streamlit run app/streamlit_app.py
```

## Tests

```bash
pytest -q
```
