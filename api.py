from contextlib import asynccontextmanager
from io import BytesIO
import json
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.bnn import load_bnn
from src.explain import ChurnExplainer
from src.preprocess import FEATURE_COLS
from src.store import PredictionStore

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"


class AppState:
    def __init__(self) -> None:
        self.model = None
        self.preprocessor = None
        self.feature_names: list[str] = []
        self.schema: dict = {}
        self.config: dict = {}
        self.metrics: dict = {}
        self.global_shap: list[dict] = []
        self.explainer: ChurnExplainer | None = None
        self.store = PredictionStore()
        self.loaded = False

    def load(self) -> bool:
        required = [
            ARTIFACTS_DIR / "bnn.pt",
            ARTIFACTS_DIR / "preprocessor.joblib",
            ARTIFACTS_DIR / "feature_names.json",
            ARTIFACTS_DIR / "schema.json",
            ARTIFACTS_DIR / "config.json",
            ARTIFACTS_DIR / "background.npy",
            ARTIFACTS_DIR / "X_train.npy",
            ARTIFACTS_DIR / "shap_global.json",
            REPORTS_DIR / "metrics.json",
        ]
        if not all(p.exists() for p in required):
            self.loaded = False
            return False

        self.model = load_bnn(ARTIFACTS_DIR / "bnn.pt")
        self.preprocessor = joblib.load(ARTIFACTS_DIR / "preprocessor.joblib")
        self.feature_names = json.loads((ARTIFACTS_DIR / "feature_names.json").read_text())
        self.schema = json.loads((ARTIFACTS_DIR / "schema.json").read_text())
        self.config = json.loads((ARTIFACTS_DIR / "config.json").read_text())
        self.metrics = json.loads((REPORTS_DIR / "metrics.json").read_text())
        self.global_shap = json.loads((ARTIFACTS_DIR / "shap_global.json").read_text())
        background = np.load(ARTIFACTS_DIR / "background.npy")
        X_train = np.load(ARTIFACTS_DIR / "X_train.npy")
        self.explainer = ChurnExplainer(
            model=self.model,
            background=background,
            X_train=X_train,
            feature_names=self.feature_names,
            seed=42,
        )
        self.loaded = True
        return True


state = AppState()


def require_loaded() -> AppState:
    if not state.loaded:
        state.load()
    if not state.loaded:
        raise HTTPException(status_code=503, detail="run python -m src.train first")
    return state


def _load_schema_for_validation() -> dict:
    if state.schema:
        return state.schema
    schema_path = ARTIFACTS_DIR / "schema.json"
    if schema_path.exists():
        return json.loads(schema_path.read_text())
    return {}


class CustomerInput(BaseModel):
    customer_id: Optional[str] = None
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: float = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_against_schema(self):
        schema = _load_schema_for_validation()
        cat_schema = schema.get("categorical", {})
        for field, allowed in cat_schema.items():
            val = getattr(self, field)
            if val not in allowed:
                raise ValueError(
                    f"Invalid value '{val}' for {field}. Allowed: {allowed}"
                )
        return self


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.load()
    yield


app = FastAPI(title="Explainable Customer Churn API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, _exc: Exception):
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def _predict_single(customer: CustomerInput) -> tuple[np.ndarray, dict]:
    st = require_loaded()
    raw_dict = customer.model_dump(exclude={"customer_id"})
    df_row = pd.DataFrame([{col: raw_dict[col] for col in FEATURE_COLS}])
    x_t = st.preprocessor.transform(df_row).astype(np.float32)

    n_mc = int(st.config.get("n_mc_samples", 100))
    stats = st.model.predict_mc(x_t, n_samples=n_mc, seed=42)
    prob = float(stats["mean"][0])
    std = float(stats["std"][0])
    ci_low = float(stats["ci_low"][0])
    ci_high = float(stats["ci_high"][0])
    threshold = float(st.config["threshold"])

    q33 = float(st.config["uncertainty_quantiles"]["q33"])
    q66 = float(st.config["uncertainty_quantiles"]["q66"])
    if std <= q33:
        uncertainty_level = "Low"
    elif std <= q66:
        uncertainty_level = "Medium"
    else:
        uncertainty_level = "High"

    if prob < 0.3:
        risk_band = "Low"
    elif prob <= 0.6:
        risk_band = "Medium"
    else:
        risk_band = "High"

    output = {
        "churn_probability": round(prob, 6),
        "uncertainty_std": round(std, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "uncertainty_level": uncertainty_level,
        "risk_band": risk_band,
        "predicted_churn": bool(prob >= threshold),
        "threshold": threshold,
    }
    return x_t, output


def _build_pdf_report(customer: CustomerInput, explanation: dict) -> bytes:
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, title="Customer Churn XAI Report")
    styles = getSampleStyleSheet()
    elements = [
        Paragraph("Explainable Customer Churn Prediction Report", styles["Title"]),
        Spacer(1, 10),
        Paragraph(
            f"Customer ID: {customer.customer_id or 'N/A'} | "
            f"Churn Probability: {explanation['churn_probability']:.2%} | "
            f"Uncertainty (std): ±{explanation['uncertainty_std']:.4f} ({explanation['uncertainty_level']}) | "
            f"95% CI: [{explanation['ci_low']:.2%}, {explanation['ci_high']:.2%}] | "
            f"Risk Band: {explanation['risk_band']} | "
            f"Predicted Churn: {explanation['predicted_churn']} (threshold={explanation['threshold']:.4f})",
            styles["Normal"],
        ),
        Spacer(1, 14),
        Paragraph("Customer Inputs", styles["Heading2"]),
    ]

    input_rows = [["Feature", "Value"]]
    for k, v in customer.model_dump(exclude={"customer_id"}).items():
        input_rows.append([k, str(v)])
    input_table = Table(input_rows, colWidths=[180, 300])
    input_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b6cb0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.extend([input_table, Spacer(1, 14), Paragraph("Top SHAP Contributions", styles["Heading2"])])

    shap_rows = [["Feature", "SHAP Contribution"]] + [
        [item["feature"], f"{item['contribution']:+.5f}"] for item in explanation["shap_top"]
    ]
    shap_table = Table(shap_rows, colWidths=[300, 180])
    shap_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c5282")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.extend([shap_table, Spacer(1, 14), Paragraph("Top LIME Contributions", styles["Heading2"])])

    lime_rows = [["Feature Rule", "LIME Weight"]] + [
        [item["feature"], f"{item['contribution']:+.5f}"] for item in explanation["lime_top"]
    ]
    lime_table = Table(lime_rows, colWidths=[300, 180])
    lime_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#285e61")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.append(lime_table)
    doc.build(elements)
    return buf.getvalue()


@app.get("/health")
def health():
    if not state.loaded:
        state.load()
    return {
        "status": "ok" if state.loaded else "model_not_loaded",
        "model_loaded": state.loaded,
        "mongo_connected": state.store.is_mongo_connected(),
        "data_source": state.config.get("data_source") if state.loaded else None,
    }


@app.get("/schema")
def get_schema():
    st = require_loaded()
    return st.schema


@app.get("/metrics")
def get_metrics():
    st = require_loaded()
    return st.metrics


@app.get("/global-importance")
def get_global_importance():
    st = require_loaded()
    return {"items": st.global_shap}


@app.post("/predict")
def predict(customer: CustomerInput):
    st = require_loaded()
    _, output = _predict_single(customer)
    st.store.save_prediction(customer.model_dump(), output)
    return output


@app.post("/explain")
def explain(customer: CustomerInput):
    st = require_loaded()
    x_t, output = _predict_single(customer)
    exp = st.explainer.explain_customer(x_t[0], top_k=8, shap_nsamples=200, lime_samples=1000)
    full_output = {**output, **exp}
    st.store.save_prediction(customer.model_dump(), full_output)
    return full_output


@app.post("/report")
def report(customer: CustomerInput):
    st = require_loaded()
    x_t, output = _predict_single(customer)
    exp = st.explainer.explain_customer(x_t[0], top_k=8, shap_nsamples=200, lime_samples=1000)
    full_output = {**output, **exp}
    pdf_bytes = _build_pdf_report(customer, full_output)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=churn_report.pdf"},
    )


@app.get("/history")
def history(limit: int = Query(default=20, ge=1, le=200)):
    return {"items": state.store.get_history(limit=limit)}
