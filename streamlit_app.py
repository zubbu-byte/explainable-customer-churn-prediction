import os
from dotenv import load_dotenv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

load_dotenv()
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Explainable Customer Churn (BNN + XAI)", layout="wide")
st.title("Explainable Customer Churn Prediction (BNN + SHAP + LIME)")


def api_get(path: str, params: dict | None = None):
    resp = requests.get(f"{API_URL}{path}", params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, payload: dict, timeout: int = 60):
    resp = requests.post(f"{API_URL}{path}", json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp


def plot_contributions(items: list[dict], title: str) -> plt.Figure:
    ordered = list(reversed(items))
    labels = [d["feature"] for d in ordered]
    vals = [d["contribution"] for d in ordered]
    bar_colors = ["#c53030" if v >= 0 else "#2b6cb0" for v in vals]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(labels, vals, color=bar_colors)
    ax.axvline(0.0, color="#4a5568", linewidth=0.8)
    ax.set_xlabel("Contribution toward Churn (+ increases risk, - decreases risk)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


try:
    health = api_get("/health")
    if not health.get("model_loaded"):
        st.warning("Model artifacts are not loaded yet. Run `python -m src.train` and restart the API.")
        st.stop()
    schema = api_get("/schema")
except requests.RequestException:
    st.error(
        f"Cannot reach FastAPI backend at {API_URL}. "
        "Start it first with: `uvicorn src.api:app --port 8000`"
    )
    st.stop()
except Exception as exc:
    st.error(f"Unexpected error contacting API at {API_URL}: {exc}")
    st.stop()


def default_payload(schema_data: dict) -> dict:
    payload = {"customer_id": "CUST-0001"}
    for col, info in schema_data["numeric"].items():
        payload[col] = float(info["median"])
    payload["SeniorCitizen"] = 0
    for col, opts in schema_data["categorical"].items():
        payload[col] = opts[0]
    return payload


if "customer_payload" not in st.session_state:
    st.session_state["customer_payload"] = default_payload(schema)

tab_predict, tab_explain, tab_global, tab_history = st.tabs(
    ["Predict", "Explain", "Global Insights", "History"]
)

with tab_predict:
    st.subheader("Customer Profile")
    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        current = st.session_state["customer_payload"]

        customer_id = c1.text_input("customer_id (optional)", value=current.get("customer_id") or "")
        senior = c2.selectbox(
            "SeniorCitizen",
            options=schema.get("senior_citizen", [0, 1]),
            index=0 if current.get("SeniorCitizen", 0) == 0 else 1,
        )
        tenure_info = schema["numeric"]["tenure"]
        tenure = c3.number_input(
            "tenure (months)",
            min_value=0.0,
            max_value=float(max(tenure_info["max"] * 2, 120.0)),
            value=float(current["tenure"]),
            step=1.0,
        )

        mc_info = schema["numeric"]["MonthlyCharges"]
        tc_info = schema["numeric"]["TotalCharges"]
        monthly_charges = c1.number_input(
            "MonthlyCharges",
            min_value=0.0,
            max_value=float(max(mc_info["max"] * 2, 500.0)),
            value=float(current["MonthlyCharges"]),
            step=1.0,
        )
        total_charges = c2.number_input(
            "TotalCharges",
            min_value=0.0,
            max_value=float(max(tc_info["max"] * 2, 20000.0)),
            value=float(current["TotalCharges"]),
            step=10.0,
        )

        cat_values = {}
        cat_items = list(schema["categorical"].items())
        cols = [c1, c2, c3]
        for idx, (col_name, options) in enumerate(cat_items):
            default_idx = options.index(current[col_name]) if current.get(col_name) in options else 0
            cat_values[col_name] = cols[(idx + 2) % 3].selectbox(
                col_name, options=options, index=default_idx
            )

        submitted = st.form_submit_button("Predict Churn")

    if submitted:
        payload = {
            "customer_id": customer_id.strip() or None,
            "SeniorCitizen": int(senior),
            "tenure": float(tenure),
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": float(total_charges),
            **cat_values,
        }
        st.session_state["customer_payload"] = payload
        st.session_state.pop("last_explanation", None)
        st.session_state.pop("last_pdf", None)
        try:
            pred = api_post("/predict", payload).json()
            st.session_state["last_prediction"] = pred
        except requests.RequestException as exc:
            st.error(f"Prediction request failed: {exc}")

    if "last_prediction" in st.session_state:
        pred = st.session_state["last_prediction"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Churn Probability", f"{pred['churn_probability']:.1%}")
        m2.metric("Uncertainty (± std)", f"±{pred['uncertainty_std']:.4f}")
        m3.metric("Uncertainty Level", pred["uncertainty_level"])
        m4.metric("Risk Band", pred["risk_band"])
        st.info(
            f"95% Credible Interval: [{pred['ci_low']:.1%}, {pred['ci_high']:.1%}] | "
            f"Predicted Churn: **{pred['predicted_churn']}** (threshold={pred['threshold']:.4f})"
        )

with tab_explain:
    st.subheader("Local Explanations (SHAP & LIME)")
    payload = st.session_state["customer_payload"]
    st.caption(f"Explaining customer: {payload.get('customer_id') or 'Current Form Input'}")

    col_btn1, col_btn2 = st.columns(2)
    if col_btn1.button("Generate SHAP & LIME Explanations"):
        try:
            with st.spinner("Computing SHAP and LIME explanations..."):
                exp = api_post("/explain", payload, timeout=120).json()
                st.session_state["last_explanation"] = exp
        except requests.RequestException as exc:
            st.error(f"Explain request failed: {exc}")

    if col_btn2.button("Prepare PDF Report"):
        try:
            with st.spinner("Building PDF report..."):
                pdf_resp = api_post("/report", payload, timeout=120)
                st.session_state["last_pdf"] = pdf_resp.content
        except requests.RequestException as exc:
            st.error(f"Report request failed: {exc}")

    if "last_pdf" in st.session_state:
        st.download_button(
            label="Download PDF Report",
            data=st.session_state["last_pdf"],
            file_name="churn_report.pdf",
            mime="application/pdf",
        )

    if "last_explanation" in st.session_state:
        exp = st.session_state["last_explanation"]
        st.write(
            f"Probability: **{exp['churn_probability']:.1%}** | "
            f"Uncertainty: **±{exp['uncertainty_std']:.4f} ({exp['uncertainty_level']})** | "
            f"Risk Band: **{exp['risk_band']}**"
        )
        ch1, ch2 = st.columns(2)
        with ch1:
            fig_shap = plot_contributions(exp["shap_top"], "Top SHAP Feature Contributions")
            st.pyplot(fig_shap)
            plt.close(fig_shap)
        with ch2:
            fig_lime = plot_contributions(exp["lime_top"], "Top LIME Feature Contributions")
            st.pyplot(fig_lime)
            plt.close(fig_lime)

with tab_global:
    st.subheader("Global SHAP Importance & Model Benchmark")
    try:
        metrics = api_get("/metrics")
        global_imp = api_get("/global-importance")["items"]

        rows = []
        for model_name, vals in metrics.items():
            rows.append(
                {
                    "Model": model_name,
                    "ROC-AUC": round(vals["roc_auc"], 4),
                    "PR-AUC": round(vals["pr_auc"], 4),
                    "Accuracy": round(vals["accuracy"], 4),
                    "Precision": round(vals["precision"], 4),
                    "Recall": round(vals["recall"], 4),
                    "F1": round(vals["f1"], 4),
                    "Threshold": round(vals["threshold"], 4),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        top15 = global_imp[:15][::-1]
        fig_g, ax_g = plt.subplots(figsize=(8, 5))
        ax_g.barh([d["feature"] for d in top15], [d["mean_abs_shap"] for d in top15], color="#2b6cb0")
        ax_g.set_xlabel("Mean |SHAP value|")
        ax_g.set_title("Top 15 Global Features")
        fig_g.tight_layout()
        st.pyplot(fig_g)
        plt.close(fig_g)
    except requests.RequestException as exc:
        st.error(f"Could not load global insights: {exc}")

with tab_history:
    st.subheader("Recent Predictions")
    try:
        items = api_get("/history", params={"limit": 20})["items"]
        if not items:
            st.info("No prediction history recorded yet.")
        else:
            summary = []
            for rec in items:
                inp = rec.get("inputs", {})
                out = rec.get("outputs", {})
                summary.append(
                    {
                        "timestamp_utc": rec.get("timestamp_utc"),
                        "customer_id": inp.get("customer_id"),
                        "tenure": inp.get("tenure"),
                        "MonthlyCharges": inp.get("MonthlyCharges"),
                        "Contract": inp.get("Contract"),
                        "churn_probability": out.get("churn_probability"),
                        "uncertainty_std": out.get("uncertainty_std"),
                        "uncertainty_level": out.get("uncertainty_level"),
                        "risk_band": out.get("risk_band"),
                        "predicted_churn": out.get("predicted_churn"),
                    }
                )
            st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)
    except requests.RequestException as exc:
        st.error(f"Could not load history: {exc}")
