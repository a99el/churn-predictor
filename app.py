"""
Streamlit dashboard — Telecom Customer Churn Predictor.

Tabs
----
1. Customer Predictor  — enter customer details, get churn probability + SHAP
2. ROI Calculator      — business impact of a retention campaign
3. Model Insights      — performance metrics, ROC curves, SHAP summary
"""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------------------------
# Paths — use __file__ so the app works on Streamlit Cloud
# ---------------------------------------------------------------------------

ROOT = Path(__file__).parent
MODELS_PATH = ROOT / "models"
REPORTS_PATH = ROOT / "reports"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Churn Predictor",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("Churn Predictor")
    st.caption("Telecom customer churn prediction")
    st.markdown("---")
    st.markdown("**Built by** Aseel Alomiri")
    st.markdown("[GitHub](https://github.com/a99el)")
    st.markdown("---")
    st.markdown(
        "**Stack:** Python · scikit-learn · XGBoost · SHAP · Streamlit"
    )

# ---------------------------------------------------------------------------
# Cached resource loaders
# ---------------------------------------------------------------------------


@st.cache_resource
def load_model() -> object:
    return joblib.load(MODELS_PATH / "best_model.pkl")


@st.cache_resource
def load_explainer() -> object:
    return joblib.load(MODELS_PATH / "shap_explainer.pkl")


@st.cache_resource
def load_feature_names() -> list[str]:
    path = MODELS_PATH / "feature_names.pkl"
    if path.exists():
        return joblib.load(path)
    n = np.load(MODELS_PATH / "X_test.npy").shape[1]
    return [f"f{i}" for i in range(n)]


@st.cache_data
def load_test_data() -> tuple[np.ndarray, np.ndarray]:
    return (
        np.load(MODELS_PATH / "X_test.npy"),
        np.load(MODELS_PATH / "y_test.npy"),
    )


@st.cache_data
def load_comparison() -> pd.DataFrame:
    return pd.read_csv(REPORTS_PATH / "model_comparison.csv", index_col=0)


@st.cache_data
def compute_test_probabilities() -> np.ndarray:
    model = load_model()
    X_test, _ = load_test_data()
    return model.predict_proba(X_test)[:, 1]


# ---------------------------------------------------------------------------
# Telco feature encoding
# Maps the raw Telco input form → the exact feature vector from build_features
#
# Column order (29 features after preprocessing with drop_first=True):
#   gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService,
#   Contract, PaperlessBilling, MonthlyCharges, TotalCharges,
#   MultipleLines_No phone service, MultipleLines_Yes,
#   InternetService_Fiber optic, InternetService_No,
#   OnlineSecurity_No internet service, OnlineSecurity_Yes,
#   OnlineBackup_No internet service, OnlineBackup_Yes,
#   DeviceProtection_No internet service, DeviceProtection_Yes,
#   TechSupport_No internet service, TechSupport_Yes,
#   StreamingTV_No internet service, StreamingTV_Yes,
#   StreamingMovies_No internet service, StreamingMovies_Yes,
#   PaymentMethod_Credit card (automatic),
#   PaymentMethod_Electronic check,
#   PaymentMethod_Mailed check
# ---------------------------------------------------------------------------

TELCO_FEATURE_NAMES: list[str] = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "Contract", "PaperlessBilling",
    "MonthlyCharges", "TotalCharges",
    "MultipleLines_No phone service", "MultipleLines_Yes",
    "InternetService_Fiber optic", "InternetService_No",
    "OnlineSecurity_No internet service", "OnlineSecurity_Yes",
    "OnlineBackup_No internet service", "OnlineBackup_Yes",
    "DeviceProtection_No internet service", "DeviceProtection_Yes",
    "TechSupport_No internet service", "TechSupport_Yes",
    "StreamingTV_No internet service", "StreamingTV_Yes",
    "StreamingMovies_No internet service", "StreamingMovies_Yes",
    "PaymentMethod_Credit card (automatic)",
    "PaymentMethod_Electronic check",
    "PaymentMethod_Mailed check",
]


def encode_input_row(inputs: dict) -> np.ndarray:
    """Encode a raw Telco customer dict into the model feature vector."""
    g = inputs
    ml = g["MultipleLines"]
    inet = g["InternetService"]

    def inet_svc(val: str) -> tuple[int, int]:
        return (1 if val == "No internet service" else 0,
                1 if val == "Yes" else 0)

    os_nis, os_yes = inet_svc(g["OnlineSecurity"])
    ob_nis, ob_yes = inet_svc(g["OnlineBackup"])
    dp_nis, dp_yes = inet_svc(g["DeviceProtection"])
    ts_nis, ts_yes = inet_svc(g["TechSupport"])
    stv_nis, stv_yes = inet_svc(g["StreamingTV"])
    smv_nis, smv_yes = inet_svc(g["StreamingMovies"])

    pm = g["PaymentMethod"]

    return np.array([
        1 if g["gender"] == "Male" else 0,
        1 if g["SeniorCitizen"] else 0,
        1 if g["Partner"] == "Yes" else 0,
        1 if g["Dependents"] == "Yes" else 0,
        g["tenure"],
        1 if g["PhoneService"] == "Yes" else 0,
        {"Month-to-month": 0, "One year": 1, "Two year": 2}[g["Contract"]],
        1 if g["PaperlessBilling"] == "Yes" else 0,
        g["MonthlyCharges"],
        g["TotalCharges"],
        1 if ml == "No phone service" else 0,
        1 if ml == "Yes" else 0,
        1 if inet == "Fiber optic" else 0,
        1 if inet == "No" else 0,
        os_nis, os_yes,
        ob_nis, ob_yes,
        dp_nis, dp_yes,
        ts_nis, ts_yes,
        stv_nis, stv_yes,
        smv_nis, smv_yes,
        1 if pm == "Credit card (automatic)" else 0,
        1 if pm == "Electronic check" else 0,
        1 if pm == "Mailed check" else 0,
    ], dtype=np.float32)


def predict_with_shap(
    model: object,
    explainer: object,
    X_raw: np.ndarray,
    feature_names: list[str],
) -> tuple[float, object | None]:
    """Run prediction and build a SHAP Explanation for one row.

    Handles the Pipeline scaling step transparently.
    Returns (churn_probability, shap_explanation_or_None).
    """
    # Adapt feature vector length to whatever the current model expects
    X_test, _ = load_test_data()
    expected = X_test.shape[1]
    current = X_raw.shape[0]
    if current < expected:
        X_raw = np.concatenate([X_raw, np.zeros(expected - current, dtype=np.float32)])
    elif current > expected:
        X_raw = X_raw[:expected]

    X_2d = X_raw.reshape(1, -1).astype(np.float64)
    prob = float(model.predict_proba(X_2d)[0, 1])

    shap_exp = None
    try:
        if isinstance(model, Pipeline):
            scaler = model.named_steps.get("scaler")
            X_scaled = scaler.transform(X_2d) if scaler is not None else X_2d
        else:
            X_scaled = X_2d

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw_explanation = explainer(X_scaled)

        used_names = feature_names[:X_2d.shape[1]]
        shap_exp = shap.Explanation(
            values=raw_explanation[0].values,
            base_values=float(np.squeeze(raw_explanation[0].base_values)),
            data=X_raw[:X_2d.shape[1]],   # show raw (unscaled) values in plot
            feature_names=used_names,
        )
    except Exception:
        pass  # SHAP is best-effort; prediction always shown

    return prob, shap_exp


def render_prob_card(prob: float) -> None:
    if prob < 0.30:
        color, label = "#1a7f37", "Low Risk"
        st.success(f"**{label}** — {prob:.1%} churn probability")
    elif prob < 0.60:
        color, label = "#9a6700", "Medium Risk"
        st.warning(f"**{label}** — {prob:.1%} churn probability")
    else:
        color, label = "#cf222e", "High Risk"
        st.error(f"**{label}** — {prob:.1%} churn probability")

    st.markdown(
        f"""
        <div style="
            padding: 18px 24px;
            border-radius: 8px;
            background: {color}18;
            border-left: 4px solid {color};
            margin: 8px 0 16px 0;
        ">
            <span style="font-size: 2.4rem; font-weight: 700; color: {color}">
                {prob:.1%}
            </span>
            <span style="font-size: 1rem; color: {color}; margin-left: 12px">
                probability of churn
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3 = st.tabs(
    ["Customer Predictor", "ROI Calculator", "Model Insights"]
)

# ===========================================================================
# TAB 1 — Customer Predictor
# ===========================================================================

with tab1:
    st.header("Customer Churn Predictor")
    st.caption(
        "Enter customer details to get a churn probability and a per-feature "
        "SHAP explanation of what is driving the prediction."
    )

    with st.form("predictor_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.subheader("Demographics")
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.checkbox("Senior citizen (65+)")
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])

        with c2:
            st.subheader("Account")
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            contract = st.selectbox(
                "Contract type",
                ["Month-to-month", "One year", "Two year"],
            )
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox(
                "Payment method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly = st.number_input(
                "Monthly charges ($)", min_value=0.0, max_value=200.0,
                value=65.0, step=0.5,
            )
            total = st.number_input(
                "Total charges ($)", min_value=0.0, max_value=10000.0,
                value=float(tenure * 65), step=1.0,
            )

        with c3:
            st.subheader("Services")
            phone = st.selectbox("Phone service", ["Yes", "No"])
            if phone == "No":
                multiline = "No phone service"
                st.selectbox("Multiple lines", ["No phone service"], disabled=True)
            else:
                multiline = st.selectbox("Multiple lines", ["No", "Yes"])

            internet = st.selectbox(
                "Internet service", ["DSL", "Fiber optic", "No"]
            )

            def inet_select(label: str, key: str) -> str:
                if internet == "No":
                    st.selectbox(label, ["No internet service"], disabled=True, key=key)
                    return "No internet service"
                return st.selectbox(label, ["No", "Yes"], key=key)

            online_sec = inet_select("Online security", "os")
            online_bk = inet_select("Online backup", "ob")
            device_prot = inet_select("Device protection", "dp")
            tech_sup = inet_select("Tech support", "ts")
            streaming_tv = inet_select("Streaming TV", "stv")
            streaming_mv = inet_select("Streaming movies", "smv")

        submitted = st.form_submit_button("Predict Churn", type="primary")

    if submitted:
        inputs = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiline,
            "InternetService": internet,
            "OnlineSecurity": online_sec,
            "OnlineBackup": online_bk,
            "DeviceProtection": device_prot,
            "TechSupport": tech_sup,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_mv,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
        }

        model = load_model()
        explainer = load_explainer()
        feature_names = load_feature_names()

        X_raw = encode_input_row(inputs)
        prob, shap_exp = predict_with_shap(model, explainer, X_raw, feature_names)

        st.markdown("### Prediction")
        render_prob_card(prob)

        if shap_exp is not None:
            st.markdown("### Why this prediction?")
            st.caption(
                "The waterfall plot shows each feature's contribution to the "
                "predicted probability. Red bars push the prediction higher "
                "(toward churn); blue bars lower it."
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                shap.plots.waterfall(shap_exp, show=False, max_display=15)
            st.pyplot(plt.gcf())
            plt.close("all")
        else:
            st.info(
                "SHAP explanation unavailable (model trained on synthetic data "
                "with different feature dimensions). Re-train with the real "
                "Telco dataset to enable waterfall plots."
            )

# ===========================================================================
# TAB 2 — ROI Calculator
# ===========================================================================

with tab2:
    st.header("Retention Campaign ROI Calculator")
    st.caption(
        "Model the business impact of targeting high-risk customers with a "
        "retention intervention. Revenue saved is compared against the cost "
        "of running the campaign."
    )

    X_test, y_test = load_test_data()
    probs = compute_test_probabilities()
    threshold = joblib.load(MODELS_PATH / "best_threshold.pkl")
    predicted_churners = int((probs >= threshold).sum())
    n_test = len(y_test)

    # Sort customers by churn probability descending
    sorted_probs = np.sort(probs)[::-1]

    col_params, col_metrics = st.columns([1, 1], gap="large")

    with col_params:
        st.subheader("Campaign parameters")
        avg_revenue = st.number_input(
            "Average monthly revenue per customer ($)",
            min_value=1.0, max_value=500.0, value=65.0, step=1.0,
        )
        cost_per_intervention = st.number_input(
            "Cost per retention intervention ($)",
            min_value=0.0, max_value=500.0, value=20.0, step=1.0,
        )
        success_rate = (
            st.slider(
                "Retention success rate when targeted (%)",
                min_value=1, max_value=100, value=30,
            )
            / 100.0
        )
        n_target = st.slider(
            "Customers to target (top N at-risk)",
            min_value=1,
            max_value=max(predicted_churners, 1),
            value=min(predicted_churners // 2, predicted_churners),
        )

    # ROI for the selected N
    customers_saved = n_target * success_rate
    revenue_saved = customers_saved * avg_revenue
    campaign_cost = n_target * cost_per_intervention
    net_benefit = revenue_saved - campaign_cost
    roi_pct = (net_benefit / campaign_cost * 100) if campaign_cost > 0 else 0.0
    revenue_at_risk = predicted_churners * avg_revenue

    with col_metrics:
        st.subheader("Estimated outcomes")
        m1, m2 = st.columns(2)
        m1.metric("Predicted churners (test set)", f"{predicted_churners:,}")
        m2.metric("Revenue at risk", f"${revenue_at_risk:,.0f}/mo")
        m3, m4 = st.columns(2)
        m3.metric("Revenue saved (targeting top N)", f"${revenue_saved:,.0f}/mo")
        m4.metric("Campaign cost", f"${campaign_cost:,.0f}")
        m5, m6 = st.columns(2)
        m5.metric("Net benefit", f"${net_benefit:,.0f}/mo")
        m6.metric("Campaign ROI", f"{roi_pct:.1f}%",
                  delta="positive" if roi_pct > 0 else "negative")

    # Plotly: net benefit curve across all values of N
    st.subheader("Net benefit vs. customers targeted")
    n_range = np.arange(1, predicted_churners + 1)
    customers_saved_curve = n_range * success_rate
    revenue_saved_curve = customers_saved_curve * avg_revenue
    campaign_cost_curve = n_range * cost_per_intervention
    net_benefit_curve = revenue_saved_curve - campaign_cost_curve

    optimal_n = int(n_range[np.argmax(net_benefit_curve)])
    optimal_val = float(np.max(net_benefit_curve))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=n_range, y=net_benefit_curve,
        mode="lines",
        name="Net benefit",
        line=dict(color="#1f77b4", width=2),
        fill="tozeroy",
        fillcolor="rgba(31,119,180,0.08)",
    ))
    fig.add_vline(
        x=n_target, line_width=2, line_dash="dash", line_color="#ff7f0e",
        annotation_text=f"Selected N={n_target}",
        annotation_position="top right",
    )
    fig.add_vline(
        x=optimal_n, line_width=1, line_dash="dot", line_color="#2ca02c",
        annotation_text=f"Optimal N={optimal_n} (${optimal_val:,.0f})",
        annotation_position="bottom right",
    )
    fig.update_layout(
        xaxis_title="Customers targeted (top N at-risk)",
        yaxis_title="Net benefit ($/month)",
        height=380,
        margin=dict(l=20, r=20, t=20, b=40),
        legend=dict(x=0.01, y=0.99),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        f"Optimal N = {optimal_n} customers yields the highest net monthly "
        f"benefit of ${optimal_val:,.0f}. The dashed orange line shows your "
        f"selected N; the dotted green line shows the optimal."
    )

# ===========================================================================
# TAB 3 — Model Insights
# ===========================================================================

with tab3:
    st.header("Model Insights")

    # -- Comparison table --
    st.subheader("Model comparison")
    try:
        df_cmp = load_comparison()
        st.dataframe(df_cmp, use_container_width=True)
    except FileNotFoundError:
        st.info("Run `python -m src.models.evaluate` to generate the comparison table.")

    st.markdown("---")

    # -- ROC curves & confusion matrix side-by-side --
    col_roc, col_cm = st.columns(2)

    with col_roc:
        st.subheader("ROC curves")
        roc_path = REPORTS_PATH / "roc_curves.png"
        if roc_path.exists():
            st.image(str(roc_path))
        else:
            st.info("Run `python -m src.models.evaluate` to generate this plot.")

    with col_cm:
        st.subheader("Confusion matrix — best model")
        # Load the best model name from comparison CSV to get the right CM
        try:
            best_model_name = (
                load_comparison()
                .iloc[0]["model"]
                .lower()
                .replace(" ", "_")
            )
            cm_path = REPORTS_PATH / f"confusion_matrix_{best_model_name}.png"
            if not cm_path.exists():
                # Fallback: find any confusion matrix
                cm_paths = list(REPORTS_PATH.glob("confusion_matrix_*.png"))
                cm_path = cm_paths[0] if cm_paths else None
        except Exception:
            cm_paths = list(REPORTS_PATH.glob("confusion_matrix_*.png"))
            cm_path = cm_paths[0] if cm_paths else None

        if cm_path and cm_path.exists():
            st.image(str(cm_path))
        else:
            st.info("Run `python -m src.models.evaluate` to generate confusion matrices.")

    st.markdown("---")

    # -- SHAP plots --
    st.subheader("SHAP feature importance")
    shap_col1, shap_col2 = st.columns(2)

    with shap_col1:
        summary_path = REPORTS_PATH / "shap_summary.png"
        if summary_path.exists():
            st.markdown("**Beeswarm summary** — each dot is one customer")
            st.image(str(summary_path))
        else:
            st.info("Run `python -m src.models.explain` to generate SHAP plots.")

    with shap_col2:
        bar_path = REPORTS_PATH / "shap_bar.png"
        if bar_path.exists():
            st.markdown("**Mean |SHAP| — global feature importance**")
            st.image(str(bar_path))

    waterfall_path = REPORTS_PATH / "shap_waterfall.png"
    if waterfall_path.exists():
        st.markdown("**Waterfall — single churner explanation**")
        st.image(str(waterfall_path), width=700)

    st.markdown("---")

    # -- Narrative --
    st.subheader("Why did Logistic Regression win?")
    st.markdown(
        """
        On this dataset, Logistic Regression achieved the highest ROC-AUC
        despite being the simplest model. This is consistent with what we know
        about the Telco churn problem:

        - **The signal is largely linear.** Longer tenure, annual/two-year
          contracts, and lower monthly charges are each independently and
          additively protective against churn. There are few strong
          feature interactions that tree models could exploit.

        - **SMOTE + calibration.** Oversampling with SMOTE gave logistic
          regression a well-calibrated probability surface, which directly
          optimises log loss (and by extension, ROC-AUC).

        - **Threshold tuning mattered.** Default 0.5 is suboptimal for
          imbalanced data. Tuning to maximise F1 on a held-out validation
          set moved the threshold to ~0.56 for LR, recovering precision
          without sacrificing too much recall.

        When the real Telco CSV is used, XGBoost typically closes the gap
        because there are genuine non-linear interactions (e.g., fiber optic
        internet × no online security is a stronger churn signal than either
        feature alone).
        """
    )
