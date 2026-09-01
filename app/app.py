import streamlit as st
import joblib
import pandas as pd
import shap
from pathlib import Path

# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="RiskLens",
    page_icon="🛡️",
    layout="wide"
)

# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "risklens_final_model.pkl"
DATA_PATH = BASE_DIR / "models" / "test_data.pkl"

# --------------------------------------------------
# Load model and data
# --------------------------------------------------

model = joblib.load(MODEL_PATH)
data = joblib.load(DATA_PATH)

X_test = data["X_test"]
y_test = data["y_test"]

# --------------------------------------------------
# Risk level function
# --------------------------------------------------

def get_risk_level(score):
    if score < 30:
        return "Low Risk"
    elif score < 70:
        return "Medium Risk"
    else:
        return "High Risk"


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:
    st.title("🛡️ RiskLens")
    st.write("Fraud Risk Intelligence")

    st.divider()

    st.write("### Model")
    st.write("Random Forest + SMOTE")

    st.write("### Explainability")
    st.write("SHAP")

    st.write("### Risk Scale")
    st.write("🟢 Low Risk: 0–29")
    st.write("🟠 Medium Risk: 30–69")
    st.write("🔴 High Risk: 70–100")


# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("🛡️ RiskLens")
st.subheader("Fraud Risk Intelligence System")

st.write(
    "Analyze transactions using a trained Random Forest "
    "fraud detection model."
)

st.divider()


# --------------------------------------------------
# Transaction selection
# --------------------------------------------------

st.header("Transaction Analysis")

transaction_number = st.number_input(
    "Enter Test Transaction Number",
    min_value=0,
    max_value=len(X_test) - 1,
    value=0,
    step=1
)


# --------------------------------------------------
# Analyze transaction
# --------------------------------------------------

if st.button("🔍 Analyze Transaction"):

    # --------------------------------------------------
    # Select transaction
    # --------------------------------------------------

    transaction = X_test.iloc[[transaction_number]]

    # --------------------------------------------------
    # Fraud probability
    # --------------------------------------------------

    probability = model.predict_proba(transaction)[0, 1]

    # Risk score
    risk_score = probability * 100

    # Risk level
    risk_level = get_risk_level(risk_score)

    # Actual class
    actual_class = y_test.iloc[transaction_number]

    st.divider()

    # --------------------------------------------------
    # Risk assessment
    # --------------------------------------------------

    st.header("Risk Assessment")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Risk Score",
            f"{risk_score:.2f}/100"
        )

    with col2:
        st.metric(
            "Fraud Probability",
            f"{probability * 100:.2f}%"
        )

    with col3:
        st.metric(
            "Actual Class",
            "Fraud" if actual_class == 1 else "Normal"
        )

    st.subheader(f"Risk Level: {risk_level}")

    # --------------------------------------------------
    # Risk progress bar
    # --------------------------------------------------

    st.progress(
        min(int(risk_score), 100),
        text=f"Fraud Risk Level: {risk_score:.2f}%"
    )

    # --------------------------------------------------
    # Risk message
    # --------------------------------------------------

    if risk_level == "High Risk":

        st.error(
            "🔴 HIGH RISK — Review this transaction."
        )

    elif risk_level == "Medium Risk":

        st.warning(
            "🟠 MEDIUM RISK — Additional verification recommended."
        )

    else:

        st.success(
            "🟢 LOW RISK — Transaction appears normal."
        )


    # --------------------------------------------------
    # SHAP explanation
    # --------------------------------------------------

    st.divider()

    st.subheader(
        "🔎 Why did RiskLens make this decision?"
    )

    explainer = shap.TreeExplainer(model)

    shap_result = explainer(transaction)

    # Get SHAP values for fraud class
    shap_values = shap_result.values[0, :, 1]

    explanation = pd.DataFrame({
        "Feature": transaction.columns,
        "SHAP Contribution": shap_values
    })

    explanation["Absolute Contribution"] = (
        explanation["SHAP Contribution"].abs()
    )

    explanation = explanation.sort_values(
        "Absolute Contribution",
        ascending=False
    )

    st.write(
        "Top model signals for this transaction:"
    )


    # --------------------------------------------------
    # Top 10 SHAP explanations
    # --------------------------------------------------

    top_explanation = explanation[
        ["Feature", "SHAP Contribution"]
    ].head(10).copy()

    top_explanation["Effect"] = top_explanation[
        "SHAP Contribution"
    ].apply(
        lambda x: (
            "🔴 Increased Fraud Risk"
            if x > 0
            else "🟢 Decreased Fraud Risk"
        )
    )

    st.dataframe(
        top_explanation,
        use_container_width=True,
        hide_index=True
    )


    # --------------------------------------------------
    # SHAP contribution chart
    # --------------------------------------------------

    st.write("SHAP Contribution by Feature")

    chart_data = top_explanation.set_index("Feature")[
        "SHAP Contribution"
    ]

    st.bar_chart(chart_data)


    # --------------------------------------------------
    # Transaction features
    # --------------------------------------------------

    st.divider()

    st.subheader("📊 Model Input Features")

    feature_table = transaction.T.copy()

    feature_table.columns = ["Value"]

    st.dataframe(
        feature_table,
        use_container_width=True,
        height=600
    )