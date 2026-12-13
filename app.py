import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Telco Customer Churn Predictor", page_icon="📡", layout="wide")

MODEL_PATH = Path(__file__).parent / "churn_model.joblib"

@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "churn_model.joblib was not found. Run Telco_Churn_Prediction.ipynb first "
            "or place the supplied model artifact in the same folder as app.py."
        )
    return joblib.load(MODEL_PATH)

st.title("📡 Telco Customer Churn Prediction")
st.write("Enter a customer's service and account details to estimate their likelihood of churn.")
st.caption("Academic capstone demonstration. Predictions are decision-support estimates, not guarantees.")

try:
    artifact = load_artifact()
    model = artifact["model"]
    model_name = artifact.get("model_name", "Selected classifier")
except Exception as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.header("Customer profile")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    partner = st.selectbox("Has partner?", ["Yes", "No"])
    dependents = st.selectbox("Has dependents?", ["Yes", "No"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)

st.subheader("Services")
c1, c2, c3 = st.columns(3)
with c1:
    phone = st.selectbox("Phone service", ["Yes", "No"])
    multiple = st.selectbox("Multiple lines", ["No phone service", "No", "Yes"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    security = st.selectbox("Online security", ["No internet service", "No", "Yes"])
with c2:
    backup = st.selectbox("Online backup", ["No internet service", "No", "Yes"])
    protection = st.selectbox("Device protection", ["No internet service", "No", "Yes"])
    support = st.selectbox("Tech support", ["No internet service", "No", "Yes"])
    tv = st.selectbox("Streaming TV", ["No internet service", "No", "Yes"])
with c3:
    movies = st.selectbox("Streaming movies", ["No internet service", "No", "Yes"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    payment = st.selectbox("Payment method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])

st.subheader("Billing")
b1, b2 = st.columns(2)
with b1:
    monthly = st.number_input("Monthly charges ($)", min_value=0.0, max_value=2000.0, value=70.0, step=1.0)
with b2:
    total = st.number_input("Total charges ($)", min_value=0.0, max_value=100000.0, value=float(monthly * tenure), step=10.0)

customer = pd.DataFrame([{
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": multiple,
    "InternetService": internet,
    "OnlineSecurity": security,
    "OnlineBackup": backup,
    "DeviceProtection": protection,
    "TechSupport": support,
    "StreamingTV": tv,
    "StreamingMovies": movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly,
    "TotalCharges": total
}])

if st.button("Predict churn risk", type="primary", use_container_width=True):
    try:
        # Align input columns with the training feature schema.
        customer = customer[artifact["feature_columns"]]
        probability = float(model.predict_proba(customer)[0, 1])
        prediction = int(probability >= 0.5)
        left, right = st.columns(2)
        with left:
            st.metric("Estimated churn probability", f"{probability:.1%}")
            st.progress(min(max(probability, 0.0), 1.0))
        with right:
            if prediction:
                st.error("Prediction: Likely to churn")
            else:
                st.success("Prediction: Not likely to churn")
        st.info(
            "Interpretation: the probability is the model's estimated score for this input. "
            "The displayed class uses a 0.50 threshold; an organisation should tune this "
            "threshold using validation data and its retention costs."
        )
        st.caption(f"Model loaded: {model_name}")
    except Exception as exc:
        st.exception(exc)

with st.expander("About this project"):
    st.write(
        "This application is part of the Telco Customer Churn Prediction capstone. "
        "The model was trained using a pipeline that handles missing values, scales "
        "numeric fields and one-hot encodes categorical fields."
    )
