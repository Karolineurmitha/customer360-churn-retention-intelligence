
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.joblib"

CHURN_THRESHOLD = 0.40

st.set_page_config(
    page_title="Customer360 | Churn Intelligence",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# LOAD MACHINE LEARNING MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run python src/train_model.py first."
        )

    return joblib.load(MODEL_PATH)


# --------------------------------------------------
# DASHBOARD HEADER
# --------------------------------------------------

st.title("Customer360")
st.subheader("Churn Retention Intelligence")

st.write(
    "An interactive customer analytics and churn prediction "
    "platform powered by Machine Learning."
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Customer360")
st.sidebar.write("Churn Prediction System")

st.sidebar.info(
    "Enter customer information to estimate "
    "the probability of customer churn."
)

st.sidebar.metric(
    "Churn Decision Threshold",
    f"{CHURN_THRESHOLD * 100:.0f}%"
)


# --------------------------------------------------
# CUSTOMER INPUT FORM
# --------------------------------------------------

st.header("Customer Information")

st.write("Complete the form to predict customer churn.")

with st.form("customer_prediction_form"):

    st.subheader("1. Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])

    with col2:
        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    with col3:
        partner = st.selectbox("Partner", ["Yes", "No"])

    col1, col2, col3 = st.columns(3)

    with col1:
        dependents = st.selectbox("Dependents", ["Yes", "No"])

    with col2:
        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )

    with col3:
        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

    st.divider()

    st.subheader("2. Internet and Additional Services")

    col1, col2 = st.columns(2)

    with col1:
        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

    with col2:
        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    st.divider()

    st.subheader("3. Contract and Billing Information")

    col1, col2 = st.columns(2)

    with col1:
        contract = st.selectbox(
            "Contract Type",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

    with col2:
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=200.0,
            value=70.0,
            step=1.0
        )

    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        max_value=20000.0,
        value=840.0,
        step=10.0
    )

    st.divider()

    submit = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if submit:

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    customer_df = pd.DataFrame([customer_data])

    try:

        model = load_model()

        probability = model.predict_proba(customer_df)[0][1]

        # Apply the selected decision threshold
        prediction = int(probability >= CHURN_THRESHOLD)

        st.divider()

        st.header("Churn Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:
            if prediction == 1:
                st.error("Customer is likely to CHURN")
            else:
                st.success("Customer is likely to STAY")

        st.write("Churn Probability")
        st.progress(float(probability))

        st.caption(
            f"Decision threshold: {CHURN_THRESHOLD * 100:.0f}%"
        )

        st.subheader("Retention Recommendation")

        if probability >= CHURN_THRESHOLD:

            st.warning(
                "This customer may be at risk of leaving. "
                "Consider reviewing pricing, contract options, "
                "customer satisfaction and service quality."
            )

        else:

            st.success(
                "This customer is currently classified as lower risk. "
                "Continue monitoring engagement and satisfaction."
            )

        st.caption(
            "The prediction is an estimate generated by a machine "
            "learning model, not a guarantee of future behaviour."
        )

    except Exception as error:

        st.error(f"Prediction error: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Customer360 | Churn Retention Intelligence | "
    "Python • Pandas • Scikit-learn • Streamlit"
)
