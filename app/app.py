import streamlit as st
import joblib

st.set_page_config(
    page_title="Credit Risk Platform",
    page_icon="🏦",
    layout="wide"
)

model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")

st.title("🏦 Credit Risk & Loan Default Platform")
st.write("Model loaded successfylly")

page = st.sidebar.selectbox(
    "Select Page",
    ["Dashboard", "Prediction", "Model Information"]
)

if page == "Dashboard":
    st.header("📊 Risk Dashboard")
    st.write("Dashboard page will show business insights.")

elif page == "Prediction":
    st.header("🧠 Loan Default Prediction")
    
    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input("Income", min_value=0.0, value=50000.0)
        credit = st.number_input("Credit Amount", min_value=0.0, value=200000.0)
        annuity = st.number_input("Annuity", min_value=0.0, value=20000.0)

    with col2:
        employment = st.number_input("Emplyment Days", value=1000)
        age = st.number_input("Age (days)", value=12000)
        family = st.number_input("Family Members", value=2)
    
    if st.button("Predict Risk"):
        st.write("Prediction will appear here.")

else:
    st.header("ℹ️ Model Information")
    st.write("Model explanation and performance details will be shown here.")

