import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="Credit Risk Platform",
    page_icon="🏦",
    layout="wide"
)

model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")
df = pd.read_csv("data/raw/application_train.csv")

st.title("🏦 Credit Risk & Loan Default Platform")

page = st.sidebar.selectbox(
    "Select Page",
    ["Dashboard", "Prediction", "Model Information"]
)

if page == "Dashboard":
    st.header("📊 Risk Dashboard")
    
    total_clients = len(df)
    default_rate = df["TARGET"].mean()
    avg_income = df["AMT_INCOME_TOTAL"].mean()
    avg_credit = df["AMT_CREDIT"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Clients", f"{total_clients}")
    col2.metric("Default Rate", f"{default_rate:.2%}")
    col3.metric("Avg Income", f"{avg_income:,.0f}")
    col4.metric("Avg Credit", f"{avg_credit:,.0f}")

    st.subheader("Default Distribution")
    st.bar_chart(df["TARGET"].value_counts())
    
    st.subheader("Average Income by Default Status")
    income_by_default = df.groupby("TARGET")["AMT_INCOME_TOTAL"].mean()
    st.bar_chart(income_by_default)    

    st.subheader("Average Credit Amount by Default Status")
    credit_by_default = df.groupby("TARGET")["AMT_CREDIT"].mean()
    st.bar_chart(credit_by_default)

    st.subheader("📊 Business Insight")

    st.write("Clients who default (TARGET = 1) tend to have:")

    st.markdown("""
    - Lower average income  
    - Higher credit burden  
    - Greater financial risk  
    """)

    st.write("This highlights the importance of evaluating both income and loan size when assessing credit risk.")


elif page == "Prediction":
    st.header("Loan Default Prediction")
    
    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input("Income", min_value=0.0, value=50000.0)
        credit = st.number_input("Credit Amount", min_value=0.0, value=200000.0)
        annuity = st.number_input("Annuity", min_value=0.0, value=20000.0)

    with col2:
        employment_years = st.number_input("Employment (years)", value=5)
        age_years = st.number_input("Age (years)", value=30)
        family = st.number_input("Family Members", value=2)
    
    if st.button("Predict Risk"):
        input_data = pd.DataFrame(0, index=[0], columns=feature_columns)

        input_data["AMT_INCOME_TOTAL"] = income
        input_data["AMT_CREDIT"] = credit
        input_data["AMT_ANNUITY"] = annuity 
        input_data["DAYS_EMPLOYED"] = employment_years * 365
        input_data["DAYS_BIRTH"] = -age_years * 365 
        input_data["CNT_FAM_MEMBERS"] = family
        
        input_data = input_data.astype(float)

        input_scaled = scaler.transform(input_data)

        probability = model.predict_proba(input_scaled)[0][1]
        prediction = 1 if probability > 0.6 else 0
        
        if prediction == 1:
            st.error(f"⚠️ High Risk of Default ({probability:.2%})")
        else:
            st.success(f"✅ Low Risk ({probability:.2%})")
        
        st.caption("⚠️ Prediction is based on limited input features. Full model uses many more variables.")
        st.write("###  Key Factors (simplified)")
        st.write("- Income level")
        st.write("- Credit amount")
        st.write("- Employment stability")
        st.write("- Age")

else:
    st.header("Model Information")

    st.subheader("Model Used")
    st.write("Balanced Random Forest Classifier")

    st.subheader("Problem Type")
    st.write("Binary Classification — Predict whether a client will default on a loan.")

    st.subheader("Target Variable")
    st.write("""
- 0 → Client repaid loan (Low Risk)  
- 1 → Client defaulted (High Risk)
""")

    st.subheader("Key Features Used")
    st.write("""
- Income (AMT_INCOME_TOTAL)  
- Credit Amount (AMT_CREDIT)  
- Annuity (AMT_ANNUITY)  
- Employment Duration  
- Age  
- Family Members  
""")

    st.subheader("📈 Model Strategy")
    st.write("""
The model uses class balancing to handle imbalanced data.

It prioritizes detecting high-risk clients (defaults), even if it reduces overall accuracy.
""")

    st.subheader("⚠️ Limitations")
    st.write("""
- The app uses a simplified input form  
- The full model uses many more features  
- Predictions may vary due to limited input variables  
""")
