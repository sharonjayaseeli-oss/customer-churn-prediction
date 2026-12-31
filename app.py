import joblib
import pandas as pd
import streamlit as st

# Load the trained Logistic Regression model and column list
model = joblib.load("churn_model.pkl")
model_columns = joblib.load("model_columns.pkl")

st.title("Customer Churn Prediction System")
st.write("Enter customer details below to predict the likelihood of churn.")

tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
monthly = st.number_input(
    "Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0
)
total = st.number_input(
    "Total Charges ($)", min_value=0.0, max_value=10000.0, value=840.0
)
contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

if st.button("Predict Churn"):
  input_df = pd.DataFrame(0, index=[0], columns=model_columns)
  input_df["tenure"] = tenure
  input_df["MonthlyCharges"] = monthly
  input_df["TotalCharges"] = total

  if contract == "One year" and "Contract_One year" in input_df.columns:
    input_df["Contract_One year"] = 1
  elif contract == "Two year" and "Contract_Two year" in input_df.columns:
    input_df["Contract_Two year"] = 1

  prob = model.predict_proba(input_df)[0][1]
  if prob >= 0.5:
    st.error(f"High Risk of Churn ({prob:.1%} probability)")
  else:
    st.success(f"Low Risk of Churn ({prob:.1%} probability)")