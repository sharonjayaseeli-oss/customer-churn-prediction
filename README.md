# Customer Churn Prediction System

A machine learning web application built with **Python**, **scikit-learn**, and **Streamlit** to predict whether a telecom customer is at risk of churning.

## Overview
- **Dataset:** Telco Customer Churn (7,043 rows, 21 columns; 7,032 rows after cleaning missing `TotalCharges`)
- **Models Compared:** Logistic Regression vs. Random Forest Classifier (80/20 stratified train-test split)
- **Best Model:** Logistic Regression (saved as `churn_model.pkl` with feature columns in `model_columns.pkl`)

## Model Performance (Class `1` = Churned)

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **80.3%** | **0.65** | **0.57** | **0.61** |
| Random Forest | 79.0% | 0.63 | 0.52 | 0.57 |

## Project Files
- `customer_churn_analysis.ipynb` — Google Colab notebook containing data preprocessing, model training, evaluation, and model export
- `app.py` — Interactive Streamlit web application
- `churn_model.pkl` — Trained Logistic Regression model
- `model_columns.pkl` — Ordered feature columns expected by the model
- `requirements.txt` — Python dependencies

## How to Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch the app:
   ```bash
   python -m streamlit run app.py
   ```
3. Open `http://localhost:8501` in your browser, enter customer details (`Tenure`, `Monthly Charges`, `Total Charges`, and `Contract Type`), and click **Predict Churn**.
