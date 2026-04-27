# 🏦 Credit Risk & Loan Default Intelligence Platform

## 📌 Project Overview

This project is an end-to-end machine learning application designed to predict the probability of loan default using real-world financial data.

The goal is to help financial institutions identify high-risk clients before approving loans.

---

## 🎯 Business Problem

Loan default is a major financial risk. Approving high-risk applicants can lead to significant losses.

This system predicts whether a client is likely to default and provides an easy-to-use interface for decision-making.

---

## 📊 Dataset

- Source: Home Credit Default Risk (Kaggle)
- Main file used: `application_train.csv`

---

## 🛠️ Project Workflow

### 1. Data Processing
- Removed columns with high missing values
- Filled missing values:
  - Numerical → median
  - Categorical → mode

### 2. Feature Engineering
- One-hot encoding for categorical variables
- Feature scaling using StandardScaler

### 3. Model Training
Models tested:
- Logistic Regression
- Random Forest

Final model:
- Balanced Random Forest

---

## 📈 Model Performance

- Improved recall for default class (TARGET = 1)
- Focus on identifying high-risk clients rather than maximizing accuracy

---

## 🧠 Key Insight

Detecting risky clients is more important than overall accuracy in financial systems.

---

## 📸 Application Screenshots

### Dashboard
![Dashboard](images/2.png)

### Prediction Page
![Prediction](images/1.png)

### Model Information
![Model Info](images/3.png)

The app includes:

### 📊 Dashboard
- Total clients
- Default rate
- Average income and credit
- Business insights

### 🧠 Prediction Page
- User inputs financial data
- Outputs:
  - Risk level (High / Low)
  - Default probability

### ℹ️ Model Information
- Model explanation
- Feature importance (simplified)
- Limitations

---

## ▶️ How to Run

```bash
git clone https://github.com/StojkoskiT/credit-risk-loan-default-platform.git
cd credit-risk-loan-default-platform

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt

streamlit run app/app.py

📁 Project Structure
credit-risk-loan-default-platform/
│
├── app/
├── data/
├── models/
├── notebooks/
├── src/
├── README.md
├── requirements.txt
└── .gitignore

🚀 Future Improvements
Use additional datasets (bureau, previous applications)
Add more features for prediction
Improve UI/UX
Deploy app online

💪 Skills Demonstrated
Data Cleaning & Preprocessing
Feature Engineering
Machine Learning
Model Evaluation
Streamlit Deployment
Git & Version Control
Business Interpretation

👤 Author
Trpo Stojkoski
https://github.com/StojkoskiT
https://www.linkedin.com/in/trpo-stojkoski/