# 🏦 Credit Risk & Loan Default Prediction Platform

An end-to-end machine learning application designed to **predict loan default risk** and support data-driven decision-making in financial services.

---

## 🎯 Problem

Financial institutions need to assess whether a client is likely to default on a loan.  
Incorrect decisions can lead to significant financial loss.

This project builds a machine learning system to:
- Predict default risk
- Identify high-risk clients
- Support better lending decisions

---

## 📊 Dataset

- Source: Home Credit Default Risk (Kaggle)
- File used: `application_train.csv`
- Size: ~300,000 rows
- Features: 200+ variables
- Challenge: **Highly imbalanced target (few defaults)**

---

## 🛠️ Project Workflow

### 1. Data Processing
- Removed columns with high missing values (>40–50%)
- Handled missing data:
  - Numerical → median
  - Categorical → mode

### 2. Feature Engineering
- One-hot encoding (`pd.get_dummies`)
- Reduced multicollinearity (drop_first=True)
- Converted categorical variables into numerical format

### 3. Modeling Strategy

Tested multiple models:
- Logistic Regression (baseline)
- Random Forest (high accuracy, poor recall ❌)
- ✅ **Balanced Random Forest (final model)**

---

## 📈 Model Performance

| Metric        | Score |
|--------------|------|
| Recall       | ~0.62 |
| ROC-AUC      | ~0.73 |
| Accuracy     | ~0.72 |

### 🔍 Key Insight

Accuracy was misleading due to class imbalance.  
The final model prioritizes **recall**, ensuring better detection of high-risk clients.

---

## 💻 Streamlit Application

The project includes an interactive web app built with Streamlit.

### Features:

#### 📊 Dashboard
- Default rate overview
- Income vs default analysis
- Credit distribution insights

#### 🔍 Prediction Tool
Users input:
- Income
- Credit amount
- Age
- Employment days
- Family size

Outputs:
- Risk classification (Low / High)
- Default probability %

#### 📘 Model Information Page
- Model explanation
- Feature overview
- Limitations and assumptions

---

## 🧠 Business Value

- Helps detect risky clients earlier  
- Supports smarter lending decisions  
- Demonstrates real-world ML trade-offs (recall vs accuracy)  

---

## ⚠️ Limitations

- UI uses fewer features than full model  
- Simplified inputs vs real-world production system  
- Further tuning could improve performance  

---

## 🛠️ Tech Stack

- Python (Pandas, NumPy, Scikit-learn)
- Machine Learning (Classification)
- Streamlit (Deployment)
- Matplotlib, Seaborn (Visualization)
- Git & GitHub

---

## 🚀 How to Run

```bash
git clone https://github.com/StojkoskiT/credit-risk-loan-default-platform.git
cd credit-risk-loan-default-platform
pip install -r requirements.txt
streamlit run app/app.py
```

## 📸 Application Screenshots

### Dashboard
![Dashboard](images/2.PNG)

### Prediction Page
![Prediction](images/1.PNG)

### Model Information
![Model Info](images/3.PNG)

👤 Author
Trpo Stojkoski
email: stojkoski.trpo@gmail.com
https://www.linkedin.com/in/trpo-stojkoski/
