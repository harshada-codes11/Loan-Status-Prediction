# 🏦 Loan Status Prediction using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM-orange?style=flat-square&logo=scikit-learn)](https://scikit-learn.org/)
[![Algorithm](https://img.shields.io/badge/Algorithm-SVM-purple?style=flat-square)](/)
[![Accuracy](https://img.shields.io/badge/Accuracy-83.3%25-brightgreen?style=flat-square)](/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)](LICENSE)


An end-to-end machine learning system that predicts whether a loan application should be **Approved (Y)** or **Rejected (N)** using a **Support Vector Machine (SVM)** classifier trained on historical applicant data. Achieves **83.3% accuracy** on unseen test data.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [How It Works](#-how-it-works)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Prediction System](#-prediction-system)
- [Key Insights](#-key-insights)
- [Technologies Used](#-technologies-used)
- [Future Improvements](#-future-improvements)

---

## 🔍 Overview

Banks process thousands of loan applications daily. Manual review by loan officers is slow, inconsistent, and prone to bias. This project builds an automated ML classifier that:

- Evaluates an applicant's **demographic, employment, and financial profile**
- Predicts loan approval/rejection **instantly**
- Achieves **83.3% accuracy** — higher than many simple heuristics
- Identifies **credit history** as the single most important factor

---

## 📊 Dataset

**Loan Prediction Dataset** (from Kaggle / Analytics Vidhya)

| Property | Value |
|---|---|
| **Total Records** | 614 applicants |
| **Features** | 11 input features (after removing Loan_ID) |
| **Target** | Loan_Status — Y (Approved) / N (Rejected) |
| **Approved (Y)** | 422 (68.7%) |
| **Rejected (N)** | 192 (31.3%) |
| **After Cleaning** | 480 records (NaN rows dropped) |
| **Missing Values** | Yes — Credit_History (50), Self_Employed (32), etc. |

### Feature Summary

| Feature | Type | Values | Notes |
|---|---|---|---|
| Gender | Categorical | Male / Female | Encoded: Male=1, Female=0 |
| Married | Categorical | Yes / No | Encoded: Yes=1, No=0 |
| Dependents | Ordinal | 0 / 1 / 2 / 3+ | 3+ replaced with 4 |
| Education | Categorical | Graduate / Not Graduate | Encoded: 1 / 0 |
| Self_Employed | Categorical | Yes / No | Encoded: Yes=1, No=0 |
| ApplicantIncome | Numerical | ₹150 – ₹81,000 | Monthly income |
| CoapplicantIncome | Numerical | ₹0 – ₹41,667 | Co-applicant monthly income |
| LoanAmount | Numerical | ₹9K – ₹700K | Requested loan (thousands) |
| Loan_Amount_Term | Numerical | 12 – 480 months | Repayment duration |
| Credit_History | Binary | 1.0 (Good) / 0.0 (Bad) | **Most important feature** |
| Property_Area | Categorical | Rural / Semiurban / Urban | Encoded: 0 / 1 / 2 |

---

## 🔧 How It Works

```
Raw Application Data (614 records)
            ↓
  [1] Drop Missing Values    614 → 480 records
            ↓
  [2] Label Encode Target    Y→1, N→0
            ↓
  [3] Fix '3+' Dependents    '3+' → 4
            ↓
  [4] Encode Categorical     All strings → integers
            ↓
  [5] Train-Test Split       90% Train (432), 10% Test (48), stratified
            ↓
  [6] SVM (Linear Kernel)    Fit on training data
            ↓
  Prediction: Approved (1) or Rejected (0)
```

### Why Support Vector Machine?
- **Maximum Margin**: Finds the widest boundary between approved/rejected classes
- **Outlier Robust**: High-income outliers don't skew the decision boundary
- **Small Dataset**: Works excellently with 480 samples — no need for thousands
- **Linear Kernel**: Appropriate for structured tabular data
- **Interpretable**: Coefficient weights reveal feature importance

---

## 📈 Results

| Metric | Training | Test |
|---|---|---|
| **Accuracy** | 82.6% | **83.3%** |
| **Precision (avg)** | — | 0.84 |
| **Recall (avg)** | — | 0.83 |
| **F1-Score (avg)** | — | 0.81 |

### Confusion Matrix (Test Set — 48 samples)
```
                  Predicted
               Rejected  Approved
Actual Rejected    12        3      → 80% recall
       Approved     5       28      → 85% recall

Correctly classified: 40 / 48 (83.3%)
```

### Classification Report
```
              precision    recall  f1-score   support
  Rejected         0.71      0.80      0.75        15
  Approved         0.90      0.85      0.88        33
  accuracy                             0.83        48
 macro avg         0.81      0.83      0.81        48
weighted avg       0.84      0.83      0.84        48
```

---

## 📁 Project Structure

```
loan-status-prediction/
│
├── Loan_Status_Prediction_Colab.ipynb     # Main Google Colab notebook
├── Loan_Status_Prediction_Report.docx     # Project report (Word)
├── Loan_Status_Prediction.pptx            # Presentation (12 slides)
├── loan.csv                               # Dataset (614 applicants)
├── README.md                              # This file
│
└── outputs/
    ├── loan_status_dist.png               # Approval distribution charts
    ├── categorical_features.png           # Feature vs loan status plots
    ├── financial_features.png             # Income & loan amount analysis
    ├── credit_history.png                 # Credit history impact
    ├── evaluation_plots.png               # Confusion matrix + accuracy
    └── feature_importance.png             # SVM coefficient analysis
```

---

## ⚙️ Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/loan-status-prediction.git
cd loan-status-prediction

# Install dependencies
pip install -r requirements.txt
```

**requirements.txt:**
```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=0.24.0
matplotlib>=3.4.0
seaborn>=0.11.0
```

---

## 🚀 Usage

### Option 1: Google Colab (Recommended)
1. Open [Google Colab](https://colab.research.google.com/)
2. Upload `Loan_Status_Prediction_Colab.ipynb`
3. Upload `loan.csv` to the session
4. Run all cells: `Runtime → Run all`

### Option 2: Python Script
```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score

# Load and clean data
loan_dataset = pd.read_csv('loan.csv')
loan_dataset = loan_dataset.dropna()

# Encode labels
loan_dataset.replace({'Loan_Status': {'N': 0, 'Y': 1}}, inplace=True)
loan_dataset = loan_dataset.replace(to_replace='3+', value=4)
loan_dataset.replace({
    'Married':       {'No': 0, 'Yes': 1},
    'Gender':        {'Male': 1, 'Female': 0},
    'Self_Employed': {'No': 0, 'Yes': 1},
    'Property_Area': {'Rural': 0, 'Semiurban': 1, 'Urban': 2},
    'Education':     {'Graduate': 1, 'Not Graduate': 0}
}, inplace=True)

# Split
X = loan_dataset.drop(columns=['Loan_ID', 'Loan_Status'])
Y = loan_dataset['Loan_Status']
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.1, stratify=Y, random_state=2
)

# Train SVM
classifier = svm.SVC(kernel='linear')
classifier.fit(X_train, Y_train)

# Evaluate
print(f'Test Accuracy: {accuracy_score(Y_test, classifier.predict(X_test))*100:.2f}%')
```

---

## 🔮 Prediction System

Predict loan eligibility for a new applicant:

```python
# Encoding reference:
# Gender:       Male=1, Female=0
# Married:      Yes=1, No=0
# Education:    Graduate=1, Not Graduate=0
# Self_Employed: Yes=1, No=0
# Property_Area: Rural=0, Semiurban=1, Urban=2
# Credit_History: Good=1.0, Bad=0.0

def predict_loan(applicant, classifier):
    """
    applicant: tuple of 11 values
    (Gender, Married, Dependents, Education, Self_Employed,
     ApplicantIncome, CoapplicantIncome, LoanAmount,
     Loan_Amount_Term, Credit_History, Property_Area)
    """
    arr = np.asarray(applicant).reshape(1, -1)
    result = classifier.predict(arr)[0]
    return "✅ APPROVED" if result == 1 else "❌ REJECTED"

# Test cases
print(predict_loan((1, 1, 2, 1, 0, 5000, 2000, 150, 360, 1.0, 1), classifier))
# ✅ APPROVED — Male, Married, Graduate, Good Credit, Semiurban

print(predict_loan((0, 0, 0, 0, 1, 2500, 0, 300, 360, 0.0, 0), classifier))
# ❌ REJECTED — Female, Single, Not Graduate, Bad Credit, Rural
```

---

## 🔍 Key Insights

1. **Credit History is #1** — Good credit gives ~80% approval; bad credit only ~36%
2. **Semiurban wins** — Semiurban properties have highest approval rates (~76%)
3. **Education matters** — Graduates significantly outperform non-graduates
4. **Income is overrated** — Credit history matters more than income alone
5. **Married applicants** — Slightly higher approval rates than unmarried
6. **Small dataset challenge** — Only 480 clean records limits generalization

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| **Python 3.8+** | Programming language |
| **scikit-learn** | SVM, train-test split, metrics |
| **NumPy** | Numerical operations |
| **Pandas** | Data loading & preprocessing |
| **Matplotlib** | Visualization |
| **Seaborn** | Statistical plots |

---

## 🚀 Future Improvements

- [ ] Impute missing values (KNN / median) instead of dropping
- [ ] Feature engineering: income-to-loan ratio, total household income
- [ ] Try Random Forest, XGBoost, Gradient Boosting
- [ ] K-Fold cross-validation (k=5 or 10)
- [ ] SHAP values for explainable AI decisions
- [ ] Handle class imbalance with SMOTE
- [ ] Deploy as REST API (Flask / FastAPI)

---

## 🙏 Acknowledgments

- Dataset: Analytics Vidhya Loan Prediction Challenge

---

<div align="center">


⭐ Star this repo if you found it helpful!

</div>
