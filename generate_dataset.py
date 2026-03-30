"""
==================================================
  LOAN APPROVAL PREDICTOR - Dataset Generator
  Generates a realistic synthetic dataset
==================================================
  Run this FIRST if you don't have loan_data.csv
  Otherwise, use the Kaggle dataset directly.
==================================================
"""

import numpy as np
import pandas as pd

np.random.seed(42)
n = 614  # Same size as the popular Kaggle Loan Dataset

# Generate synthetic but realistic loan data
loan_ids = [f"LP{str(i).zfill(6)}" for i in range(1, n+1)]
gender = np.random.choice(['Male', 'Female'], n, p=[0.80, 0.20])
married = np.random.choice(['Yes', 'No'], n, p=[0.65, 0.35])
dependents = np.random.choice(['0', '1', '2', '3+'], n, p=[0.57, 0.17, 0.16, 0.10])
education = np.random.choice(['Graduate', 'Not Graduate'], n, p=[0.78, 0.22])
self_employed = np.random.choice(['Yes', 'No'], n, p=[0.14, 0.86])

applicant_income = np.random.lognormal(mean=8.2, sigma=0.6, size=n).astype(int)
applicant_income = np.clip(applicant_income, 1000, 81000)

coapplicant_income = np.where(
    married == 'Yes',
    np.random.lognormal(mean=7.2, sigma=0.8, size=n).astype(int),
    np.zeros(n, dtype=int)
)

loan_amount = (applicant_income * np.random.uniform(0.5, 2.5, n) / 1000).astype(int)
loan_amount = np.clip(loan_amount, 9, 700)

loan_term = np.random.choice([360, 180, 480, 300, 84, 120, 240, 36, 60],
                              n, p=[0.66, 0.09, 0.08, 0.04, 0.04, 0.04, 0.02, 0.02, 0.01])

credit_history = np.random.choice([1.0, 0.0], n, p=[0.84, 0.16])
property_area = np.random.choice(['Urban', 'Semiurban', 'Rural'], n, p=[0.38, 0.38, 0.24])

# Approval logic — credit history is the strongest predictor
approval_prob = (
    0.50 * credit_history +
    0.20 * (education == 'Graduate').astype(float) +
    0.10 * (married == 'Yes').astype(float) +
    0.10 * (applicant_income > 4000).astype(float) +
    0.05 * (property_area == 'Semiurban').astype(float) +
    0.05 * np.random.random(n)   # random noise
)
loan_status = np.where(approval_prob > 0.5, 'Y', 'N')

# Introduce ~5% missing values (realistic)
def add_missing(arr, frac=0.05):
    arr = arr.astype(object)
    idx = np.random.choice(len(arr), int(len(arr)*frac), replace=False)
    arr[idx] = np.nan
    return arr

gender = add_missing(gender)
married = add_missing(married)
dependents = add_missing(dependents)
self_employed = add_missing(self_employed)
loan_amount_with_nan = loan_amount.astype(float)
loan_amount_with_nan[np.random.choice(n, int(n*0.05), replace=False)] = np.nan
loan_term_with_nan = loan_term.astype(float)
loan_term_with_nan[np.random.choice(n, int(n*0.02), replace=False)] = np.nan
credit_history_with_nan = credit_history.astype(float)
credit_history_with_nan[np.random.choice(n, int(n*0.08), replace=False)] = np.nan

df = pd.DataFrame({
    'Loan_ID':           loan_ids,
    'Gender':            gender,
    'Married':           married,
    'Dependents':        dependents,
    'Education':         education,
    'Self_Employed':     self_employed,
    'ApplicantIncome':   applicant_income,
    'CoapplicantIncome': coapplicant_income,
    'LoanAmount':        loan_amount_with_nan,
    'Loan_Amount_Term':  loan_term_with_nan,
    'Credit_History':    credit_history_with_nan,
    'Property_Area':     property_area,
    'Loan_Status':       loan_status,
})

df.to_csv('loan_data.csv', index=False)
print(f"✅ Dataset created: loan_data.csv ({n} records)")
print(f"   Approved: {(loan_status=='Y').sum()} | Rejected: {(loan_status=='N').sum()}")
print(df.head())
