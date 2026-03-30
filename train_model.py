"""
==================================================
  LOAN APPROVAL PREDICTOR - Model Training Script
  ML Lab Project | 22CS604PC
==================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
import pickle
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
# STEP 1: LOAD DATASET
# ─────────────────────────────────────────
print("\n" + "="*50)
print("  STEP 1: Loading Dataset")
print("="*50)

df = pd.read_csv("loan_data.csv")
print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(df.head())

# ─────────────────────────────────────────
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────
print("\n" + "="*50)
print("  STEP 2: Exploratory Data Analysis")
print("="*50)

print("\n📊 Basic Info:")
print(df.info())

print("\n📊 Missing Values:")
print(df.isnull().sum())

print("\n📊 Target Variable Distribution:")
print(df['Loan_Status'].value_counts())

# Plot 1: Loan Status Distribution
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Loan Approval EDA', fontsize=16, fontweight='bold')

# Loan Status count
df['Loan_Status'].value_counts().plot(kind='bar', ax=axes[0][0],
    color=['#2ecc71','#e74c3c'], rot=0)
axes[0][0].set_title('Loan Status Distribution')
axes[0][0].set_xlabel('Status')
axes[0][0].set_ylabel('Count')

# Income distribution
axes[0][1].hist(df['ApplicantIncome'], bins=30, color='#3498db', edgecolor='white')
axes[0][1].set_title('Applicant Income Distribution')
axes[0][1].set_xlabel('Income')

# Loan Amount distribution
axes[0][2].hist(df['LoanAmount'], bins=30, color='#9b59b6', edgecolor='white')
axes[0][2].set_title('Loan Amount Distribution')
axes[0][2].set_xlabel('Amount (thousands)')

# Education vs Approval
edu_approval = df.groupby(['Education', 'Loan_Status']).size().unstack()
edu_approval.plot(kind='bar', ax=axes[1][0], rot=0,
    color=['#e74c3c','#2ecc71'])
axes[1][0].set_title('Education vs Loan Approval')
axes[1][0].set_xlabel('Education')

# Credit History vs Approval
credit_approval = df.groupby(['Credit_History', 'Loan_Status']).size().unstack()
credit_approval.plot(kind='bar', ax=axes[1][1], rot=0,
    color=['#e74c3c','#2ecc71'])
axes[1][1].set_title('Credit History vs Loan Approval')
axes[1][1].set_xlabel('Credit History (0=Bad, 1=Good)')

# Property Area vs Approval
area_approval = df.groupby(['Property_Area', 'Loan_Status']).size().unstack()
area_approval.plot(kind='bar', ax=axes[1][2], rot=0,
    color=['#e74c3c','#2ecc71'])
axes[1][2].set_title('Property Area vs Loan Approval')
axes[1][2].set_xlabel('Property Area')

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ EDA plots saved as 'eda_plots.png'")

# ─────────────────────────────────────────
# STEP 3: DATA PREPROCESSING
# ─────────────────────────────────────────
print("\n" + "="*50)
print("  STEP 3: Data Preprocessing")
print("="*50)

# Fill missing values
df['Gender'].fillna(df['Gender'].mode()[0], inplace=True)
df['Married'].fillna(df['Married'].mode()[0], inplace=True)
df['Dependents'].fillna(df['Dependents'].mode()[0], inplace=True)
df['Self_Employed'].fillna(df['Self_Employed'].mode()[0], inplace=True)
df['LoanAmount'].fillna(df['LoanAmount'].median(), inplace=True)
df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0], inplace=True)
df['Credit_History'].fillna(df['Credit_History'].mode()[0], inplace=True)

print(f"✅ Missing values handled. Remaining: {df.isnull().sum().sum()}")

# Encode categorical variables
le = LabelEncoder()
categorical_cols = ['Gender', 'Married', 'Dependents', 'Education',
                    'Self_Employed', 'Property_Area', 'Loan_Status']

encoders = {}
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])
    encoders[col] = le
    print(f"   Encoded: {col}")

# Drop Loan_ID (not needed for prediction)
df.drop('Loan_ID', axis=1, inplace=True)

print(f"\n✅ Encoding complete. Dataset shape: {df.shape}")

# ─────────────────────────────────────────
# STEP 4: FEATURE SELECTION & SPLIT
# ─────────────────────────────────────────
print("\n" + "="*50)
print("  STEP 4: Feature Selection & Train-Test Split")
print("="*50)

X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

print(f"Features used: {list(X.columns)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n✅ Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✅ Features scaled using StandardScaler")

# ─────────────────────────────────────────
# STEP 5: TRAIN MULTIPLE MODELS
# ─────────────────────────────────────────
print("\n" + "="*50)
print("  STEP 5: Training Models")
print("="*50)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    results[name] = {"model": model, "accuracy": acc, "predictions": y_pred}
    print(f"\n  🤖 {name}")
    print(f"     Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=["Rejected", "Approved"]))

# ─────────────────────────────────────────
# STEP 6: COMPARE & SELECT BEST MODEL
# ─────────────────────────────────────────
print("\n" + "="*50)
print("  STEP 6: Model Comparison")
print("="*50)

# Accuracy comparison plot
model_names = list(results.keys())
accuracies = [results[m]["accuracy"]*100 for m in model_names]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Model Comparison', fontsize=14, fontweight='bold')

colors = ['#3498db', '#2ecc71', '#e74c3c']
bars = axes[0].bar(model_names, accuracies, color=colors, edgecolor='white', linewidth=0.8)
axes[0].set_ylim(60, 100)
axes[0].set_title('Model Accuracy Comparison')
axes[0].set_ylabel('Accuracy (%)')
axes[0].set_xticklabels(model_names, rotation=10)
for bar, acc in zip(bars, accuracies):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')

# Confusion matrices
for i, (name, res) in enumerate(list(results.items())[1:3], 1):
    cm = confusion_matrix(y_test, res["predictions"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Rejected", "Approved"])
    disp.plot(ax=axes[i], colorbar=False, cmap='Blues')
    axes[i].set_title(f'{name} - Confusion Matrix')

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Model comparison plot saved as 'model_comparison.png'")

# Best model
best_model_name = max(results, key=lambda m: results[m]["accuracy"])
best_model = results[best_model_name]["model"]
print(f"\n🏆 Best Model: {best_model_name} ({results[best_model_name]['accuracy']*100:.2f}%)")

# Feature Importance (Random Forest)
rf_model = results["Random Forest"]["model"]
feature_importance = pd.Series(
    rf_model.feature_importances_, index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(10, 5))
sns.barplot(x=feature_importance.values, y=feature_importance.index,
            palette='viridis')
plt.title('Feature Importance (Random Forest)', fontsize=13)
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Feature importance plot saved as 'feature_importance.png'")

# ─────────────────────────────────────────
# STEP 7: SAVE THE MODEL
# ─────────────────────────────────────────
print("\n" + "="*50)
print("  STEP 7: Saving Best Model")
print("="*50)

with open('model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print(f"✅ Model saved as 'model.pkl'")
print(f"✅ Scaler saved as 'scaler.pkl'")

print("\n" + "="*50)
print("  ✅ Training Complete! Run app.py for predictions.")
print("="*50 + "\n")
