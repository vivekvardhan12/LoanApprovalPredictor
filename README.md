# 🏦 Loan Approval Predictor
### ML Lab Project | 22CS604PC | B.Tech VI Semester

A machine learning project that predicts whether a loan application will be **approved or rejected** based on applicant details like income, credit history, education, and more.

---

## 📦 Tech Stack

| Tool | Purpose | Why Beginner Friendly? |
|---|---|---|
| **Python 3.x** | Core language | Already familiar |
| **Jupyter / Anaconda** | Environment | GUI, no terminal needed for notebooks |
| **pandas** | Data loading & cleaning | Excel-like data manipulation |
| **NumPy** | Numerical operations | Fast array math |
| **scikit-learn** | ML models | Ready-to-use algorithms |
| **Matplotlib / Seaborn** | Visualizations | Beautiful charts with 2 lines |
| **Streamlit** | Web App UI | Python-only, no HTML/CSS needed |

---

## 🗂 Project Structure

```
LoanApprovalPredictor/
├── generate_dataset.py   ← Generates loan_data.csv
├── train_model.py        ← EDA + Train + Save model
├── app.py                ← Streamlit prediction web app
├── requirements.txt      ← All dependencies
├── loan_data.csv         ← (Auto-generated)
├── model.pkl             ← (Auto-generated after training)
├── scaler.pkl            ← (Auto-generated after training)
├── eda_plots.png         ← (Auto-generated)
├── model_comparison.png  ← (Auto-generated)
├── feature_importance.png← (Auto-generated)
└── README.md             ← This file
```

---

## 🛠 STEP-BY-STEP SETUP GUIDE

### ✅ STEP 1 — Install Anaconda (if not installed)

1. Go to: https://www.anaconda.com/download
2. Download **Anaconda Individual Edition** for Windows
3. Run the `.exe` installer
4. Choose **"Add Anaconda to PATH"** during installation
5. Click Install → Finish

> ✅ This installs Python, Jupyter Notebook, and pip all at once.

---

### ✅ STEP 2 — Open Anaconda Prompt

- Press **Windows key** → search **"Anaconda Prompt"** → Open it
- You will see a terminal window with `(base)` prefix

---

### ✅ STEP 3 — Create a New Conda Environment (Recommended)

```bash
conda create -n ml_lab python=3.11
conda activate ml_lab
```

You should now see `(ml_lab)` in your prompt.

---

### ✅ STEP 4 — Install Required Libraries

```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit --break-system-packages
```

Wait for all packages to install. This may take 2–5 minutes.

To verify:
```bash
python -c "import pandas, sklearn, streamlit; print('All installed!')"
```

---

### ✅ STEP 5 — Create the Project Folder

```bash
mkdir LoanApprovalPredictor
cd LoanApprovalPredictor
```

Now copy all the project files (`generate_dataset.py`, `train_model.py`, `app.py`, `requirements.txt`) into this folder.

---

### ✅ STEP 6 — Generate the Dataset

```bash
python generate_dataset.py
```

**Expected Output:**
```
✅ Dataset created: loan_data.csv (614 records)
   Approved: 422 | Rejected: 192
```

> 💡 Alternatively, you can download the real dataset from Kaggle:
> https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset
> (Download `train.csv` and rename it to `loan_data.csv`)

---

### ✅ STEP 7 — Train the Model

```bash
python train_model.py
```

**Expected Output:**
```
✅ Dataset loaded: 614 rows, 13 columns
✅ Missing values handled.
✅ Encoding complete.
✅ Train size: 491, Test size: 123

🤖 Logistic Regression — Accuracy: 81.30%
🤖 Decision Tree       — Accuracy: 78.86%
🤖 Random Forest       — Accuracy: 83.74%

🏆 Best Model: Random Forest (83.74%)
✅ Model saved as 'model.pkl'
✅ Scaler saved as 'scaler.pkl'
```

Three plot images will also be saved in the folder.

---

### ✅ STEP 8 — Launch the Web App

```bash
streamlit run app.py
```

Your browser will automatically open at:
```
http://localhost:8501
```

Fill in the applicant details and click **"Predict Loan Approval"** to see the result!

---

## 🤖 Machine Learning Models Used

| Model | Description | Strength |
|---|---|---|
| **Logistic Regression** | Linear classifier, estimates probability | Fast, interpretable |
| **Decision Tree** | Tree of if-else rules | Visualizable |
| **Random Forest** | Ensemble of 100 decision trees | Most accurate ✅ |

---

## 📊 Features Used for Prediction

| Feature | Type | Description |
|---|---|---|
| Gender | Categorical | Male / Female |
| Married | Categorical | Yes / No |
| Dependents | Categorical | 0, 1, 2, 3+ |
| Education | Categorical | Graduate / Not Graduate |
| Self_Employed | Categorical | Yes / No |
| ApplicantIncome | Numerical | Monthly income of applicant |
| CoapplicantIncome | Numerical | Monthly income of co-applicant |
| LoanAmount | Numerical | Requested loan amount (thousands) |
| Loan_Amount_Term | Numerical | Term in months |
| Credit_History | Binary | 1 = Good, 0 = Bad |
| Property_Area | Categorical | Urban / Semiurban / Rural |

---

## 📤 GITHUB UPLOAD GUIDE

### Step 1 — Install Git
Download from: https://git-scm.com/download/win
Install with default settings.

### Step 2 — Configure Git (one time only)
Open **Git Bash** or **Anaconda Prompt**:
```bash
git config --global user.name "Your Name"
git config --global user.email "your@email.com"
```

### Step 3 — Create a New Repository on GitHub
1. Go to https://github.com and log in
2. Click **"New"** (green button, top-left)
3. Repository name: `LoanApprovalPredictor`
4. Set to **Public**
5. ✅ Check "Add a README file"
6. Click **"Create repository"**

### Step 4 — Initialize Git in Your Project Folder
In Anaconda Prompt, navigate to your project folder:
```bash
cd LoanApprovalPredictor
git init
git add .
git commit -m "Initial commit: Loan Approval Predictor ML Project"
```

### Step 5 — Connect to GitHub & Push
```bash
git remote add origin https://github.com/YOUR_USERNAME/LoanApprovalPredictor.git
git branch -M main
git push -u origin main
```

Replace `YOUR_USERNAME` with your actual GitHub username.

### Step 6 — Enter Credentials
GitHub will ask for your username and password.
> ⚠️ GitHub no longer accepts passwords. Use a **Personal Access Token (PAT)**:
> 1. Go to GitHub → Settings → Developer Settings → Personal Access Tokens → Tokens (classic)
> 2. Click "Generate new token"
> 3. Select scope: `repo`
> 4. Copy the token and use it as your password

---

## 🎯 Expected Results

After running the full pipeline:
- `loan_data.csv` — Dataset file
- `eda_plots.png` — EDA visualizations
- `model_comparison.png` — Accuracy bar chart + confusion matrices
- `feature_importance.png` — Which features matter most
- `model.pkl` — Saved best model
- `scaler.pkl` — Saved scaler
- Working Streamlit web app at `http://localhost:8501`

---

## 🧠 ML Concepts Covered

- **Exploratory Data Analysis (EDA)**
- **Data Preprocessing** — Null handling, Label Encoding, Feature Scaling
- **Train-Test Split** (80-20 with stratification)
- **Logistic Regression, Decision Tree, Random Forest**
- **Model Evaluation** — Accuracy, Precision, Recall, F1-Score, Confusion Matrix
- **Feature Importance**
- **Model Serialization** with `pickle`

---

*Built with Python · scikit-learn · Streamlit | ML Lab 22CS604PC*
