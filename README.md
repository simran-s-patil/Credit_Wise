# CreditWise - Loan Approval Prediction System 🏦

CreditWise is an end-to-end fintech web application built around a **Supervised Machine Learning Loan Approval Prediction System**. It allows banks, credit unions, and credit analysts to predict borrower eligibility and perform deep risk assessments using historical client data.

The project evaluates risk profiles using three pre-trained machine learning algorithms: **Logistic Regression**, **Naive Bayes (Gaussian)**, and **K-Nearest Neighbors (KNN)**.

---

## 🚀 Key Features

* **🏠 Home Landing Page**: Modern, banking-themed landing page showcasing key dataset metrics (total applications, approval rates, average applicant incomes, etc.).
* **📊 Analytics Dashboard**: Beautiful, interactive charts showing demographic summaries, class distribution, correlations, and dataset missing values.
* **📈 Performance Comparison**: A side-by-side evaluation scorecard highlighting model accuracies, precisions, recalls, and F1 scores, showcasing the best-performing model.
* **📝 Interactive Predictor Form**: Standardized borrower entry inputs (income, credit score, education status, property area) with advanced expandable menus for default parameter configuration.
* **💡 Explainable Approvals/Rejections**: Displays risk score probabilities and generates actionable recommendations for applicants whose loans were rejected (e.g., lower DTI, boost credit rating, adjust requested amounts).

---

## 📂 Project Directory Structure

```text
project/
│
├── .streamlit/
│   └── config.toml         # Custom light theme configuration (Primary Trust Blue, background details)
├── assets/
│   └── styles.css          # Premium custom stylesheet (rounded cards, soft shadows, success/danger visual states)
├── credit_wise.ipynb       # Original Jupyter Notebook containing ML training pipeline (UNCHANGED)
├── loan_approval_data.csv  # Historical borrower database (1,000 records)
├── app.py                  # Streamlit frontend entry point & multi-page routing
├── utils.py                # Preprocessing pipeline, imputation, and Plotly visualization scripts
├── model_loader.py        # Loads and caches model files and encoders
├── requirements.txt        # Python package dependencies
├── README.md               # Project documentation (this file)
└── deployment_guide.md     # Production deployment guides for Streamlit Cloud, Render, and HF Spaces
```

---

## 💻 Local Setup & Execution

### 1. Prerequisites
Ensure you have Python 3.9+ installed on your computer.

### 2. Clone/Copy the Project
Navigate to the directory containing these files in your terminal:
```bash
cd MinorProjectCreditLoanSystem
```

### 3. Create and Activate Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Launch the Web Application
```bash
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501` to use the application.

---

## 📈 Model Performance scorecard

The models were evaluated on a 20% holdout validation dataset (200 applicant records) using scikit-learn metrics:

| Model | Accuracy | Precision | Recall | F1 Score | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | **88.0%** | 78.5% | **83.6%** | **81.0%** | **Best Overall Classifier** |
| **Naive Bayes** | 86.0% | **81.1%** | 70.5% | 75.4% | Highest Precision (Minimizes Risk) |
| **K-Nearest Neighbors** | 78.5% | 67.3% | 57.4% | 61.9% | Baseline comparison |

---

## 👩‍💻 Developer Info

* **Developed by**: Simran
* **Project Scale**: Commercial Banking Credit Risk Analytics Prototype
* **License**: MIT License
