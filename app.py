import streamlit as st
import pandas as pd
import numpy as np
import os
from model_loader import load_ml_assets, get_model
from utils import (
    load_data,
    preprocess_input,
    plot_missing_values,
    plot_class_distribution,
    plot_correlation_heatmap,
    plot_model_comparison,
    plot_education_vs_loan,
    plot_property_vs_loan,
    plot_income_vs_loan
)

# Set page configuration
st.set_page_config(
    page_title="CreditWise - Loan Approval Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom CSS styles
css_path = os.path.join(os.path.dirname(__file__), "assets", "styles.css")
if os.path.exists(css_path):
    with open(css_path, "r") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# App branding and sidebar navigation
st.sidebar.markdown(
    """
    <div style='text-align: center; margin-bottom: 20px;'>
        <h1 style='color: #0F4C81; margin-bottom: 0;'>🏦 CreditWise</h1>
        <small style='color: #64748B;'>Risk Assessment & Analytics Hub</small>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.markdown("### 🗺️ Navigation")
page = st.sidebar.radio(
    "Go To:",
    ["🏠 Home", "📊 Analytics & Comparison", "📝 Loan Predictor", "ℹ About Project"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🤖 Model Configuration")
selected_model_name = st.sidebar.selectbox(
    "Select ML Algorithm:",
    ["Logistic Regression", "Naive Bayes", "K-Nearest Neighbors (KNN)"]
)

# Load data and assets
try:
    df = load_data()
    assets = load_ml_assets()
except Exception as e:
    st.error(f"Failed to load project assets: {e}")

# Navigation logic
if page == "🏠 Home":
    st.markdown("<h1 style='color: #0F4C81;'>Welcome to CreditWise</h1>", unsafe_allow_html=True)
    st.markdown("##### Empowering credit analysts and financial institutions with real-time, automated credit risk evaluation using state-of-the-art Supervised Machine Learning.")
    
    # Hero banner
    st.markdown(
        """
        <div class="premium-card" style="background: linear-gradient(135deg, #0F4C81 0%, #1E3A8A 100%); color: white;">
            <h2>⚡ Instant Credit Risk Profiling</h2>
            <p style="opacity: 0.9; max-width: 800px;">
                CreditWise helps you evaluate creditworthiness instantly. By analyzing 18+ historical data points (including applicant income, credit score, debt levels, and collateral), our pre-trained machine learning classifiers determine application viability with statistical confidence.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # KPIs Row
    st.markdown("### 📊 Dataset High-Level Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">Total Applications</div>
                <div class="kpi-value">{len(df)}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with col2:
        # Calculate approval rate
        app_rate = df['Loan_Approved'].value_counts(normalize=True).get('Yes', 0) * 100
        st.markdown(
            f"""
            <div class="kpi-card green">
                <div class="kpi-title">Historical Approval Rate</div>
                <div class="kpi-value">{app_rate:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with col3:
        avg_income = df['Applicant_Income'].mean()
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">Avg Applicant Income</div>
                <div class="kpi-value">${avg_income:,.0f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with col4:
        avg_loan = df['Loan_Amount'].mean()
        st.markdown(
            f"""
            <div class="kpi-card gold">
                <div class="kpi-title">Avg Loan Amount</div>
                <div class="kpi-value">${avg_loan:,.0f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        
    st.markdown("### 🚀 Core Platform Features")
    col_feat1, col_feat2 = st.columns(2)
    with col_feat1:
        st.markdown(
            """
            <div class="premium-card">
                <h4>📊 Interactive Data Explorer</h4>
                <p>Visualize borrower demographics, missing attributes, and critical statistics from the database. Uncover data patterns and correlations dynamically.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    with col_feat2:
        st.markdown(
            """
            <div class="premium-card">
                <h4>📝 Smart Loan Predictor</h4>
                <p>Input borrower parameters, evaluate creditworthiness using customized model pipelines, view detailed explanations of confidence scores, and get recommended improvements in case of rejections.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

elif page == "📊 Analytics & Comparison":
    st.markdown("<h1 style='color: #0F4C81;'>Analytics & Model Performance</h1>", unsafe_allow_html=True)
    st.markdown("##### Explore credit history data analytics, attribute distributions, and compare classifier performance.")
    
    tab1, tab2 = st.tabs(["📊 Exploratory Data Analysis (EDA)", "📈 Model Performance Comparison"])
    
    with tab1:
        col_chart1, col_chart2 = st.columns(2)
        with col_chart1:
            st.plotly_chart(plot_class_distribution(df), use_container_width=True)
        with col_chart2:
            st.plotly_chart(plot_missing_values(df), use_container_width=True)
            
        st.markdown("---")
        st.plotly_chart(plot_correlation_heatmap(df), use_container_width=True)
        
        # Demographic Breakdown section
        st.markdown("### 👥 Key Borrower Demographics")
        col_demo1, col_demo2, col_demo3 = st.columns(3)
        with col_demo1:
            st.plotly_chart(plot_education_vs_loan(df), use_container_width=True)
        with col_demo2:
            st.plotly_chart(plot_property_vs_loan(df), use_container_width=True)
        with col_demo3:
            st.plotly_chart(plot_income_vs_loan(df), use_container_width=True)

    with tab2:
        st.markdown("### 🎛️ Algorithm Comparison Matrix")
        st.markdown("The models were trained on 800 samples and validated on 200 hold-out samples. Below is their evaluation scorecard:")
        
        metrics_data = {
            "Model": ["Logistic Regression", "Naive Bayes", "K-Nearest Neighbors (KNN)"],
            "Accuracy": [0.880, 0.860, 0.785],
            "Precision": [0.785, 0.811, 0.673],
            "Recall": [0.836, 0.705, 0.574],
            "F1 Score": [0.810, 0.754, 0.619]
        }
        metrics_df = pd.DataFrame(metrics_data)
        
        # Display Styled Table
        st.dataframe(
            metrics_df.style.highlight_max(axis=0, color='#ECFDF5', subset=['Accuracy', 'Precision', 'Recall', 'F1 Score']),
            use_container_width=True,
            hide_index=True
        )
        
        # Highlight best model
        st.markdown(
            """
            <div class="premium-card" style="border-left: 5px solid #2E8B57;">
                <h4>🏆 Best Model Highlight: <strong>Logistic Regression</strong></h4>
                <p style="margin-bottom: 0;">
                    <strong>Logistic Regression</strong> achieved the highest overall <strong>Accuracy (88.0%)</strong> and <strong>F1 Score (81.0%)</strong>. 
                    However, if your primary goal is to minimize lending risk (maximizing Precision to avoid approving bad loans), 
                    <strong>Naive Bayes</strong> is an excellent choice with a <strong>Precision of 81.1%</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        st.markdown("---")
        st.plotly_chart(plot_model_comparison(metrics_df), use_container_width=True)

elif page == "📝 Loan Predictor":
    st.markdown("<h1 style='color: #0F4C81;'>Loan Approval Predictor</h1>", unsafe_allow_html=True)
    st.markdown(f"##### Evaluating risk profile using the active model: **{selected_model_name}**")
    
    # Predictor Form
    with st.form("loan_application_form"):
        st.markdown("<div class='section-header'>👤 Borrower Demographics</div>", unsafe_allow_html=True)
        col_form1, col_form2, col_form3 = st.columns(3)
        
        with col_form1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Married", ["Yes", "No"])
        with col_form2:
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])
            self_employed = st.selectbox("Self Employed", ["No", "Yes"])
        with col_form3:
            dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
            property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
            
        st.markdown("<div class='section-header'>💵 Financial & Credit Profile</div>", unsafe_allow_html=True)
        col_form4, col_form5, col_form6 = st.columns(3)
        
        with col_form4:
            applicant_income = st.number_input("Applicant Monthly Income ($)", min_value=2000.0, max_value=25000.0, value=7500.0, step=250.0)
            coapplicant_income = st.number_input("Coapplicant Monthly Income ($)", min_value=0.0, max_value=20000.0, value=3000.0, step=250.0)
        with col_form5:
            loan_amount = st.number_input("Requested Loan Amount ($)", min_value=1000.0, max_value=50000.0, value=25000.0, step=500.0)
            loan_term = st.selectbox("Loan Amount Term (Months)", [12, 24, 36, 48, 60, 72, 84], index=3)
        with col_form6:
            # Map Credit History to Credit Score slider
            credit_score = st.slider("Credit History (Credit Score Rating)", min_value=550, max_value=800, value=700, step=5,
                                     help="Higher credit score indicates better credit history (550 - 800)")
            
        # Optional / Advanced Parameters Expander
        with st.expander("⚙️ Advanced Parameters (Optional Details - Uses Dataset Median / Modes by default)"):
            st.markdown("Modify these parameters to test deep scenarios. They are pre-filled with statistical defaults of the loan dataset.")
            col_adv1, col_adv2, col_adv3 = st.columns(3)
            with col_adv1:
                age = st.slider("Age", min_value=21, max_value=60, value=40)
                existing_loans = st.slider("Existing Active Loans", min_value=0, max_value=4, value=2)
            with col_adv2:
                savings = st.number_input("Current Liquid Savings ($)", min_value=0.0, max_value=50000.0, value=9880.0, step=500.0)
                collateral_value = st.number_input("Collateral Asset Value ($)", min_value=0.0, max_value=100000.0, value=24320.0, step=1000.0)
            with col_adv3:
                loan_purpose = st.selectbox("Loan Purpose Type", ["Business", "Personal", "Car", "Home", "Education"])
                employer_category = st.selectbox("Employer Industry Category", ["Private", "Government", "MNC", "Business", "Unemployed"])
                dti_ratio = st.slider("Debt-To-Income (DTI) Ratio", min_value=0.10, max_value=0.60, value=0.35, step=0.01)

        # Form Submit Button
        submit_btn = st.form_submit_button("Predict Loan Approval", type="primary")
        
    if submit_btn:
        # Map fields to match CSV training column requirements
        # Employment_Status maps: If self_employed is Yes, use 'Self-employed'. Else map based on employer_category
        if self_employed == "Yes":
            emp_status_val = "Self-employed"
        elif employer_category == "Unemployed":
            emp_status_val = "Unemployed"
        else:
            emp_status_val = "Salaried" # default normal employed category
            
        # Married maps: "Yes" -> "Married", "No" -> "Single"
        marital_status_val = "Married" if married == "Yes" else "Single"
        
        # Dependents numerical mapping
        dep_val = 3.0 if dependents == "3+" else float(dependents)
        
        # Collect form details in dictionaries
        form_data = {
            'Applicant_Income': applicant_income,
            'Coapplicant_Income': coapplicant_income,
            'Employment_Status': emp_status_val,
            'Age': age,
            'Marital_Status': marital_status_val,
            'Dependents': dep_val,
            'Credit_Score': credit_score,
            'Existing_Loans': existing_loans,
            'DTI_Ratio': dti_ratio,
            'Savings': savings,
            'Collateral_Value': collateral_value,
            'Loan_Amount': loan_amount,
            'Loan_Term': float(loan_term),
            'Loan_Purpose': loan_purpose,
            'Property_Area': property_area,
            'Education_Level': education,
            'Gender': gender,
            'Employer_Category': employer_category
        }
        
        # Get active model
        model = get_model(selected_model_name)
        
        if model is not None and assets is not None:
            try:
                # Preprocess input features
                X_scaled = preprocess_input(form_data, assets)
                
                # Inference prediction
                prediction = model.predict(X_scaled)[0]
                probabilities = model.predict_proba(X_scaled)[0]
                
                # Class mapping: le_loan class 1 is "Yes", class 0 is "No"
                # Let's decode label classes
                approval_idx = int(prediction)
                approval_label = assets['le_loan'].inverse_transform([approval_idx])[0]
                
                # Confidence is the probability of the predicted class
                prob_approved = probabilities[1]
                prob_rejected = probabilities[0]
                
                if approval_label == "Yes":
                    st.balloons()
                    st.markdown(
                        f"""
                        <div class="approved-card">
                            <div class="approved-title">✅ Loan Application Approved</div>
                            <p>Excellent! The risk profile of the applicant meets the eligibility criteria of the selected model.</p>
                            <hr style="border: 0; border-top: 1px solid #BBF7D0; margin: 12px 0;">
                            <div style="display: flex; gap: 40px;">
                                <div>
                                    <strong style="display: block; font-size: 14px; text-transform: uppercase; opacity: 0.8;">Approval Probability</strong>
                                    <span style="font-size: 24px; font-weight: 700;">{prob_approved * 100:.1f}%</span>
                                </div>
                                <div>
                                    <strong style="display: block; font-size: 14px; text-transform: uppercase; opacity: 0.8;">Confidence Score</strong>
                                    <span style="font-size: 24px; font-weight: 700;">{prob_approved * 100:.1f}%</span>
                                </div>
                                <div>
                                    <strong style="display: block; font-size: 14px; text-transform: uppercase; opacity: 0.8;">Active Predictor</strong>
                                    <span style="font-size: 24px; font-weight: 700;">{selected_model_name}</span>
                                </div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                else:
                    # Formulate suggested improvements dynamically
                    improvements = []
                    if credit_score < 680:
                        improvements.append("🔹 <strong>Boost Credit Score</strong>: Credit score is below 680. Aim to clear outstanding balances or maintain a clean payment history to push the rating above 700.")
                    if dti_ratio > 0.40:
                        improvements.append("🔹 <strong>Lower DTI Ratio</strong>: Currently, debt ratios exceed 40%. Consider paying down smaller debts, increasing applicant/coapplicant income, or restructuring current loans.")
                    if loan_amount > (applicant_income * 3):
                        improvements.append("🔹 <strong>Adjust Loan-to-Income</strong>: Requested loan amount is relatively high compared to applicant income. Lowering requested amount can substantially increase approval chances.")
                    if savings < (loan_amount * 0.2):
                        improvements.append("🔹 <strong>Increase Capital Reserves</strong>: Boost liquid cash/savings to show the ability to sustain monthly installments during emergency scenarios.")
                    
                    if not improvements:
                        improvements.append("🔹 Consider adding a co-signer with high income or offering additional collateral asset value to secure the loan.")
                        
                    improvements_html = "".join([f"<p style='margin: 4px 0;'>{imp}</p>" for imp in improvements])
                    
                    st.markdown(
                        f"""
                        <div class="rejected-card">
                            <div class="rejected-title">❌ Loan Application Rejected</div>
                            <p>The applicant's credit risk profile exceeds the safe lending threshold of the selected model.</p>
                            <hr style="border: 0; border-top: 1px solid #FCA5A5; margin: 12px 0;">
                            <div style="display: flex; gap: 40px; margin-bottom: 16px;">
                                <div>
                                    <strong style="display: block; font-size: 14px; text-transform: uppercase; opacity: 0.8;">Rejection Probability</strong>
                                    <span style="font-size: 24px; font-weight: 700;">{prob_rejected * 100:.1f}%</span>
                                </div>
                                <div>
                                    <strong style="display: block; font-size: 14px; text-transform: uppercase; opacity: 0.8;">Confidence Score</strong>
                                    <span style="font-size: 24px; font-weight: 700;">{prob_rejected * 100:.1f}%</span>
                                </div>
                                <div>
                                    <strong style="display: block; font-size: 14px; text-transform: uppercase; opacity: 0.8;">Active Predictor</strong>
                                    <span style="font-size: 24px; font-weight: 700;">{selected_model_name}</span>
                                </div>
                            </div>
                            <div style="background-color: rgba(239, 68, 68, 0.05); border-radius: 8px; padding: 12px; border: 1px solid rgba(239, 68, 68, 0.2);">
                                <h5 style="margin-top: 0; color: #B91C1C; font-weight: 700;">💡 Suggested Improvements to Increase Approval Odds:</h5>
                                {improvements_html}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
            except Exception as e:
                st.error(f"Prediction Mismatch/Error: {e}")
                st.info("Check if model serialization inputs match current layout variables.")
        else:
            st.error("Model assets could not be loaded. Please ensure required model pickle files exist.")

elif page == "ℹ About Project":
    st.markdown("<h1 style='color: #0F4C81;'>About the CreditWise Project</h1>", unsafe_allow_html=True)
    st.markdown("##### Project background, algorithmic workflow, and author profile details.")
    
    col_abt1, col_abt2 = st.columns(2)
    
    with col_abt1:
        st.markdown(
            """
            <div class="premium-card">
                <h4 style="color: #0F4C81;">🎯 Project Objective</h4>
                <p>
                    The main goal of this project is to build an automated decision system for commercial retail banking loan approvals. 
                    By utilizing historical records of customer demographics, financial behaviors, and credit histories, 
                    we build binary classification pipelines capable of categorizing new loan requests as 
                    <strong>Approved (Yes)</strong> or <strong>Rejected (No)</strong> in real time.
                </p>
            </div>
            <div class="premium-card">
                <h4 style="color: #0F4C81;">🤖 Supervised ML Algorithms Used</h4>
                <p>
                    Our predictive engine is powered by three classic supervised classifiers:
                </p>
                <ul>
                    <li><strong>Logistic Regression</strong>: Baseline model utilizing log-odds linear relationships. Achieves best overall balance and interpretability.</li>
                    <li><strong>Naive Bayes</strong>: Probabilistic classifier based on Bayes' theorem. Performs highly in terms of classification precision.</li>
                    <li><strong>K-Nearest Neighbors (KNN)</strong>: Instance-based distance metric learner, classifying candidates based on spatial proximity to historic applicants.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )
    with col_abt2:
        st.markdown(
            """
            <div class="premium-card">
                <h4 style="color: #0F4C81;">⛓️ Complete Development Workflow</h4>
                <ol>
                    <li><strong>Exploratory Data Analysis (EDA)</strong>: Uncovering data balances, null profiles, and key indicators of creditworthiness.</li>
                    <li><strong>Data Preprocessing</strong>: Mean imputation for numerical fields, mode imputation for categorical columns.</li>
                    <li><strong>Feature Encoding</strong>: Categorical attributes mapped to dummy variables using Scikit-Learn OneHotEncoder and LabelEncoder.</li>
                    <li><strong>Feature Engineering</strong>: Squaring credit score and debt-to-income (DTI) terms, log transforming applicant incomes to correct for skewness.</li>
                    <li><strong>Standardization & Training</strong>: Scaling all training datasets using StandardScaler and fitting Logistic Regression, Naive Bayes, and KNN models.</li>
                </ol>
            </div>
            <div class="premium-card">
                <h4 style="color: #0F4C81;">👤 Author & Team Information</h4>
                <p><strong>Lead AI Engineer & Credit Analyst:</strong> Simran</p>
                <p><strong>Department:</strong> Retail Credit Risk and Retail Portfolios Division</p>
                <p><strong>Core Tech Stack:</strong> Python, Jupyter Notebook, Streamlit, Scikit-Learn, Joblib, Plotly, Pandas, NumPy, Seaborn, Matplotlib.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

# Page footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #94A3B8; font-size: 12px;'>
        CreditWise Risk Assessment Hub © 2026. Powered by Streamlit, Scikit-Learn, and Python.
    </div>
    """,
    unsafe_allow_html=True
)