import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as ob
import streamlit as st

@st.cache_data
def load_data():
    """Loads the raw loan approval dataset for analytics."""
    return pd.read_csv("loan_approval_data.csv")

def preprocess_input(form_data, assets):
    """
    Takes form input, applies imputation, categorical encoding,
    feature engineering, and scaling.
    Returns the scaled 2D array ready for model prediction.
    """
    # 1. Create a copy and add a dummy target value to satisfy imputer feature list
    data_dict = form_data.copy()
    if 'Loan_Approved' not in data_dict:
        data_dict['Loan_Approved'] = 'No'
        
    raw_df = pd.DataFrame([data_dict])
    
    # 2. Separate columns based on their preprocessing roles
    numerical_cols = ['Applicant_Income', 'Coapplicant_Income', 'Age', 'Dependents', 
                      'Credit_Score', 'Existing_Loans', 'DTI_Ratio', 'Savings', 
                      'Collateral_Value', 'Loan_Amount', 'Loan_Term']
                      
    imputer_categorical_cols = ['Employment_Status', 'Marital_Status', 'Loan_Purpose', 
                                'Property_Area', 'Education_Level', 'Gender', 
                                'Employer_Category', 'Loan_Approved']
                                
    ohe_cols = ["Employment_Status", "Marital_Status", "Loan_Purpose", 
                "Property_Area", "Gender", "Employer_Category"]
    
    # Ensure datatypes match raw CSV
    for col in numerical_cols:
        raw_df[col] = pd.to_numeric(raw_df[col], errors='coerce')
        
    for col in imputer_categorical_cols:
        raw_df[col] = raw_df[col].astype(str)
        
    # 3. Imputation (using the fitted SimpleImputers)
    num_imp = assets['num_imp']
    cat_imp = assets['cat_imp']
    
    raw_df[numerical_cols] = num_imp.transform(raw_df[numerical_cols])
    raw_df[imputer_categorical_cols] = cat_imp.transform(raw_df[imputer_categorical_cols])
    
    # 4. Label Encoding for Education_Level (using the fitted LabelEncoder)
    le_edu = assets['le_edu']
    raw_df["Education_Level"] = le_edu.transform(raw_df["Education_Level"])
    
    # 5. One-Hot Encoding for other categoricals (using the OneHotEncoder ohe)
    ohe = assets['ohe']
    encoded_arr = ohe.transform(raw_df[ohe_cols])
    encoded_cols = ohe.get_feature_names_out(ohe_cols)
    encoded_df = pd.DataFrame(encoded_arr, columns=encoded_cols, index=raw_df.index)
    
    # Concatenate numerical + label-encoded columns with one-hot encoded columns
    # We drop ohe_cols and the dummy target Loan_Approved, but KEEP numerical_cols and Education_Level
    df_processed = pd.concat([raw_df.drop(columns=ohe_cols + ["Loan_Approved"]), encoded_df], axis=1)
    
    # 6. Feature Engineering (adding square and log terms)
    df_processed["DTI_Ratio_sq"] = df_processed["DTI_Ratio"] ** 2
    df_processed["Credit_Score_sq"] = df_processed["Credit_Score"] ** 2
    df_processed["Applicant_Income_log"] = np.log1p(df_processed["Applicant_Income"])
    
    # 7. Drop intermediate/unused columns (as in Notebook Cell 44)
    # The models were trained without 'Credit_Score' and 'DTI_Ratio' (and 'Applicant_ID')
    columns_to_drop = ["Credit_Score", "DTI_Ratio"]
    if "Applicant_ID" in df_processed.columns:
        columns_to_drop.append("Applicant_ID")
        
    X_inference = df_processed.drop(columns=columns_to_drop, errors='ignore')
    
    # 8. Reorder columns to match the scaler exactly
    scaler = assets['scaler']
    expected_features = list(scaler.feature_names_in_)
    X_inference = X_inference[expected_features]
    
    # 9. Scaling
    X_scaled = scaler.transform(X_inference)
    return X_scaled

# --- Interactive Visualizations using Plotly ---

def plot_missing_values(df):
    """Generates missing value overview chart."""
    missing = df.isnull().sum().reset_index()
    missing.columns = ['Feature', 'Missing Count']
    missing = missing[missing['Missing Count'] > 0]
    
    if missing.empty:
        fig = px.bar(
            x=["No Missing Values"], y=[0],
            labels={'x': 'Status', 'y': 'Count'},
            title="Missing Values Summary (All Clear! 🎉)"
        )
        fig.update_layout(template="plotly_white", colorscale_discrete=["#2E8B57"])
        return fig
        
    fig = px.bar(
        missing, x='Feature', y='Missing Count',
        title="Missing Values per Feature",
        color='Missing Count',
        color_continuous_scale=px.colors.sequential.Sunsetdark
    )
    fig.update_layout(template="plotly_white")
    return fig

def plot_class_distribution(df):
    """Generates pie chart for target class balance."""
    class_cnt = df['Loan_Approved'].value_counts().reset_index()
    class_cnt.columns = ['Loan Approved', 'Count']
    
    fig = px.pie(
        class_cnt, values='Count', names='Loan Approved',
        color='Loan Approved',
        color_discrete_map={'Yes': '#2E8B57', 'No': '#EF4444', 'No Value': '#E2E8F0'},
        hole=0.4,
        title="Loan Approval Ratio (Class Distribution)"
    )
    fig.update_traces(textinfo='percent+label', pull=[0.05, 0])
    fig.update_layout(template="plotly_white")
    return fig

def plot_correlation_heatmap(df):
    """Generates correlation heatmap for numeric features."""
    # Process numeric columns like the notebook
    num_cols = df.select_dtypes(include=["number"]).copy()
    if "Applicant_ID" in num_cols.columns:
        num_cols = num_cols.drop(columns=["Applicant_ID"])
        
    corr = num_cols.corr()
    
    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale='RdBu_r',
        title="Numeric Features Correlation Matrix"
    )
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

def plot_model_comparison(metrics_df):
    """Generates comparison chart for algorithms."""
    melted = metrics_df.melt(id_vars='Model', var_name='Metric', value_name='Value')
    
    fig = px.bar(
        melted, x='Model', y='Value', color='Metric',
        barmode='group',
        color_discrete_sequence=['#0F4C81', '#2E8B57', '#FFD166', '#EF4444'],
        title="Model Performance Metrics Comparison",
        text_auto=".3f"
    )
    fig.update_layout(
        template="plotly_white",
        yaxis=dict(range=[0.5, 1.0]),
        legend_title="Evaluation Metric"
    )
    return fig

def plot_education_vs_loan(df):
    """Generates education level vs loan approval histogram."""
    fig = px.histogram(
        df, x="Education_Level", color="Loan_Approved", 
        title="Education Level vs Loan Approval", barmode="group",
        color_discrete_map={'Yes': '#2E8B57', 'No': '#EF4444'}
    )
    fig.update_layout(
        template="plotly_white",
        xaxis_title="Education Level",
        yaxis_title="Count",
        legend_title="Loan Approved"
    )
    return fig

def plot_property_vs_loan(df):
    """Generates property location vs loan approval histogram."""
    fig = px.histogram(
        df, x="Property_Area", color="Loan_Approved",
        title="Property Location vs Loan Approval", barmode="group",
        color_discrete_map={'Yes': '#2E8B57', 'No': '#EF4444'}
    )
    fig.update_layout(
        template="plotly_white",
        xaxis_title="Property Area",
        yaxis_title="Count",
        legend_title="Loan Approved"
    )
    return fig

def plot_income_vs_loan(df):
    """Generates applicant income boxplot by approval status."""
    fig = px.box(
        df, x="Loan_Approved", y="Applicant_Income", color="Loan_Approved",
        title="Applicant Income vs Loan Approval Status",
        color_discrete_map={'Yes': '#2E8B57', 'No': '#EF4444'}
    )
    fig.update_layout(
        template="plotly_white",
        xaxis_title="Loan Approved",
        yaxis_title="Applicant Income ($)",
        showlegend=False
    )
    return fig

