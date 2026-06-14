import os
import joblib
import streamlit as st

@st.cache_resource
def load_ml_assets():
    """
    Loads all trained model files, scaling tools, imputers, and categorical encoders.
    Caches the results to prevent reloading on every Streamlit script execution.
    """
    assets = {}
    
    # Define paths to all serialized components
    paths = {
        'log_model': 'log_model.pkl',
        'knn_model': 'knn_model.pkl',
        'nb_model': 'nb_model.pkl',
        'scaler': 'scaler.pkl',
        'ohe': 'ohe.pkl',
        'le_edu': 'le_edu.pkl',
        'le_loan': 'le_loan.pkl',
        'num_imp': 'num_imp.pkl',
        'cat_imp': 'cat_imp.pkl'
    }
    
    for key, filename in paths.items():
        if os.path.exists(filename):
            try:
                assets[key] = joblib.load(filename)
            except Exception as e:
                st.error(f"Error loading {filename}: {e}")
                assets[key] = None
        else:
            # Fallback for paths in case of folder structure differences in deployment
            alternative_path = os.path.join(os.path.dirname(__file__), filename)
            if os.path.exists(alternative_path):
                assets[key] = joblib.load(alternative_path)
            else:
                st.warning(f"Serialized asset file '{filename}' was not found.")
                assets[key] = None
                
    return assets

def get_model(model_name):
    """
    Returns the selected model by name.
    """
    assets = load_ml_assets()
    if model_name == "Logistic Regression":
        return assets.get('log_model')
    elif model_name == "K-Nearest Neighbors (KNN)":
        return assets.get('knn_model')
    elif model_name == "Naive Bayes":
        return assets.get('nb_model')
    return None
