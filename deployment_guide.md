# Production Deployment Guide 🚀

This guide outlines the complete process to deploy the **CreditWise Loan Approval Prediction System** onto Streamlit Community Cloud, Render, and Hugging Face Spaces.

---

## ⛅ 1. Streamlit Community Cloud (Recommended & Free)

Streamlit Community Cloud is the easiest way to deploy Streamlit apps directly from a GitHub repository.

### Prerequisites:
1. A [GitHub account](https://github.com).
2. A [Streamlit Community Cloud account](https://share.streamlit.io) (linked to your GitHub).

### Step-by-Step Instructions:

#### Step 1: Upload the Project to GitHub
1. Create a new public or private repository on GitHub named `CreditWise-Loan-System`.
2. Push all the workspace project files (excluding your `venv` folder) to your repository:
   ```bash
   git init
   git add .
   # Create a .gitignore to exclude virtual environments
   echo venv/ >> .gitignore
   echo .ipynb_checkpoints/ >> .gitignore
   git commit -m "Initial commit for CreditWise"
   git branch -M main
   git remote add origin https://github.com/<your-username>/CreditWise-Loan-System.git
   git push -u origin main
   ```
   *Make sure all `.pkl` model files are pushed to your repository.*

#### Step 2: Deploy on Streamlit Cloud
1. Log into [Streamlit Community Cloud](https://share.streamlit.io).
2. Click the **"New app"** button.
3. Select your repository: `<your-username>/CreditWise-Loan-System`.
4. Choose the branch: `main`.
5. Set the Main file path: `app.py`.
6. Click **"Deploy!"**.
Your app will be live at `https://<your-app-name>.streamlit.app/` in 1-2 minutes!

---

## 📦 2. Render Deployment

Render allows hosting Streamlit apps as web services.

### Step-by-Step Instructions:

1. Log in to [Render](https://render.com).
2. Click **"New +"** and select **"Web Service"**.
3. Connect your GitHub repository containing the CreditWise files.
4. Set the following configuration settings:
   * **Name**: `creditwise-loan-system`
   * **Region**: Choose closest to your audience (e.g., US Oregon)
   * **Language**: `Python` or `Python 3`
   * **Branch**: `main`
   * **Build Command**: 
     ```bash
     pip install --upgrade pip && pip install -r requirements.txt
     ```
   * **Start Command**: 
     ```bash
     streamlit run app.py --server.port $PORT --server.address 0.0.0.0
     ```
   * **Instance Type**: Select the **"Free"** instance plan.
5. Expand **"Advanced"** and add an Environment Variable if you wish to lock Python versions:
   * Key: `PYTHON_VERSION`, Value: `3.10.12` (or your local environment python version)
6. Click **"Deploy Web Service"**.
Render will build the container, install requirements, and run the server.

---

## 🤗 3. Hugging Face Spaces

Hugging Face Spaces is an excellent, free host for ML showcases.

### Step-by-Step Instructions:

#### Step 1: Create a Space
1. Log into [Hugging Face](https://huggingface.co).
2. Go to **Spaces** -> **"Create new Space"**.
3. Configure your Space:
   * **Space Name**: `CreditWise-Loan-System`
   * **License**: `mit`
   * **SDK**: Select **"Streamlit"**.
   * **Space Hardware**: Choose **"CPU Basic"** (Free tier).
   * **Visibility**: Public (so others can interact).
4. Click **"Create Space"**.

#### Step 2: Add Files via Git LFS
Since pickle files can sometimes exceed standard git upload limits, Hugging Face recommends using Git LFS (Large File Storage):
1. Clone the Space repository to your local PC:
   ```bash
   git clone https://huggingface.co/spaces/<your-hf-username>/CreditWise-Loan-System
   cd CreditWise-Loan-System
   ```
2. Copy all your project files into this directory.
3. Track your model pickle files using Git LFS:
   ```bash
   git lfs install
   git lfs track "*.pkl"
   git add .gitattributes
   ```
4. Commit and push the project:
   ```bash
   git add .
   git commit -m "Deploying CreditWise Streamlit app"
   git push origin main
   ```
Hugging Face will automatically detect the changes, build the space, and serve your app.
Your app will be live at: `https://huggingface.co/spaces/<your-hf-username>/CreditWise-Loan-System`.
