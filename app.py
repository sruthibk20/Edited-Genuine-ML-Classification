
import streamlit as st
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef
)
from sklearn.metrics import confusion_matrix
st.set_page_config(
    page_title="Edited vs Genuine Classifier",
    page_icon="🔍",
    layout="wide"
)
st.markdown("""
<style>
    .stApp {
        background-color: #0E1117;
        color: #F0F2F6;
    }

    [data-testid="stHeader"] {
        background-color: #0E1117;
    }

    [data-testid="stSidebar"] {
        background-color: #161B22;
    }

    h1, h2, h3 {
        color: #58A6FF !important;
    }

    p, label, span {
        color: #F0F2F6;
    }

    [data-testid="stMetric"] {
        background-color: #161B22;
        border: 1px solid #30363D;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stFileUploader"] {
        background-color: #161B22;
        border: 1px dashed #58A6FF;
        border-radius: 12px;
        padding: 15px;
    }
    [data-testid="stSelectbox"] > div > div {
    background-color: #161B22;
    border: 1px solid #30363D;
    border-radius: 10px;
    color: #F0F2F6;
}

    [data-testid="stSelectbox"] label {
    color: #58A6FF;
    font-weight: 600;
}
    [data-testid="stDataFrame"] {
        border: 1px solid #30363D;
        border-radius: 10px;
    }
    /* Table styling */
[data-testid="stDataFrame"] {
    background-color: #161B22;
    border: 1px solid #30363D;
    border-radius: 12px;
    overflow: hidden;
}

/* Success messages */
[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Section spacing */
h2 {
    margin-top: 25px;
    margin-bottom: 18px;
}
</style>
""", unsafe_allow_html=True)
from sklearn.metrics import classification_report

st.markdown("""
<div style="
    background: linear-gradient(135deg, #161B22, #1F3A5F);
    padding: 30px;
    border-radius: 15px;
    border-left: 5px solid #58A6FF;
    margin-bottom: 30px;
">
    <h1 style="color: #58A6FF; margin-bottom: 8px;">
        🔍 Edited vs Genuine Image Classification
    </h1>
    <p style="color: #C9D1D9; font-size: 18px; margin: 0;">
        Machine Learning-Based Image Forgery Detection System
    </p>
    <p style="color: #8B949E; font-size: 14px; margin-top: 12px;">
        Compare five machine learning algorithms using image-based features.
    </p>
</div>
""", unsafe_allow_html=True)

lr_model = joblib.load("models/logistic_regression_model.pkl")
dt_model = joblib.load("models/decision_tree_model.pkl")
kn_model = joblib.load("models/k_nearest_neighbors_model.pkl")
gnb_model = joblib.load("models/gaussian_nb_model.pkl")
svm_model = joblib.load("models/svm_model.pkl")
scaler = joblib.load("models/scaler.pkl")

models = {
    "Logistic Regression": lr_model,
    "Decision Tree": dt_model,
    "K-Nearest Neighbors": kn_model,
    "Gaussian Naive Bayes": gnb_model,
    "Support Vector Machine": svm_model
}

st.markdown("""
<h2 style="color:#58A6FF;">📂 Upload Test Dataset</h2>
<p style="color:#8B949E; font-size:15px;">
Upload your labelled CSV file containing the 22 extracted image features
and the target label column.
</p>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Upload your test CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    test_df = pd.read_csv(uploaded_file)
    required_columns = list(scaler.feature_names_in_) + ["label"]
    missing_columns = [
        col for col in required_columns
        if col not in test_df.columns
    ]

    if missing_columns:
        st.error(f"Invalid CSV! Missing required columns: {missing_columns}")
        st.stop()

    st.success("File uploaded successfully!")

    st.write("Dataset Preview")
    st.dataframe(test_df.head())

    st.markdown("""
<h2 style="color:#58A6FF;">⚙️ Select Classification Model</h2>
""", unsafe_allow_html=True)
    model_name = st.selectbox(
        "Choose a Machine Learning Model",
        list(models.keys())
    )

    st.write("Selected Model:", model_name)

    selected_model = models[model_name]
    
    if not test_df["label"].isin([0, 1]).all():
        st.error("Invalid labels! The label column must contain only 0 (Genuine) or 1 (Edited).")
        st.stop()
    X_uploaded = test_df.drop("label", axis=1)
    y_actual = test_df["label"]
    X_uploaded = X_uploaded.apply(pd.to_numeric, errors="coerce")
    if X_uploaded.isnull().any().any():
        st.error("Invalid data! All feature columns must contain numeric values.")
        st.stop()
    X_scaled = scaler.transform(X_uploaded)
    y_pred = selected_model.predict(X_scaled)
    y_prob = selected_model.predict_proba(X_scaled)[:, 1]

    accuracy = accuracy_score(y_actual, y_pred)
    precision = precision_score(y_actual, y_pred, zero_division=0)
    recall = recall_score(y_actual, y_pred, zero_division=0)
    f1 = f1_score(y_actual, y_pred, zero_division=0)
    auc = roc_auc_score(y_actual, y_prob)
    mcc = matthews_corrcoef(y_actual, y_pred)

    st.markdown("""
<h2 style="color:#58A6FF;">📊 Model Evaluation Results</h2>
""", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", f"{accuracy:.4f}")
    col2.metric("AUC", f"{auc:.4f}")
    col3.metric("Precision", f"{precision:.4f}")

    col4, col5, col6 = st.columns(3)

    col4.metric("Recall", f"{recall:.4f}")
    col5.metric("F1 Score", f"{f1:.4f}")
    col6.metric("MCC", f"{mcc:.4f}")
    st.markdown("## 🧩 Confusion Matrix", unsafe_allow_html=True)
    cm = confusion_matrix(y_actual, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=["Actual Genuine", "Actual Edited"],
        columns=["Predicted Genuine", "Predicted Edited"]
    )
    st.dataframe(cm_df)
    st.markdown("## 📋 Classification Report", unsafe_allow_html=True)

    report = classification_report(
        y_actual,
        y_pred,
        target_names=["Genuine", "Edited"],
        output_dict=True,
        zero_division=0
        )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(report_df.round(4))
    st.markdown("## 🏆 Comparison of All ML Models", unsafe_allow_html=True)

    comparison_df = pd.read_csv("results/model_comparison.csv")

    st.dataframe(
        comparison_df.round(4),
        use_container_width=True
    )