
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
from sklearn.metrics import classification_report

st.title("Edited vs Genuine Image Classification")
st.write("A Machine Learning-Based Image Forgery Detection System")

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

st.header("Upload Test Dataset")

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

    st.header("Select Classification Model")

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

    st.header("Model Evaluation Results")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", f"{accuracy:.4f}")
    col2.metric("AUC", f"{auc:.4f}")
    col3.metric("Precision", f"{precision:.4f}")

    col4, col5, col6 = st.columns(3)

    col4.metric("Recall", f"{recall:.4f}")
    col5.metric("F1 Score", f"{f1:.4f}")
    col6.metric("MCC", f"{mcc:.4f}")
    st.header("Confusion Matrix")
    cm = confusion_matrix(y_actual, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=["Actual Genuine", "Actual Edited"],
        columns=["Predicted Genuine", "Predicted Edited"]
    )
    st.dataframe(cm_df)
    st.header("Classification Report")

    report = classification_report(
        y_actual,
        y_pred,
        target_names=["Genuine", "Edited"],
        output_dict=True,
        zero_division=0
        )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(report_df.round(4))
    st.header("Comparison of All ML Models")

    comparison_df = pd.read_csv("results/model_comparison.csv")

    st.dataframe(
        comparison_df.round(4),
        use_container_width=True
    )