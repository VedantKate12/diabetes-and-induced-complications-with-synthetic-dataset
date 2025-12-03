import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
import warnings

warnings.filterwarnings("ignore")

# --- Data Loading and Preprocessing --- #
def load_data(filepath, target_columns):
    df = pd.read_csv(filepath)

    for col in df.columns:
        if df[col].dtype == 'object':
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    if categorical_cols:
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])

    X = df.drop(columns=target_columns)
    y = df[target_columns]

    scaler = StandardScaler()
    X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    return train_test_split(X, y, test_size=0.2, random_state=42), X.columns

# --- Model Training and Evaluation --- #
def train_multilabel_model(model, X_train, y_train, X_test, y_test):
    multi_label_model = MultiOutputClassifier(model)
    multi_label_model.fit(X_train, y_train)
    y_pred = multi_label_model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    return multi_label_model, acc, y_pred

# --- XGBoost Hyperparameter Tuning --- #
def tune_xgboost(X_train, y_train):
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [5, 8],
        'learning_rate': [0.01, 0.1]
    }

    grid_search = GridSearchCV(XGBClassifier(use_label_encoder=False, eval_metric='logloss'), 
                               param_grid, scoring='accuracy', cv=3, n_jobs=-1)
    grid_search.fit(X_train, y_train)
    return grid_search.best_estimator_

# --- Predictive Analytics Summary (Dummy Data for Visualization) --- #
def predictive_analytics_summary():
    summary = pd.DataFrame({
        "Metric": ["Predicted Cases", "Patient Risk Score", "Forecast Accuracy", "Intervention Success"],
        "Value": ["12", "89.5%", "91.3%", "82.7%"],
        "Description": [
            "Expected diabetes-related anomalies in 24 hours",
            "Average current risk score across patients",
            "Model’s accuracy based on historical data",
            "Percentage of prevented or improved cases"
        ]
    })
    return summary

# --- Foot Ulcer Prediction (Placeholder Logic) --- #
def predict_foot_ulcer(data):
    # This function is a placeholder, replace with actual logic later
    ulcer_risk = np.random.choice(["Low", "Moderate", "High"], len(data))
    return pd.DataFrame({"Patient ID": data.index, "Foot Ulcer Risk": ulcer_risk})

# --- Streamlit App --- #
st.set_page_config(page_title="HealthPredict.ai", layout="wide")
st.title("🧠 HealthPredict.ai - Predictive Analytics Dashboard")

uploaded_file = st.sidebar.file_uploader("Upload Patient CSV File", type=["csv"])

if uploaded_file:
    target_columns = ["Diabetes", "Alzheimer", "Pancreatic_Disease", "Autoimmune_Disorders", "Respiratory_Disease"]
    filepath = uploaded_file
    (X_train, X_test, y_train, y_test), feature_names = load_data(filepath, target_columns)

    # Model Training with Best Model (Tuned XGBoost)
    best_model = tune_xgboost(X_train, y_train)
    trained_model, accuracy, y_pred = train_multilabel_model(best_model, X_train, y_train, X_test, y_test)

    st.success(f"Model Trained Successfully with Accuracy: {accuracy:.2f}")

    # Predictive Analytics Summary
    st.header("1. Predictive Analytics Summary")
    st.dataframe(predictive_analytics_summary(), use_container_width=True)

    # Disease Impact Timeline
    st.header("2. Disease Impact Timeline")
    st.dataframe(pd.DataFrame({
        "Severity": ["Critical", "Warning", "Critical", "Warning"],
        "Time to Onset": ["~3h 10m", "~6h 20m", "~2h 50m", "~5h 00m"],
        "Condition": ["Respiratory Disease Risk", "Pancreatic Function Fluctuation",
                      "Autoimmune Trigger", "Early Liver Enzyme Spike"],
        "Notes": ["HbA1c > 8.5%", "Glucose variability", "CRP or ANA spike", "ALT or AST elevated"]
    }), use_container_width=True)

    # Recent Anomalies
    st.header("3. Recent Anomalies")
    st.dataframe(pd.DataFrame({
        "Patient ID": ["DPT-102", "DPT-087", "DPT-120", "DPT-099"],
        "Risk Factor": ["HbA1c 9.2%", "Autoimmune History", "ALT 80 U/L", "Pancreatic Enzymes"],
        "Anomaly Type": ["Respiratory Rate Spike", "Immune Marker Surge", "Liver Function Anomaly", "Beta-cell Dysfunction"],
        "Detection Time": ["15 min ago", "35 min ago", "1 hour ago", "25 min ago"],
        "Severity": ["Critical", "Warning", "Investigating", "Critical"]
    }), use_container_width=True)

    # Alert Configuration
    st.header("4. Alert Configuration")
    st.dataframe(pd.DataFrame({
        "Parameter": ["Blood Glucose Threshold", "HbA1c Threshold", "ALT Threshold", "CRP Threshold", "Notification Channels", "Threshold Percentile"],
        "Value": ["200 mg/dL", "8.5%", "60 U/L", "10 mg/L", "Email, SMS", "95th, 99th"],
        "Notes": ["", "", "For liver enzyme alert", "Immune response indicator", "Webhook not enabled", "Used for alert sensitivity"]
    }), use_container_width=True)

    # Alert Policy
    st.header("5. Alert Policy")
    st.dataframe(pd.DataFrame({
        "Policy Name": ["Respiratory Risk Alert", "Autoimmune Spike", "Liver Stress Detection", "Pancreatic Risk Warning"],
        "Trigger Condition": ["Breathing rate > 25/min + glucose >180 mg/dL", "CRP or ANA markers > 90th percentile", "ALT or AST > threshold for 3 hrs", "Glucose variability > 50 mg/dL in 2 hours"],
        "Severity": ["Critical", "Warning", "Critical", "Warning"]
    }), use_container_width=True)

    # Analytics Summary
    st.header("6. Analytics Summary")
    st.dataframe(pd.DataFrame({
        "Metric": ["Alert Frequency", "Mean Time to Acknowledge", "Mean Time to Intervention", "False Positive Rate"],
        "Improvement/Change": ["18 (+4)", "10 mins", "26 mins (6 min improvement)", "7.1% (2.1% improvement)"]
    }), use_container_width=True)

    # Foot Ulcer Prediction
    st.header("🦶 Foot Ulcer Risk Assessment")
    ulcer_df = predict_foot_ulcer(X_test)
    st.dataframe(ulcer_df)

else:
    st.info("Please upload a patient dataset CSV to begin analysis.")
