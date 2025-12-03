import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report
import seaborn as sns
import matplotlib.pyplot as plt
from fpdf import FPDF
import os

# Load the dataset
df = pd.read_csv("augmented_diabetes_prediction_dataset.csv")

# Encode categorical variables
categorical_columns = [
    'Gender', 'Family_History', 'Insulin_Usage', 'Oral_Medication_Usage',
    'History_of_Heart_Disease', 'ECG_Abnormality', 'Presence_of_Diabetic_Retinopathy',
    'Macular_Edema', 'Heart_Disease_Progression', 'Nephropathy_Progression',
    'Kidney_Function_Deterioration', 'Eye_Condition_Progression'
]

label_encoders = {}
for col in categorical_columns:
    label_encoders[col] = LabelEncoder()
    df[col] = label_encoders[col].fit_transform(df[col])

# Define and scale the features
common_features = ['Gender', 'Age', 'Family_History', 'BMI', 'Insulin_Usage', 'Oral_Medication_Usage']
scaler = StandardScaler()
X_common = df[common_features]
scaler.fit(X_common)

# Load pre-trained models
xgb_heart = joblib.load("xgb_heart_common_features.pkl")
xgb_kidney = joblib.load("xgb_kidney_common_features.pkl")
xgb_eye = joblib.load("xgb_eye_common_features.pkl")

# Streamlit app
st.title("Disease Progression Prediction and Visualization")

# General user inputs
name = st.text_input("Name")
age = st.number_input("Age", min_value=0, max_value=120, value=25)
gender = st.selectbox("Gender", ["Male", "Female"])
disease = st.selectbox(
    "Select Disease",
    ["Heart Disease Progression", "Nephropathy Progression", "Eye Condition Progression"]
)
bmi = st.slider("BMI", 10, 50, 25)
family_history = st.selectbox("Family History of Diabetes", ["Yes", "No"])
insulin_usage = st.selectbox("Insulin Usage", ["Yes", "No"])
oral_medication_usage = st.selectbox("Oral Medication Usage", ["Yes", "No"])

# Disease-specific inputs
if disease == "Heart Disease Progression":
    st.subheader("Heart Disease Specific Inputs")
    ecg_abnormality = st.selectbox("ECG Abnormality", ["Yes", "No"])
    history_of_heart_disease = st.selectbox("History of Heart Disease", ["Yes", "No"])

elif disease == "Nephropathy Progression":
    st.subheader("Nephropathy Specific Inputs")
    kidney_function_deterioration = st.selectbox("Kidney Function Deterioration", ["Yes", "No"])
    nephropathy_stage = st.slider("Stage of Nephropathy (1-5)", 1, 5, 3)

elif disease == "Eye Condition Progression":
    st.subheader("Eye Condition Specific Inputs")
    presence_of_diabetic_retinopathy = st.selectbox("Presence of Diabetic Retinopathy", ["Yes", "No"])
    macular_edema = st.selectbox("Macular Edema", ["Yes", "No"])

# Prepare features for prediction
input_data = {
    "Gender": 1 if gender == "Male" else 0,
    "Age": age,
    "Family_History": 1 if family_history == "Yes" else 0,
    "BMI": bmi,
    "Insulin_Usage": 1 if insulin_usage == "Yes" else 0,
    "Oral_Medication_Usage": 1 if oral_medication_usage == "Yes" else 0,
}

# Add disease-specific features
if disease == "Heart Disease Progression":
    input_data["ECG_Abnormality"] = 1 if ecg_abnormality == "Yes" else 0
    input_data["History_of_Heart_Disease"] = 1 if history_of_heart_disease == "Yes" else 0

elif disease == "Nephropathy Progression":
    input_data["Kidney_Function_Deterioration"] = 1 if kidney_function_deterioration == "Yes" else 0
    input_data["Nephropathy_Stage"] = nephropathy_stage

elif disease == "Eye Condition Progression":
    input_data["Presence_of_Diabetic_Retinopathy"] = 1 if presence_of_diabetic_retinopathy == "Yes" else 0
    input_data["Macular_Edema"] = 1 if macular_edema == "Yes" else 0

# Convert input_data to DataFrame
input_data_df = pd.DataFrame([input_data])

# Standardize common features
input_data_scaled = scaler.transform(input_data_df[common_features])


if st.button("Generate Report"):
    if disease == "Heart Disease Progression":
        predicted_class = xgb_heart.predict(input_data_scaled)
        probability = xgb_heart.predict_proba(input_data_scaled)[0][predicted_class[0]]
    elif disease == "Nephropathy Progression":
        predicted_class = xgb_kidney.predict(input_data_scaled)
        probability = xgb_kidney.predict_proba(input_data_scaled)[0][predicted_class[0]]
    elif disease == "Eye Condition Progression":
        predicted_class = xgb_eye.predict(input_data_scaled)
        probability = xgb_eye.predict_proba(input_data_scaled)[0][predicted_class[0]]

    risk = "High Risk" if predicted_class[0] == 1 else "Low Risk"

    # Create the PDF report
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt="Disease Progression Prediction Report", ln=True, align="C")
    pdf.ln(10)
    pdf.cell(200, 10, f"Name: {name}", ln=True)
    pdf.cell(200, 10, f"Age: {age}", ln=True)
    pdf.cell(200, 10, f"Gender: {gender}", ln=True)
    pdf.cell(200, 10, f"Disease: {disease}", ln=True)
    pdf.cell(200, 10, f"Predicted Outcome: {risk}", ln=True)
    pdf.cell(200, 10, f"Model Score (Probability): {probability:.2f}", ln=True)

    # Display results
    st.subheader("Prediction Report")
    st.write(f"Name: {name}")
    st.write(f"Age: {age}")
    st.write(f"Gender: {gender}")
    st.write(f"Disease: {disease}")

    risk = "High Risk" if predicted_class[0] == 1 else "Low Risk"
    st.write(f"Predicted Outcome: {risk}")
    st.write(f"Model Score (Probability): {probability:.2f}")

    # Save the PDF to the current working directory
    pdf_output_path = os.path.join(os.getcwd(), "disease_report.pdf")
    pdf.output(pdf_output_path)

    # Provide download link
    st.write("Download your report:")
    st.download_button(
        label="Download PDF Report",
        data=open(pdf_output_path, "rb").read(),
        file_name="disease_prediction_report.pdf",
        mime="application/pdf"
    )

    # Visualizations

    # Pair plot for Heart Disease Progression
    st.subheader('Heart Disease Progression - Pair Plot')
    sns.pairplot(df, vars=['Age', 'BMI', 'HbA1c_Level', 'Fasting_Blood_Glucose'],
                 hue='Heart_Disease_Progression', palette='Set2')
    st.pyplot()

    # Pair plot for Nephropathy Progression
    st.subheader('Nephropathy Progression - Pair Plot')
    sns.pairplot(df, vars=['Age', 'BMI', 'HbA1c_Level', 'Fasting_Blood_Glucose'],
                 hue='Nephropathy_Progression', palette='Set3')
    st.pyplot()

    # Pair plot for Eye Condition Progression
    st.subheader('Eye Condition Progression - Pair Plot')
    sns.pairplot(df, vars=['Age', 'BMI', 'HbA1c_Level', 'Fasting_Blood_Glucose'],
                 hue='Eye_Condition_Progression', palette='Set1')
    st.pyplot()

    # Countplot for Heart Disease Progression
    st.subheader('Heart Disease Progression Count')
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Heart_Disease_Progression', data=df, palette='Set2')
    plt.title('Heart Disease Progression Count')
    st.pyplot()

    # Countplot for Nephropathy Progression
    st.subheader('Nephropathy Progression Count')
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Nephropathy_Progression', data=df, palette='Set3')
    plt.title('Nephropathy Progression Count')
    st.pyplot()

    # Countplot for Eye Condition Progression
    st.subheader('Eye Condition Progression Count')
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Eye_Condition_Progression', data=df, palette='Set1')
    plt.title('Eye Condition Progression Count')
    st.pyplot()
