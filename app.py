import streamlit as st
import joblib
import numpy as np 
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Income Classification", page_icon="💼", layout="centered")
APP_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_artifacts():
    names = ["Income_Classification.pkl", "Scaler.pkl", "Model_Columns.pkl"]
    missing = [name for name in names if not (APP_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing model artifact(s): " + ", ".join(missing))
    return joblib.load(APP_DIR / names[0]), joblib.load(APP_DIR / names[1]), list(joblib.load(APP_DIR / names[2]))

try:
    model, scaler, model_columns = load_artifacts()
except Exception as exc:
    st.error("The income-classification model artifacts could not be loaded.")
    st.exception(exc)
    st.stop()

st.title("Income Classification App")

st.write("Please Enter the Following Details to Classify Income:")
st.warning("Educational demonstration only. The model uses demographic attributes, including race and sex, and may reproduce historical bias. Do not use it for employment, lending, insurance, or other consequential decisions.")

# Create input fields for user to enter data.
Age = st.number_input("Age", min_value = 0, step = 1)
Workclass = st.selectbox("Workclass", options = ["Private", "Self-emp-not-inc", "Self-emp-inc", "Federal-gov", "Local-gov", "State-gov", "Without-pay", "Never-worked"])
Final_Weight = st.number_input("Final Weight (fnlwgt)", min_value = 0.0, step = 100.0)
Education = st.selectbox("Education", options = ["Bachelors", "Some-college", "11th", "HS-grad", "Prof-school", "Assoc-acdm", "Assoc-voc", "9th", "7th-8th", "12th", "Masters", "1st-4th", "10th", "Doctorate", "5th-6th", "Preschool"])
Education_Num = st.number_input("Education Number (education-num)", min_value = 0, step = 1)
Marital_Status = st.selectbox("Marital Status", options = ["Married-civ spouse", "Divorced", "Never-married", "Separated", "Widowed", "Married-spouse-absent", "Married-AF-spouse"])
Occupation = st.selectbox("Occupation", options = ["Tech-support", "Craft-repair", "Other-service", "Sales", "Exec-managerial", "Prof-specialty", "Handlers-cleaners", "Machine-op-inspct", "Adm-clerical", "Farming-fishing", "Transport-moving", "Priv-house-serv", "Protective-serv", "Armed-Forces"])
Relationship = st.selectbox("Relationship", options = ["Wife", "Own-child", "Husband", "Not-in-family", "Other-relative", "Unmarried"])
Race = st.selectbox("Race", options = ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"])
Sex = st.selectbox("Sex", options = ["Male", "Female"])
Capital_Gain = st.number_input("Capital Gain", min_value = 0.0, step = 100.0)   
Capital_Loss = st.number_input("Capital Loss", min_value = 0.0, step = 100.0)   
Hours_Per_Week = st.number_input("Hours Per Week", min_value = 0, step = 1) 
Native_Country = st.selectbox("Native Country", options = ["United-States", "Cambodia", "England", "Puerto-Rico", "Canada", "Germany", "Outlying-US(Guam-USVI-etc)", "India", "Japan", "Greece", "South", "China", "Cuba", "Iran", "Honduras", "Philippines", "Italy", "Poland", "Jamaica", "Vietnam", "Mexico", "Portugal", "Ireland", "France", "Dominican-Republic", "Laos", "Ecuador", "Taiwan", "Haiti", "Columbia", "Hungary", "Guatemala", "Nicaragua", "Scotland", "Thailand"])

# When the user clicks the "Classify" button, make a classification using the model.
if st.button("Classify"):
    # 1. Create a dictionary of inputs (matching the RAW column names from your CSV)
    raw_data = {
        "age": Age,
        "workclass": Workclass,
        "fnlwgt": Final_Weight,
        "education": Education,
        "education-num": Education_Num,
        "marital-status": Marital_Status,
        "occupation": Occupation,
        "relationship": Relationship,
        "race": Race,
        "sex": Sex,
        "capital-gain": Capital_Gain,
        "capital-loss": Capital_Loss,
        "hours-per-week": Hours_Per_Week,
        "native-country": Native_Country
    }

    # Convert to DataFrame.
    df_input = pd.DataFrame([raw_data])

    # Feature Engineering: Create the Binary Flags.
    df_input["has_capital_gain"] = (df_input["capital-gain"] > 0).astype(int)
    df_input["has_capital_loss"] = (df_input["capital-loss"] > 0).astype(int)

    # Apply Log Transformation.
    df_input["fnlwgt"] = np.log1p(df_input["fnlwgt"])
    df_input["capital-gain"] = np.log1p(df_input["capital-gain"])
    df_input["capital-loss"] = np.log1p(df_input["capital-loss"])

    # One-Hot Encoding.
    df_encoded = pd.get_dummies(df_input)

    # Data Alignment. 
    # Reindex fills missing columns with 0 and ensures the order matches exactly what the model saw.
    df_final = df_encoded.reindex(columns = model_columns, fill_value = 0)

    # Scaling.
    # Scaler expects a 2D array, which df_final provides.
    df_scaled = scaler.transform(df_final)

    # Prediction.
    prediction = model.predict(df_scaled)
    st.subheader("Prediction Result:")
    positive_labels = {"1", ">50K", ">50K."}
    is_high_income = str(prediction[0]).strip() in positive_labels
    if is_high_income:
        st.success("Target Income: **>50K** 💰")
    else:
        st.info("Target Income: **<=50K** ⬇️")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(df_scaled)[0]
        positive_indices = [i for i, label in enumerate(model.classes_) if str(label).strip() in positive_labels]
        if positive_indices:
            st.write(f"Confidence for >50K: {float(probabilities[positive_indices[0]]) * 100:.2f}%")