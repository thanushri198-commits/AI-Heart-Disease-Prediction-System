import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import time

st.set_page_config(page_title="Advanced Heart Risk AI", page_icon="❤️", layout="wide")
st.title("❤️ Advanced AI Heart Disease Prediction System")

# Load dataset
data = pd.read_csv("heart.csv")
X = data.drop("target", axis=1)
y = data["target"]

# Train model
model = RandomForestClassifier()
model.fit(X, y)

st.subheader("Enter Patient Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 1, 120, 50)
    sex = st.selectbox("Sex (1=Male,0=Female)", [1,0])
    cp = st.slider("Chest Pain (0-3)", 0, 3, 1)
    trestbps = st.number_input("Resting BP", 80, 200, 120)
    chol = st.number_input("Cholesterol", 100, 600, 200)
    fbs = st.selectbox("Fasting Sugar >120", [1,0])
    restecg = st.slider("Rest ECG (0-2)", 0, 2, 1)
    thalach = st.number_input("Max Heart Rate", 60, 220, 150)
    exang = st.selectbox("Exercise Angina", [1,0])
    oldpeak = st.number_input("ST Depression", 0.0, 6.0, 1.0)
    slope = st.slider("Slope (0-2)", 0, 2, 1)
    ca = st.slider("Major Vessels (0-3)", 0, 3, 0)
    thal = st.slider("Thal (0-3)", 0, 3, 2)

with col2:
    bmi = st.number_input("BMI", 15.0, 40.0, 25.0)
    smoking = st.selectbox("Smoking", [1,0])
    alcohol = st.selectbox("Alcohol", [1,0])
    physical_activity = st.slider("Physical Activity (0-3)",0,3,2)
    stress = st.slider("Stress Level (1-10)",1,10,5)
    sleep = st.slider("Sleep Hours",0,12,7)
    ldl = st.number_input("LDL",50,250,140)
    hdl = st.number_input("HDL",20,100,50)
    triglycerides = st.number_input("Triglycerides",50,400,180)
    hba1c = st.number_input("HbA1c",4.0,10.0,5.5)
    oxygen = st.number_input("Oxygen Level",80,100,98)
    pulse = st.number_input("Pulse Rate",50,150,80)
    anxiety = st.slider("Anxiety Level",1,10,5)
    junk_food = st.slider("Junk Food Frequency",0,5,2)
    water_intake = st.slider("Water Intake (Liters)",0,5,2)
    family_history = st.selectbox("Family History", [1,0])
    genetic_risk = st.selectbox("Genetic Risk", [1,0])

if st.button("🔍 Predict Risk"):

    input_data = np.array([[age,sex,cp,trestbps,chol,fbs,restecg,thalach,
                            exang,oldpeak,slope,ca,thal,
                            bmi,smoking,alcohol,physical_activity,
                            stress,sleep,ldl,hdl,triglycerides,
                            hba1c,oxygen,pulse,anxiety,junk_food,
                            water_intake,family_history,genetic_risk]])

    probability = model.predict_proba(input_data)[0][1] * 100

    st.subheader(f"❤️ Risk Percentage: {probability:.2f}%")
    st.progress(int(probability))

    # Choose heart type
    heart_symbol = "❤️" if probability < 60 else "💔"  # <60 = not very high risk, >=60 high risk

    # Floating heart animation
    for i in range(5):
        st.markdown(f"""
        <div style='font-size:80px;text-align:center;margin-top:{i*20}px;'>{heart_symbol*3}</div>
        """, unsafe_allow_html=True)
        time.sleep(0.4)

    # Risk messages
    if probability < 30:
        st.success("🟢 LOW RISK ✅ Keep maintaining healthy lifestyle!")
    elif probability < 60:
        st.warning("🟡 MODERATE RISK ⚠ Improve diet & exercise.")
    else:
        st.error("🔴 HIGH RISK 🚨 Consult Cardiologist Immediately!")

    st.subheader(f"💚 Health Score: {100 - probability:.2f}/100")