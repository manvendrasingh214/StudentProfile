from py_compile import main

import streamlit as st 
import pandas as pd
import joblib

model = joblib.load("student_stress_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Student Stress Level Prediction")

st.write("Enter the student's details below to predict the stress level")

Student_type = st.selectbox("Student Type",["School","College","Working_Student"])

sleep_hours = st.number_input("Sleep Hours",min_value=0.0,max_value=12.0,step=7.0)

study_hours = st.number_input("Study Hours",min_value=0.0,max_value=15.0,step=4.0)

social_media = st.number_input("Social Media",min_value=0.0,max_value=15.0,step=2.0)

Attendance = st.number_input("Attendance",min_value=0.0,max_value=100.0,step=80.0)

Exam_pressure = st.slider("Exam Pressure",0,10,5)

Family_support = st.slider("Family Support",0,10,5)

Student_type_map = {"School":0,"College":1,"Working_Student":2}
Student_type = Student_type_map[Student_type]

if st.button("Predict"):
    new_student = pd.DataFrame({
        "Student_Type": [Student_type],
        "Sleep_Hours": [sleep_hours],
        "Study_Hours": [study_hours],
        "Social_Media_Hours": [social_media],
        "Attendance": [Attendance],
        "Exam_Pressure": [Exam_pressure],
        "Family_Support": [Family_support]
    })

    new_student_scaled = scaler.transform(new_student)
    prediction = model.predict(new_student_scaled)
    probability = model.predict_proba(new_student_scaled)

    if prediction[0] == 1:
        st.success("High Stress Level.")
    else:
        st.warning("Low Stress Level.")
