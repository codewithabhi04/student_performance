
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------
# Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Student Performance AI",
    page_icon="📊",
    layout="wide"
)

# --------------------------------
# Load Trained ML Model
# --------------------------------

@st.cache_resource
def load_model():
    model_path = (
        Path(__file__).parent /
        "student_performance_model_v2.pkl"
    )

    if not model_path.exists():
        st.error("Model file not found!")
        st.stop()

    return joblib.load(model_path)


model = load_model()

# --------------------------------
# Dashboard Heading
# --------------------------------

st.title("📊 Student Performance Analytics")
st.subheader("Advanced Student Performance Analysis")

st.write(
    "Analyze student performance using advanced AI techniques "
    "and a trained Machine Learning model."
)

st.info(
    "Educational demonstration project using a dataset. "
    "Predictions are estimates, not guaranteed academic outcomes."
)

st.divider()

# --------------------------------
# Student Input Form
# --------------------------------

st.header("Enter Student Information")

with st.form("student_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        attendance = st.number_input(
            "Attendance (%)",
            min_value=0,
            max_value=100,
            value=85
        )

        study_hours = st.number_input(
            "Study Hours",
            min_value=0,
            max_value=10,
            value=4
        )

        previous_marks = st.number_input(
            "Previous Marks",
            min_value=0,
            max_value=100,
            value=70
        )

        assignment_score = st.number_input(
            "Assignment Score",
            min_value=0,
            max_value=100,
            value=80
        )

        sleep_hours = st.number_input(
            "Sleep Hours",
            min_value=0,
            max_value=24,
            value=7
        )

    with col2:

        revision_hours = st.number_input(
            "Revision Hours",
            min_value=0,
            max_value=24,
            value=2
        )

        participation = st.number_input(
            "Class Participation (1-10)",
            min_value=1,
            max_value=10,
            value=8
        )

        internet_access = st.selectbox(
            "Internet Access",
            ["Yes", "No"]
        )

        extracurricular = st.selectbox(
            "Extracurricular Activity",
            ["Yes", "No"]
        )

        stress_effect = st.selectbox(
            "Stress Level",
            ["Low", "Medium", "High"]
        )

    submitted = st.form_submit_button(
        "🚀 Predict Student Performance",
        use_container_width=True
    )

# --------------------------------
# Prediction Section
# --------------------------------

if submitted:

    # Create student DataFrame

    new_student = pd.DataFrame([{

        "Attendance": attendance,
        "Study_Hours": study_hours,
        "Previous Marks": previous_marks,
        "Assignment Scores": assignment_score,
        "Sleep_Hours": sleep_hours,
        "Revision_Hours": revision_hours,
        "Class_Participation": participation,
        "Internet_Access": internet_access,
        "Extracurricular": extracurricular,
        "Stress_Level": stress_effect

    }])

    try:

        # Predict final marks

        prediction = float(model.predict(new_student)[0])

        # --------------------------------
        # Prediction Results
        # --------------------------------

        st.divider()

        st.header("📈 Prediction Results")

        st.metric(
            label="Estimated Final Marks",
            value=f"{prediction:.2f}"
        )

        # --------------------------------
        # Performance Category
        # --------------------------------

        if prediction >= 85:
            category = "Excellent"

        elif prediction >= 70:
            category = "Good"

        elif prediction >= 50:
            category = "Average"

        else:
            category = "Needs Improvement"

        st.success(
            f"Illustrative Performance Category: {category}"
        )

        st.caption(
            "This category uses example thresholds, "
            "not a separately trained classification model."
        )

        # --------------------------------
        # Student Recommendations
        # --------------------------------

        st.subheader("🎯 Student Recommendations")

        suggestions = []

        if attendance < 75:
            suggestions.append("Improve attendance.")

        if study_hours < 2:
            suggestions.append("Increase daily study time.")

        if revision_hours < 1:
            suggestions.append("Do regular revision.")

        if stress_effect == "High":
            suggestions.append("Consider stress management support.")

        if sleep_hours < 6:
            suggestions.append("Improve your sleep routine.")

        if suggestions:

            for suggestion in suggestions:
                st.warning(suggestion)

        else:

            st.success("Maintain your current routine!")

        # --------------------------------
        # Student Input Summary
        # --------------------------------

        st.subheader("📋 Student Input Summary")

        st.dataframe(
            new_student,
            use_container_width=True
        )

        # --------------------------------
        # Download Prediction Report
        # --------------------------------

        report = new_student.copy()

        report["Predicted Final Marks"] = prediction
        report["Illustrative_Category"] = category
        report["Suggestions"] = ", ".join(suggestions)

        csv_data = report.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download Student Report",
            data=csv_data,
            file_name="student_prediction_report.csv",
            mime="text/csv",
            use_container_width=True
        )

    except Exception as e:

        st.error(
            f"Prediction Error: {e}"
        )

# --------------------------------
# Footer
# --------------------------------

st.divider()

st.caption(
    "Student Performance Analytics | Machine Learning Project"
)
