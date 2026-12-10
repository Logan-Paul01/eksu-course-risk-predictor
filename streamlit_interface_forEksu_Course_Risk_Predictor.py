
from pathlib import Path
from datetime import datetime
import uuid  # for unique ID generation

import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="EKSU Course Risk Predictor",
    page_icon="📊"
)

st.title("📊 EKSU Course Risk Predictor")

# Paths are resolved relative to this script, so the app works from any
# current working directory and on any machine.
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "eksu_risk_model.joblib"
DATA_DIR = BASE_DIR / "data"
LOG_FILE = DATA_DIR / "prediction_log.csv"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

# Load the model
if not MODEL_PATH.exists():
    st.error(
        "Model file missing. Run AEksu_Course_Risk_Predictor_project.py first "
        f"to train it and save it to {MODEL_PATH}."
    )
else:
    model = load_model()

    st.header("📘 Course Info")
    course = st.text_input("Which course are you predicting? (e.g., MTH103)")
    gpa = st.number_input("Current GPA (enter 3.0 if no GPA yet)", 0.0, 5.0, 3.0, step=0.01)
    st.caption(
        "Note: course and GPA are saved with your prediction log, but the current "
        "model does not use them as inputs — it only uses the study-behaviour and "
        "academic-context fields below."
    )

    st.header("📚 Study Behaviour")
    study = st.slider("Study hours per week for this course", 0, 40, 10)
    sleep = st.slider("Average sleep hours per night", 4, 10, 6)
    phone = st.slider("Daily phone usage hours", 0, 12, 5)

    st.header("🎓 Academic Context")
    attendance = st.slider("Lecture attendance (1=poor, 5=excellent)", 1, 5, 3)
    difficulty = st.slider("Course difficulty perception (1=easy, 5=very difficult)", 1, 5, 3)
    stress = st.slider("Financial stress level (1=none, 5=extreme)", 1, 5, 3)

    if st.button("Predict Risk"):

        # Prepare features for prediction. Column names/order must match the
        # dataset the model was trained on. Course and GPA are intentionally
        # not included: the current model does not use them.
        X = pd.DataFrame([{
            "study_hours_week": study,
            "sleep_hours": sleep,
            "phone_usage_hours": phone,
            "attendance_level": attendance,
            "course_difficulty": difficulty,
            "financial_stress": stress,
        }])
        prob = model.predict_proba(X)[0][1]
        percentage = round(prob * 100, 2)

        # Show result
        st.subheader("📉 Probability of Failing This Course")
        st.metric("Failure Probability", f"{percentage}%")
        st.progress(prob)

        if prob < 0.30:
            st.success("Low Risk")
        elif prob < 0.60:
            st.warning("Moderate Risk")
        else:
            st.error("High Risk")

        # Generate unique ID for linking later
        prediction_id = str(uuid.uuid4())
        st.info(f"Your prediction ID (keep this to submit your result later): {prediction_id}")

        # Save prediction data with all features
        row = {
            "id": prediction_id,
            "timestamp": datetime.now(),
            "course": course,
            "gpa": gpa,
            "study_hours": study,
            "sleep_hours": sleep,
            "phone_hours": phone,
            "attendance": attendance,
            "difficulty": difficulty,
            "financial_stress": stress,
            "predicted_failure_prob": prob
        }

        df = pd.DataFrame([row])
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        if LOG_FILE.exists():
            df.to_csv(LOG_FILE, mode="a", header=False, index=False)
        else:
            df.to_csv(LOG_FILE, index=False)

        st.success(
            "Your prediction was saved locally to data/prediction_log.csv. "
            "Submitting it does not automatically retrain the model."
        )


