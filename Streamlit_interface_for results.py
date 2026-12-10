
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd

# Paths are resolved relative to this script, so the app works from any
# current working directory and on any machine. This matches the predictor
# app, which writes to the same data/prediction_log.csv.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULT_LOG = DATA_DIR / "results_log.csv"
PREDICTION_LOG = DATA_DIR / "prediction_log.csv"

st.set_page_config(
    page_title="EKSU Course Result Submission",
    page_icon="📝"
)

st.title("📝 Submit Your Course Result")

st.write(
    "Enter the **Prediction ID** you received when you predicted your course risk, "
    "then submit your actual grade. Results are saved locally to "
    "data/results_log.csv; submitting a grade does not automatically retrain the model."
)

# Input fields
prediction_id = st.text_input("Enter your Prediction ID")
grade = st.selectbox("Actual Grade", ["Select", "A", "B", "C", "D", "E", "F"])

if st.button("Submit Result"):
    if not prediction_id:
        st.error("Please enter your Prediction ID.")
    elif grade == "Select":
        st.error("Please select a grade.")
    else:
        # Check if ID exists in prediction log
        if not PREDICTION_LOG.exists():
            st.error("No predictions have been logged yet. Please make a prediction first.")
        else:
            pred_df = pd.read_csv(PREDICTION_LOG)
            if 'id' not in pred_df.columns or prediction_id not in pred_df['id'].values:
                st.error("Prediction ID not found. Please check your ID and try again.")
            else:
                # Save the result linked to the prediction ID
                row = {
                    "id": prediction_id,
                    "timestamp": datetime.now(),
                    "grade": grade
                }
                df = pd.DataFrame([row])
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                if RESULT_LOG.exists():
                    df.to_csv(RESULT_LOG, mode="a", header=False, index=False)
                else:
                    df.to_csv(RESULT_LOG, index=False)

                st.success(f"Your result for Prediction ID {prediction_id} has been submitted successfully.")

