"""
dashboard.py
------------
Purpose:
    An interactive web dashboard built with Streamlit.
    This is the "Dashboard Creation" deliverable for the Data Science
    category of the internship.

How to run this file (do this on YOUR computer, in VS Code's terminal):
    1. Make sure you installed the requirements:
           pip install -r requirements.txt
    2. Make sure you have already run, in this order:
           python src/generate_dataset.py
           python src/data_cleaning.py
           python src/prediction_model.py
       (dashboard.py needs the cleaned data + saved models these create)
    3. Then run:
           streamlit run src/dashboard.py
    4. Streamlit will open a new tab in your browser automatically
       (usually at http://localhost:8501). Take your screenshot from there!

What this dashboard shows:
    - Filters (sidebar) to slice the dataset by gender / parental education
    - Key summary metrics (average score, pass rate, etc.)
    - Interactive charts
    - A "Predict a new student" form that uses the trained ML models
"""

import streamlit as st
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# Page configuration (must be the first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Tracker",
    page_icon="🎓",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Load data & models (cached so it doesn't reload on every click)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data/student_data_cleaned.csv")


@st.cache_resource
def load_models():
    reg_model = joblib.load("models/score_regression_model.joblib")
    clf_model = joblib.load("models/pass_fail_classifier.joblib")
    encoders = joblib.load("models/label_encoders.joblib")
    return reg_model, clf_model, encoders


df = load_data()
reg_model, clf_model, encoders = load_models()

# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
st.sidebar.title("🎓 Filters")
gender_filter = st.sidebar.multiselect(
    "Gender", options=df["gender"].unique(), default=list(df["gender"].unique())
)
edu_filter = st.sidebar.multiselect(
    "Parental Education",
    options=df["parental_education"].unique(),
    default=list(df["parental_education"].unique()),
)

filtered_df = df[
    df["gender"].isin(gender_filter) & df["parental_education"].isin(edu_filter)
]

# ---------------------------------------------------------------------------
# Header + key metrics
# ---------------------------------------------------------------------------
st.title("🎓 Student Performance Tracker Dashboard")
st.markdown("An interactive tool to explore student performance data and "
            "predict outcomes for new students.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Students", len(filtered_df))
col2.metric("Average Final Score", f"{filtered_df['final_score'].mean():.1f}")
col3.metric("Pass Rate",
            f"{(filtered_df['pass_fail'] == 'Pass').mean() * 100:.1f}%")
col4.metric("Average Attendance",
            f"{filtered_df['attendance_percentage'].mean():.1f}%")

st.divider()

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("Final Score Distribution")
    fig, ax = plt.subplots()
    sns.histplot(filtered_df["final_score"], bins=20, kde=True, ax=ax)
    st.pyplot(fig)

with chart_col2:
    st.subheader("Pass vs Fail Count")
    fig, ax = plt.subplots()
    sns.countplot(x="pass_fail", data=filtered_df, ax=ax)
    st.pyplot(fig)

st.subheader("Study Hours vs Final Score")
fig, ax = plt.subplots()
sns.scatterplot(x="study_hours_per_day", y="final_score", hue="pass_fail",
                 data=filtered_df, ax=ax)
st.pyplot(fig)

st.subheader("Filtered Data Table")
st.dataframe(filtered_df, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Live Prediction Form
# ---------------------------------------------------------------------------
st.subheader("🔮 Predict a New Student's Performance")
st.markdown("Fill in the details below and click **Predict** to see the "
            "estimated final score and pass/fail outcome.")

with st.form("prediction_form"):
    p_col1, p_col2, p_col3, p_col4 = st.columns(4)

    age = p_col1.number_input("Age", min_value=14, max_value=20, value=16)
    study_hours = p_col2.slider("Study Hours per Day", 0.0, 10.0, 3.5)
    attendance = p_col3.slider("Attendance %", 0.0, 100.0, 80.0)
    previous_score = p_col4.slider("Previous Score", 0.0, 100.0, 65.0)

    p_col5, p_col6, p_col7, p_col8 = st.columns(4)
    gender = p_col5.selectbox("Gender", options=df["gender"].unique())
    extracurricular = p_col6.selectbox("Extracurricular Activities",
                                        options=df["extracurricular_activities"].unique())
    parental_edu = p_col7.selectbox("Parental Education",
                                     options=df["parental_education"].unique())
    internet = p_col8.selectbox("Internet Access",
                                 options=df["internet_access"].unique())

    submitted = st.form_submit_button("Predict")

if submitted:
    input_row = pd.DataFrame([{
        "age": age,
        "study_hours_per_day": study_hours,
        "attendance_percentage": attendance,
        "previous_score": previous_score,
        "gender": encoders["gender"].transform([gender])[0],
        "extracurricular_activities": encoders["extracurricular_activities"].transform([extracurricular])[0],
        "parental_education": encoders["parental_education"].transform([parental_edu])[0],
        "internet_access": encoders["internet_access"].transform([internet])[0],
    }])

    predicted_score = reg_model.predict(input_row)[0]
    predicted_pass = clf_model.predict(input_row)[0]

    result_col1, result_col2 = st.columns(2)
    result_col1.metric("Predicted Final Score", f"{predicted_score:.1f} / 100")
    result_col2.metric("Predicted Result", "Pass ✅" if predicted_pass == 1 else "Fail ❌")
