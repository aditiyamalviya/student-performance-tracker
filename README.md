# 🎓 Student Performance Tracker

A complete data analytics & machine learning project that cleans, analyzes,
visualizes, and predicts student academic performance — including an
interactive dashboard.

---

## 📋 Internship Submission Details

> **⚠️ Fill in your own details below before submitting!**

| Field              | Value                        |
|--------------------|-------------------------------|
| **Intern ID**      | `<CITS6393>`       |
| **Full Name**      | `<Aditiya Malviya>`       |
| **No. of Weeks**   | `<4 Weeks>`               |
| **Project Name**   | Student Performance Tracker   |
| **Project Scope**  | A Data Science & Analytics project that performs data cleaning, exploratory data analysis (EDA), visualization, and machine learning (regression + classification) on student academic data, presented through an interactive Streamlit dashboard. |

---

## 📌 Project Overview

Schools and colleges collect a lot of information about students —
attendance, study habits, past scores — but rarely turn it into actionable
insight. **Student Performance Tracker** solves this by:

1. Cleaning messy, real-world-style student data
2. Visualizing trends (who is struggling, who is excelling, and why)
3. Predicting a student's **final score** and **pass/fail outcome** using
   Machine Learning
4. Presenting everything in an interactive, filterable dashboard

---

## 🗂️ Folder Structure

```
StudentPerformanceTracker/
│
├── data/
│   ├── student_data_raw.csv          # Generated dummy raw dataset (messy on purpose)
│   └── student_data_cleaned.csv      # Cleaned dataset (created after running data_cleaning.py)
│
├── src/
│   ├── generate_dataset.py           # Step 1: creates the raw dataset
│   ├── data_cleaning.py              # Step 2: cleans the raw dataset
│   ├── eda_visualization.py          # Step 3: creates charts/graphs
│   ├── prediction_model.py           # Step 4: trains ML models
│   ├── dashboard.py                  # Step 5: interactive Streamlit dashboard
│   └── run_pipeline.py               # Runs steps 1-4 all at once
│
├── models/                           # Saved trained ML models (.joblib files)
│
├── outputs/
│   ├── screenshots/                  # All chart images / output screenshots
│   ├── cleaning_report.txt           # Log of every cleaning step performed
│   └── model_metrics.txt             # Accuracy / error metrics of both ML models
│
├── docs/
│   └── Documentation.md              # Full technical documentation
│
├── requirements.txt                  # Python libraries needed
├── .gitignore
└── README.md                         # You are here
```

---

## 🛠️ Tech Stack

- **Python 3**
- **pandas / numpy** — data handling
- **matplotlib / seaborn** — data visualization
- **scikit-learn** — machine learning (Linear Regression + Random Forest)
- **joblib** — saving/loading trained models
- **Streamlit** — interactive web dashboard
- **VS Code** — development environment
- **Git & GitHub** — version control and submission

---

## 🚀 How to Run This Project (Step-by-Step)

> A **full beginner-friendly guide** (installing Python, VS Code, Git, and
> uploading to GitHub) is provided separately in `HOW_TO_SUBMIT.md` at the
> root of this repository. This section just covers running the code.

### 1. Clone or download this repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Create a virtual environment (recommended, optional)
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the full data pipeline (dataset → cleaning → EDA → ML models)
```bash
python src/run_pipeline.py
```
This single command will:
- Generate the dataset (`data/student_data_raw.csv`)
- Clean it (`data/student_data_cleaned.csv`)
- Create all charts inside `outputs/screenshots/`
- Train and save both ML models inside `models/`

### 5. Launch the interactive dashboard
```bash
streamlit run src/dashboard.py
```
Your browser will open automatically at `http://localhost:8501`.

---

## 📊 Sample Outputs / Screenshots

### Final Score Distribution
![Final Score Distribution](outputs/screenshots/final_score_distribution.png)

### Pass vs Fail Count
![Pass vs Fail Count](outputs/screenshots/pass_fail_count.png)

### Study Hours vs Final Score
![Study Hours vs Score](outputs/screenshots/study_hours_vs_score.png)

### Attendance vs Final Score
![Attendance vs Score](outputs/screenshots/attendance_vs_score.png)

### Correlation Heatmap
![Correlation Heatmap](outputs/screenshots/correlation_heatmap.png)

### Average Score by Parental Education
![Average Score by Parental Education](outputs/screenshots/avg_score_by_parental_education.png)

### Regression Model: Actual vs Predicted Score
![Actual vs Predicted](outputs/screenshots/actual_vs_predicted_score.png)

### Classification Model: Confusion Matrix
![Confusion Matrix](outputs/screenshots/confusion_matrix.png)

### Feature Importance
![Feature Importance](outputs/screenshots/feature_importance.png)

> 📌 **Note:** After you run `streamlit run src/dashboard.py` on your own
> machine, take a screenshot of the dashboard in your browser and save it as
> `outputs/screenshots/dashboard_view.png`, then add this line to the README:
> `![Dashboard](outputs/screenshots/dashboard_view.png)`

---

## 📈 Model Performance Summary

See `outputs/model_metrics.txt` for the full, up-to-date numbers after you
run the pipeline. As generated in this build:

- **Regression Model (final score prediction):** Mean Absolute Error ≈ 5 points, R² ≈ 0.63
- **Classification Model (pass/fail prediction):** Accuracy ≈ 79%

---

## 📄 Documentation

Full methodology, dataset dictionary, and design decisions are documented in
[`docs/Documentation.md`](docs/Documentation.md).

---