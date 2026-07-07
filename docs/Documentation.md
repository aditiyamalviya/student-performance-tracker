# Project Documentation — Student Performance Tracker

## 1. Objective

The goal of this project is to build a data analytics pipeline that helps
teachers/institutions **track, understand, and predict student academic
performance** using measurable factors such as study hours, attendance,
previous scores, and family background.

## 2. Dataset

Because this is an internship training project, a **synthetic (dummy) dataset**
of 500 students was generated programmatically (`src/generate_dataset.py`)
instead of downloading one, so that:

- The project runs fully offline, with no external downloads required.
- Every column is fully documented and under our control.
- Missing values and duplicate rows were **deliberately introduced** to
  give the Data Cleaning stage real, demonstrable work — this mirrors
  how real-world data almost always arrives messy.

You are free to swap this for a real dataset (e.g. from Kaggle's
"Student Performance" datasets or a Govt. education open-data portal) — just
keep the column names the same, or adjust the other scripts to match.

### Column Dictionary

| Column                        | Type        | Description                                     |
|-------------------------------|-------------|--------------------------------------------------|
| student_id                    | Text        | Unique ID for each student                       |
| name                          | Text        | Student's full name                              |
| gender                        | Category    | Male / Female                                    |
| age                            | Number      | Student's age (15–18)                            |
| study_hours_per_day           | Number      | Average hours studied per day                    |
| attendance_percentage         | Number      | % of classes attended                            |
| previous_score                | Number      | Score (0–100) from the previous exam/term        |
| extracurricular_activities    | Category    | Yes / No                                         |
| parental_education            | Category    | High School / Graduate / Post Graduate           |
| internet_access                | Category    | Yes / No — access to internet at home            |
| final_score                    | Number      | Target: final exam score (0–100)                 |
| pass_fail                      | Category    | Target: Pass if final_score >= 58, else Fail     |

## 3. Pipeline Overview

```
generate_dataset.py  →  data_cleaning.py  →  eda_visualization.py  →  prediction_model.py  →  dashboard.py
   (raw data)              (clean data)         (charts/insights)        (ML models)          (live app)
```

Run everything in one go with:
```bash
python src/run_pipeline.py
```

## 4. Data Cleaning Methodology (`src/data_cleaning.py`)

| Issue                          | How it was handled                                    |
|---------------------------------|--------------------------------------------------------|
| Duplicate rows                 | Removed using `drop_duplicates()`                      |
| Missing numeric values          | Filled with the column **median** (robust to outliers) |
| Missing categorical values      | Filled with the column **mode** (most frequent value)  |
| Inconsistent text casing/spaces | Standardized using `.str.strip().str.title()`          |
| Out-of-range values             | Clipped to valid bounds (e.g. attendance 0–100%)        |
| Wrong data types                | Forced numeric columns to numeric type                 |

A full text log of every cleaning action is saved to
`outputs/cleaning_report.txt` for transparency.

## 5. Exploratory Data Analysis (`src/eda_visualization.py`)

Six charts are generated to answer key questions:

1. **final_score_distribution.png** — Are most students scoring high, low, or average?
2. **pass_fail_count.png** — What proportion of students pass vs fail?
3. **study_hours_vs_score.png** — Does studying more actually correlate with a higher score?
4. **attendance_vs_score.png** — Does attending more classes correlate with a higher score?
5. **correlation_heatmap.png** — Which numeric features are most correlated with the final score?
6. **avg_score_by_parental_education.png** — Does parental education level relate to performance?

## 6. Predictive Modeling (`src/prediction_model.py`)

Two models are trained on an 80/20 train-test split:

### Model 1 — Linear Regression (predicts exact final score)
- **Input features:** age, study hours, attendance %, previous score, gender,
  extracurricular activities, parental education, internet access
- **Output:** predicted final_score (a continuous number, 0–100)
- **Evaluation metrics:** Mean Absolute Error (MAE) and R² score

### Model 2 — Random Forest Classifier (predicts Pass/Fail)
- Same input features as above
- **Output:** Pass or Fail
- **Evaluation metrics:** Accuracy, Precision, Recall, F1-score, and a
  Confusion Matrix

Both trained models are saved with `joblib` inside the `models/` folder so
they can be reloaded instantly by the dashboard without retraining.

## 7. Dashboard (`src/dashboard.py`)

An interactive **Streamlit** web app that lets a user:
- Filter the dataset by gender and parental education
- View live summary statistics and charts
- Enter a **new hypothetical student's details** and get an instant
  prediction of their expected score and pass/fail outcome

Run it with:
```bash
streamlit run src/dashboard.py
```

## 8. Key Results & Insights

- Study hours and attendance both show a **positive correlation** with
  final score (see `correlation_heatmap.png`).
- The regression model explains a meaningful portion of the variance in
  final scores (see MAE and R² in `outputs/model_metrics.txt`).
- The classifier's confusion matrix shows where it tends to make mistakes
  (e.g. borderline students near the pass/fail cutoff are hardest to classify).
- Feature importance analysis shows which factors the Random Forest relies
  on most heavily when predicting Pass/Fail (see `feature_importance.png`).

## 9. Possible Future Improvements

- Replace the synthetic dataset with a real, larger dataset for more
  robust conclusions.
- Try additional models (e.g. Gradient Boosting, XGBoost) and compare
  performance.
- Add authentication and a database backend so the dashboard can store
  real student records permanently.
- Deploy the dashboard publicly using Streamlit Community Cloud.
