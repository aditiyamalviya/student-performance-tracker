"""
generate_dataset.py
--------------------
Purpose:
    This script CREATES a dummy/synthetic "raw" student performance dataset
    and saves it as data/student_data_raw.csv

    Why do we generate our own data instead of downloading one?
    - It lets the whole project run 100% offline.
    - We can control the columns so they match exactly what a
      "Student Performance Tracker" needs.
    - We can deliberately insert a few missing values and duplicate rows,
      so that the Data Cleaning step (data_cleaning.py) has real,
      demonstrable work to do -> this is exactly what internship
      evaluators like to see (Cleaning -> Visualization -> Analysis -> Model).

    NOTE: You are free to replace this file with a real dataset from
    Kaggle or a Govt Open Data portal later. Just make sure the column
    names match, or update the other scripts accordingly.
"""

import numpy as np
import pandas as pd

# Setting a "seed" makes the random numbers reproducible.
# Every time you run this script you will get the SAME data,
# which is useful for demos and screenshots.
np.random.seed(42)

# ---------------------------------------------------------------------------
# STEP 1: Decide how many student records we want
# ---------------------------------------------------------------------------
NUM_STUDENTS = 500

# ---------------------------------------------------------------------------
# STEP 2: Generate each column of data
# ---------------------------------------------------------------------------

student_ids = [f"STU{1000 + i}" for i in range(NUM_STUDENTS)]

first_names = ["Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh",
               "Ayaan", "Krishna", "Ishaan", "Ananya", "Diya", "Saanvi", "Aadhya",
               "Kiara", "Myra", "Aarohi", "Anika", "Navya", "Riya"]
last_names = ["Sharma", "Verma", "Gupta", "Iyer", "Reddy", "Nair", "Singh",
              "Patel", "Mishra", "Rao", "Das", "Chowdhury", "Joshi", "Kulkarni"]

names = [f"{np.random.choice(first_names)} {np.random.choice(last_names)}"
         for _ in range(NUM_STUDENTS)]

genders = np.random.choice(["Male", "Female"], size=NUM_STUDENTS, p=[0.52, 0.48])

ages = np.random.randint(15, 19, size=NUM_STUDENTS)  # high-school age range

# Study hours per day (0 to 10), most students cluster around 2-5 hours
study_hours = np.round(np.random.normal(loc=3.5, scale=1.5, size=NUM_STUDENTS), 1)
study_hours = np.clip(study_hours, 0, 10)

# Attendance percentage (some students have poor attendance)
attendance = np.round(np.random.normal(loc=82, scale=12, size=NUM_STUDENTS), 1)
attendance = np.clip(attendance, 40, 100)

# Score from the previous term/exam (0-100)
previous_score = np.round(np.random.normal(loc=65, scale=15, size=NUM_STUDENTS), 1)
previous_score = np.clip(previous_score, 0, 100)

extracurricular = np.random.choice(["Yes", "No"], size=NUM_STUDENTS, p=[0.4, 0.6])

parental_education = np.random.choice(
    ["High School", "Graduate", "Post Graduate"],
    size=NUM_STUDENTS, p=[0.4, 0.4, 0.2]
)

internet_access = np.random.choice(["Yes", "No"], size=NUM_STUDENTS, p=[0.75, 0.25])

# ---------------------------------------------------------------------------
# STEP 3: Create the FINAL SCORE using a simple weighted formula + noise.
# This is what makes the data "learnable" for our prediction model later:
# more study hours, better attendance and a good previous score should push
# the final score up.
# ---------------------------------------------------------------------------
noise = np.random.normal(0, 6, size=NUM_STUDENTS)

final_score = (
    0.35 * previous_score +
    0.30 * attendance +
    4.0 * study_hours +
    (extracurricular == "Yes") * 2.0 +
    (internet_access == "Yes") * 3.0 +
    noise
)
final_score = np.round(np.clip(final_score, 0, 100), 1)

# Pass/Fail label: pass if final_score >= 58
# (chosen so both classes have a reasonable number of students -
#  makes the classification model below more meaningful to evaluate)
pass_fail = np.where(final_score >= 58, "Pass", "Fail")

# ---------------------------------------------------------------------------
# STEP 4: Put everything into a single DataFrame (a table)
# ---------------------------------------------------------------------------
df = pd.DataFrame({
    "student_id": student_ids,
    "name": names,
    "gender": genders,
    "age": ages,
    "study_hours_per_day": study_hours,
    "attendance_percentage": attendance,
    "previous_score": previous_score,
    "extracurricular_activities": extracurricular,
    "parental_education": parental_education,
    "internet_access": internet_access,
    "final_score": final_score,
    "pass_fail": pass_fail,
})

# ---------------------------------------------------------------------------
# STEP 5: Intentionally mess up the data a little bit
# (real-world data is NEVER perfectly clean, so we simulate that here)
# ---------------------------------------------------------------------------

# 5a. Introduce some missing values in a few columns
for col in ["attendance_percentage", "previous_score", "parental_education"]:
    missing_idx = np.random.choice(df.index, size=15, replace=False)
    df.loc[missing_idx, col] = np.nan

# 5b. Duplicate a few rows (simulates accidental double data-entry)
duplicate_rows = df.sample(10, random_state=1)
df = pd.concat([df, duplicate_rows], ignore_index=True)

# 5c. Shuffle the rows so duplicates aren't obviously at the bottom
df = df.sample(frac=1, random_state=2).reset_index(drop=True)

# ---------------------------------------------------------------------------
# STEP 6: Save to CSV inside the data/ folder
# ---------------------------------------------------------------------------
output_path = "data/student_data_raw.csv"
df.to_csv(output_path, index=False)

print(f"Raw dataset created successfully -> {output_path}")
print(f"Total rows (including duplicates/missing values): {len(df)}")
print(df.head())
