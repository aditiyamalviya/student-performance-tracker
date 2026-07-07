"""
data_cleaning.py
-----------------
Purpose:
    Load the RAW dataset (data/student_data_raw.csv), clean it, and save a
    CLEAN version to data/student_data_cleaned.csv

    Cleaning steps performed:
    1. Remove exact duplicate rows
    2. Handle missing values (numeric -> fill with column median,
       categorical -> fill with column mode i.e. most frequent value)
    3. Fix data types (make sure numeric columns are actually numbers)
    4. Remove impossible/invalid values (e.g. attendance > 100 or < 0)
    5. Standardize text columns (trim spaces, fix capitalization)
    6. Save a short cleaning summary/log to outputs/cleaning_report.txt
"""

import pandas as pd

RAW_PATH = "data/student_data_raw.csv"
CLEAN_PATH = "data/student_data_cleaned.csv"
REPORT_PATH = "outputs/cleaning_report.txt"

report_lines = []


def log(msg):
    """Small helper: print to console AND remember the line for the report file."""
    print(msg)
    report_lines.append(msg)


# ---------------------------------------------------------------------------
# STEP 1: Load the raw data
# ---------------------------------------------------------------------------
df = pd.read_csv(RAW_PATH)
log(f"Loaded raw data: {df.shape[0]} rows, {df.shape[1]} columns")

# ---------------------------------------------------------------------------
# STEP 2: Remove duplicate rows
# ---------------------------------------------------------------------------
before = len(df)
df = df.drop_duplicates()
after = len(df)
log(f"Removed {before - after} duplicate rows (rows before={before}, after={after})")

# ---------------------------------------------------------------------------
# STEP 3: Standardize text columns (remove extra spaces, fix casing)
# ---------------------------------------------------------------------------
text_columns = ["name", "gender", "extracurricular_activities",
                 "parental_education", "internet_access", "pass_fail"]
for col in text_columns:
    df[col] = df[col].astype(str).str.strip().str.title()

log("Standardized text columns (trimmed spaces, consistent capitalization)")

# ---------------------------------------------------------------------------
# STEP 4: Handle missing values
# ---------------------------------------------------------------------------
missing_before = df.isnull().sum()
log("\nMissing values BEFORE cleaning:")
log(str(missing_before[missing_before > 0]))

numeric_cols_with_na = ["attendance_percentage", "previous_score"]
for col in numeric_cols_with_na:
    median_value = df[col].median()
    df[col] = df[col].fillna(median_value)
    log(f"Filled missing values in '{col}' with median = {median_value:.2f}")

categorical_cols_with_na = ["parental_education"]
for col in categorical_cols_with_na:
    mode_value = df[col].mode()[0]
    df[col] = df[col].fillna(mode_value)
    log(f"Filled missing values in '{col}' with mode = '{mode_value}'")

missing_after = df.isnull().sum().sum()
log(f"\nTotal missing values AFTER cleaning: {missing_after}")

# ---------------------------------------------------------------------------
# STEP 5: Remove/clip impossible values
# ---------------------------------------------------------------------------
df["attendance_percentage"] = df["attendance_percentage"].clip(0, 100)
df["previous_score"] = df["previous_score"].clip(0, 100)
df["final_score"] = df["final_score"].clip(0, 100)
df["study_hours_per_day"] = df["study_hours_per_day"].clip(0, 24)
log("Clipped out-of-range numeric values to valid limits (0-100 / 0-24 hrs)")

# ---------------------------------------------------------------------------
# STEP 6: Correct data types
# ---------------------------------------------------------------------------
numeric_cols = ["age", "study_hours_per_day", "attendance_percentage",
                 "previous_score", "final_score"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

log("Confirmed correct numeric data types for numeric columns")

# ---------------------------------------------------------------------------
# STEP 7: Final sanity check + Save
# ---------------------------------------------------------------------------
log(f"\nFinal cleaned dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")

df.to_csv(CLEAN_PATH, index=False)
log(f"Cleaned dataset saved to: {CLEAN_PATH}")

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(report_lines))

print(f"\nCleaning report saved to: {REPORT_PATH}")
