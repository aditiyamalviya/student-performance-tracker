"""
prediction_model.py
---------------------
Purpose:
    Build TWO machine learning models on the cleaned dataset:

    1. REGRESSION MODEL   -> predicts a student's exact final_score (0-100)
    2. CLASSIFICATION MODEL -> predicts whether a student will Pass or Fail

    Both models are evaluated and saved so they can be reused later
    (for example inside the Streamlit dashboard) without retraining.

Outputs created:
    - models/score_regression_model.joblib
    - models/pass_fail_classifier.joblib
    - outputs/model_metrics.txt
    - outputs/screenshots/actual_vs_predicted_score.png
    - outputs/screenshots/confusion_matrix.png
    - outputs/screenshots/feature_importance.png
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error, r2_score,
    accuracy_score, confusion_matrix, classification_report
)

CLEAN_PATH = "data/student_data_cleaned.csv"
METRICS_PATH = "outputs/model_metrics.txt"
SCREENSHOT_DIR = "outputs/screenshots"
MODELS_DIR = "models"

metrics_lines = []


def log(msg):
    print(msg)
    metrics_lines.append(msg)


# ---------------------------------------------------------------------------
# STEP 1: Load cleaned data
# ---------------------------------------------------------------------------
df = pd.read_csv(CLEAN_PATH)
log(f"Loaded cleaned dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# ---------------------------------------------------------------------------
# STEP 2: Encode categorical columns into numbers (models only understand numbers)
# ---------------------------------------------------------------------------
df_model = df.copy()
encoders = {}

categorical_cols = ["gender", "extracurricular_activities",
                     "parental_education", "internet_access"]

for col in categorical_cols:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col])
    encoders[col] = le  # remember the mapping so the dashboard can use it later

# Features used by BOTH models
feature_cols = [
    "age", "study_hours_per_day", "attendance_percentage", "previous_score",
    "gender", "extracurricular_activities", "parental_education", "internet_access"
]

X = df_model[feature_cols]

# ---------------------------------------------------------------------------
# STEP 3: REGRESSION MODEL -> predict exact final_score
# ---------------------------------------------------------------------------
y_reg = df_model["final_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

reg_model = LinearRegression()
reg_model.fit(X_train, y_train)
y_pred = reg_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

log("\n--- Regression Model (predicts final_score) ---")
log(f"Mean Absolute Error (MAE): {mae:.2f} points")
log(f"R-squared (R2) score: {r2:.3f}  (closer to 1.0 is better)")

# Plot: Actual vs Predicted scores
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred, alpha=0.6, color="#4C72B0")
plt.plot([0, 100], [0, 100], "r--", label="Perfect Prediction Line")
plt.xlabel("Actual Final Score")
plt.ylabel("Predicted Final Score")
plt.title("Actual vs Predicted Final Score (Regression Model)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{SCREENSHOT_DIR}/actual_vs_predicted_score.png", dpi=150)
plt.close()

joblib.dump(reg_model, f"{MODELS_DIR}/score_regression_model.joblib")
log(f"Saved regression model -> {MODELS_DIR}/score_regression_model.joblib")

# ---------------------------------------------------------------------------
# STEP 4: CLASSIFICATION MODEL -> predict Pass/Fail
# ---------------------------------------------------------------------------
y_clf = df_model["pass_fail"].map({"Pass": 1, "Fail": 0})

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X, y_clf, test_size=0.2, random_state=42, stratify=y_clf
)

clf_model = RandomForestClassifier(n_estimators=200, random_state=42)
clf_model.fit(X_train2, y_train2)
y_pred2 = clf_model.predict(X_test2)

acc = accuracy_score(y_test2, y_pred2)

log("\n--- Classification Model (predicts Pass/Fail) ---")
log(f"Accuracy: {acc * 100:.1f}%")
log("\nClassification Report:")
log(classification_report(y_test2, y_pred2, target_names=["Fail", "Pass"]))

# Plot: Confusion Matrix
cm = confusion_matrix(y_test2, y_pred2)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Fail", "Pass"], yticklabels=["Fail", "Pass"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix (Pass/Fail Classifier)")
plt.tight_layout()
plt.savefig(f"{SCREENSHOT_DIR}/confusion_matrix.png", dpi=150)
plt.close()

# Plot: Feature importance (which factors matter most for passing?)
importances = pd.Series(clf_model.feature_importances_, index=feature_cols)
importances = importances.sort_values()
plt.figure(figsize=(8, 6))
importances.plot(kind="barh", color="#55A868")
plt.title("Feature Importance for Predicting Pass/Fail")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig(f"{SCREENSHOT_DIR}/feature_importance.png", dpi=150)
plt.close()

joblib.dump(clf_model, f"{MODELS_DIR}/pass_fail_classifier.joblib")
joblib.dump(encoders, f"{MODELS_DIR}/label_encoders.joblib")
log(f"Saved classification model -> {MODELS_DIR}/pass_fail_classifier.joblib")

# ---------------------------------------------------------------------------
# STEP 5: Save all metrics to a text file
# ---------------------------------------------------------------------------
with open(METRICS_PATH, "w") as f:
    f.write("\n".join(metrics_lines))

print(f"\nAll model metrics saved to: {METRICS_PATH}")
