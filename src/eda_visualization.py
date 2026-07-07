"""
eda_visualization.py
---------------------
Purpose:
    Perform Exploratory Data Analysis (EDA) on the CLEANED dataset and
    save a set of charts as PNG images inside outputs/screenshots/.

    These images are meant to be embedded in your README.md and
    documentation as "Output Images" / "Screenshots".

Charts created:
    1. final_score_distribution.png   - Histogram of final scores
    2. pass_fail_count.png            - Bar chart of Pass vs Fail counts
    3. study_hours_vs_score.png       - Scatter plot: study hours vs score
    4. attendance_vs_score.png        - Scatter plot: attendance vs score
    5. correlation_heatmap.png        - Heatmap of correlations between
                                         numeric columns
    6. avg_score_by_parental_education.png - Bar chart
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # allows saving images without needing a display screen
import matplotlib.pyplot as plt
import seaborn as sns

CLEAN_PATH = "data/student_data_cleaned.csv"
OUT_DIR = "outputs/screenshots"

sns.set_style("whitegrid")

df = pd.read_csv(CLEAN_PATH)
print(f"Loaded cleaned data for EDA: {df.shape[0]} rows")

# ---------------------------------------------------------------------------
# Chart 1: Distribution of final scores
# ---------------------------------------------------------------------------
plt.figure(figsize=(8, 5))
sns.histplot(df["final_score"], bins=20, kde=True, color="#4C72B0")
plt.title("Distribution of Final Scores")
plt.xlabel("Final Score")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/final_score_distribution.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------------
# Chart 2: Pass vs Fail counts
# ---------------------------------------------------------------------------
plt.figure(figsize=(6, 5))
sns.countplot(x="pass_fail", data=df, hue="pass_fail",
              palette={"Pass": "#55A868", "Fail": "#C44E52"}, legend=False)
plt.title("Pass vs Fail Count")
plt.xlabel("Result")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/pass_fail_count.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------------
# Chart 3: Study hours vs Final score
# ---------------------------------------------------------------------------
plt.figure(figsize=(8, 5))
sns.scatterplot(x="study_hours_per_day", y="final_score", hue="pass_fail",
                 data=df, palette={"Pass": "#55A868", "Fail": "#C44E52"}, alpha=0.7)
plt.title("Study Hours per Day vs Final Score")
plt.xlabel("Study Hours per Day")
plt.ylabel("Final Score")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/study_hours_vs_score.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------------
# Chart 4: Attendance vs Final score
# ---------------------------------------------------------------------------
plt.figure(figsize=(8, 5))
sns.scatterplot(x="attendance_percentage", y="final_score", hue="pass_fail",
                 data=df, palette={"Pass": "#55A868", "Fail": "#C44E52"}, alpha=0.7)
plt.title("Attendance % vs Final Score")
plt.xlabel("Attendance (%)")
plt.ylabel("Final Score")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/attendance_vs_score.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------------
# Chart 5: Correlation heatmap (numeric columns only)
# ---------------------------------------------------------------------------
numeric_df = df.select_dtypes(include="number")
plt.figure(figsize=(8, 6))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap of Numeric Features")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/correlation_heatmap.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------------
# Chart 6: Average final score by parental education
# ---------------------------------------------------------------------------
avg_by_edu = df.groupby("parental_education")["final_score"].mean().sort_values()
plt.figure(figsize=(7, 5))
avg_by_edu.plot(kind="barh", color="#8172B2")
plt.title("Average Final Score by Parental Education Level")
plt.xlabel("Average Final Score")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/avg_score_by_parental_education.png", dpi=150)
plt.close()

print(f"All charts saved successfully inside: {OUT_DIR}/")
print("Files created:")
print(" - final_score_distribution.png")
print(" - pass_fail_count.png")
print(" - study_hours_vs_score.png")
print(" - attendance_vs_score.png")
print(" - correlation_heatmap.png")
print(" - avg_score_by_parental_education.png")
