"""
run_pipeline.py
----------------
Purpose:
    A convenience script that runs the ENTIRE project pipeline in the
    correct order with a single command:

        python src/run_pipeline.py

    Steps executed:
        1. generate_dataset.py   -> creates data/student_data_raw.csv
        2. data_cleaning.py      -> creates data/student_data_cleaned.csv
        3. eda_visualization.py  -> creates chart images
        4. prediction_model.py   -> trains + saves the ML models

    NOTE: This does NOT launch the Streamlit dashboard, because dashboards
    run as a live web server, not a normal script. Launch it separately
    using:
        streamlit run src/dashboard.py
"""

import subprocess
import sys

steps = [
    ("Generating dataset", "src/generate_dataset.py"),
    ("Cleaning data", "src/data_cleaning.py"),
    ("Creating visualizations", "src/eda_visualization.py"),
    ("Training prediction models", "src/prediction_model.py"),
]

for description, script in steps:
    print("\n" + "=" * 70)
    print(f"STEP: {description} ({script})")
    print("=" * 70)
    result = subprocess.run([sys.executable, script])
    if result.returncode != 0:
        print(f"\n Pipeline stopped because '{script}' failed.")
        sys.exit(1)

print("\n" + "=" * 70)
print("✅ PIPELINE COMPLETE! Check the data/, models/, and outputs/ folders.")
print("To launch the interactive dashboard, run: streamlit run src/dashboard.py")
print("=" * 70)
