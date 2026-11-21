import numpy as np
import pandas as pd

np.random.seed(42)

years = [2022, 2023, 2024, 2025]
subjects = {
    "Math 1": {"base": 6.0, "weights": [0.90, 0.85, 0.95, 0.80]},
    "PSLB":   {"base": 10.0, "weights": [0.85, 0.90, 0.85, 0.85]},
    "BEE":    {"base": 7.5, "weights": [0.88, 0.82, 0.90, 0.85]},
}

rows = []
for year in years:
    for subj, cfg in subjects.items():
        for _ in range(100):  # 100 students per subject per year = 1,200 rows
            u1 = np.round(np.random.uniform(0, 15), 1)
            u2 = np.round(np.random.uniform(0, 15), 1)
            u3 = np.round(np.random.uniform(0, 15), 1)
            u4 = np.round(np.random.uniform(0, 15), 1)

            w = cfg["weights"]
            noise = np.random.normal(0, 3.0)
            score = cfg["base"] + (u1 * w[0]) + (u2 * w[1]) + (u3 * w[2]) + (u4 * w[3]) + noise
            score = int(np.clip(np.round(score), 0, 60))

            rows.append([year, subj, u1, u2, u3, u4, score])

df = pd.DataFrame(
    rows,
    columns=["Batch_Year", "Subject", "Unit1_Hours", "Unit2_Hours", "Unit3_Hours", "Unit4_Hours", "ETE_Score"]
)

df.to_csv("sem1_ete_data.csv", index=False)
print(f"Generated sem1_ete_data.csv with {len(df)} records.")