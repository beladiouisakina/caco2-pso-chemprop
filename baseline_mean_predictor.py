import os
import numpy as np
import pandas as pd

DATA_DIR = "authors_run/data/mine/caco2_wang"
SEEDS = [1, 2, 3, 4, 5]

test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
results = []

for seed in SEEDS:
    train_path = os.path.join(DATA_DIR, str(seed), "train.csv")
    train_df = pd.read_csv(train_path)

    mean_y = train_df["Y"].mean()
    mae = np.mean(np.abs(test_df["Y"] - mean_y))

    results.append({"seed": seed, "train_mean": mean_y, "test_mae": mae})
    print(f"Seed {seed}: MAE = {mae:.4f}")

df = pd.DataFrame(results)
print(f"\nMean MAE: {df['test_mae'].mean():.4f}")
print(f"Sample SD: {df['test_mae'].std(ddof=1):.4f}")

df.to_csv("baseline_results.csv", index=False)
print("Saved to baseline_results.csv")