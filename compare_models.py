
import json
import numpy as np

from train_authors import train_trial

DATA_NAME = "caco2_wang"
SEEDS = [1, 2, 3, 4, 5]

BEST_FILE = "pso_best_Caco2_Wang_20261120_170430.json"

# Load the exact PSO configuration
with open(BEST_FILE, "r") as f:
    best_hp = json.load(f)["settings"]

print("Loaded configuration:", BEST_FILE)
print("Hyperparameters:", best_hp)


# Evaluate both models
baseline_scores = []
pso_scores = []

for seed in SEEDS:

    baseline = train_trial(
        DATA_NAME, seed, {}, score_on="test"
    )

    pso = train_trial(
        DATA_NAME, seed, best_hp, score_on="test"
    )

    baseline_scores.append(float(baseline))
    pso_scores.append(float(pso))

    print(
        f"Seed {seed}: "
        f"Baseline={baseline:.6f} | "
        f"PSO={pso:.6f} | "
        f"Difference={pso-baseline:+.6f}"
    )


# Calculate statistics
baseline_mean = np.mean(baseline_scores)
baseline_std = np.std(baseline_scores, ddof=1)

pso_mean = np.mean(pso_scores)
pso_std = np.std(pso_scores, ddof=1)

differences = np.array(pso_scores) - np.array(baseline_scores)

improvement = (
    (baseline_mean - pso_mean) / baseline_mean
) * 100


# Final results
print("\n========== FINAL COMPARISON ==========")

print("Baseline scores:", baseline_scores)
print("PSO scores:", pso_scores)

print(f"\nBaseline: {baseline_mean:.5f} +/- {baseline_std:.5f}")
print(f"PSO:      {pso_mean:.5f} +/- {pso_std:.5f}")

print(
    f"Paired difference: "
    f"{np.mean(differences):+.5f} +/- "
    f"{np.std(differences, ddof=1):.5f}"
)

print(f"MAE reduction: {improvement:.2f}%")

print("======================================")
