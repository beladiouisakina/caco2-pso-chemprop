
import numpy as np
import matplotlib.pyplot as plt

# Final results across seeds 1–5
baseline_scores = [
    0.3610583837, 0.2974269918, 0.3124867368,
    0.3221141301, 0.3624311282
]

pso_scores = [
    0.3206244915, 0.3303904715, 0.3068334405,
    0.3187756617, 0.3305055654
]

# Calculate statistics
means = [
    np.mean(baseline_scores),
    np.mean(pso_scores)
]

stds = [
    np.std(baseline_scores, ddof=1),
    np.std(pso_scores, ddof=1)
]

models = ["Default Model", "PSO-Optimised Model"]

# Create professional figure
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

fig.suptitle(
    "Performance Comparison: Default vs PSO-Optimised Model",
    fontsize=14,
    fontweight="bold",
    y=1.02
)

# Panel 1: Mean MAE
bars1 = axes[0].bar(
    models, means,
    width=0.55,
    yerr=stds,
    capsize=7
)

axes[0].set_title("Mean Test MAE", fontweight="bold")
axes[0].set_ylabel("MAE")
axes[0].set_ylim(0, 0.42)
axes[0].grid(axis="y", linestyle="--", alpha=0.35)
axes[0].set_axisbelow(True)

for bar, value in zip(bars1, means):
    axes[0].text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 0.035,
        f"{value:.5f}",
        ha="center",
        fontsize=10,
        fontweight="bold"
    )

# Panel 2: Standard deviation
bars2 = axes[1].bar(
    models, stds,
    width=0.55
)

axes[1].set_title("Standard Deviation Across Seeds", fontweight="bold")
axes[1].set_ylabel("Standard Deviation")
axes[1].set_ylim(0, 0.04)
axes[1].grid(axis="y", linestyle="--", alpha=0.35)
axes[1].set_axisbelow(True)

for bar, value in zip(bars2, stds):
    axes[1].text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 0.001,
        f"{value:.5f}",
        ha="center",
        fontsize=10,
        fontweight="bold"
    )

# Improve layout
for ax in axes:
    ax.tick_params(axis="x", labelrotation=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout()

plt.savefig(
    "model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
