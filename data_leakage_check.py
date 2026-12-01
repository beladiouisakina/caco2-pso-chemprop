

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

# ==========================================
# 1. DATASET DIRECTORY
# ==========================================

DATA_DIR = (
    Path(__file__).parent
    / 'authors_run'
    / 'data'
    / 'mine'
    / 'caco2_wang'
)

# ==========================================
# 2. LOAD SHARED TEST SET
# ==========================================

test_df = pd.read_csv(DATA_DIR / 'test.csv')

test_smiles = set(
    test_df['Drug'].dropna().astype(str)
)

n_test = len(test_smiles)

print(f"\nShared test molecules: {n_test}")


# ==========================================
# 3. CHECK DATA LEAKAGE
# ==========================================

results = []

for i in range(1, 6):

    folder = DATA_DIR / str(i)

    train_df = pd.read_csv(folder / 'train.csv')
    val_df = pd.read_csv(folder / 'val.csv')

    train_smiles = set(
        train_df['Drug'].dropna().astype(str)
    )

    val_smiles = set(
        val_df['Drug'].dropna().astype(str)
    )

    # Find overlapping molecules
    train_overlap = train_smiles & test_smiles
    val_overlap = val_smiles & test_smiles

    results.append({
        'Folder': i,
        'Training-Test Overlap': len(train_overlap),
        'Validation-Test Overlap': len(val_overlap),
        'Total Overlap': len(train_overlap) + len(val_overlap)
    })


# ==========================================
# 4. DISPLAY RESULTS TABLE
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== DATA LEAKAGE CHECK ==========")
print(results_df.to_string(index=False))
print("========================================")

# Save numerical results
results_df.to_csv(
    DATA_DIR / 'overlap_results.csv',
    index=False
)


# ==========================================
# 5. CREATE PROFESSIONAL VISUALISATION
# ==========================================

passed = sum(
    1 for result in results
    if result['Total Overlap'] == 0
)

fig, ax = plt.subplots(figsize=(10, 5.8))

fig.patch.set_facecolor('#F7F9FC')
ax.set_facecolor('#F7F9FC')

ax.set_xlim(0, 10)
ax.set_ylim(0, 8)
ax.axis('off')


# Title
fig.text(
    0.5, 0.94,
    'TEST SET INDEPENDENCE AUDIT',
    ha='center',
    fontsize=17,
    fontweight='bold',
    color='#172B4D'
)

fig.text(
    0.5, 0.895,
    'Molecular overlap between the shared test set and five data splits',
    ha='center',
    fontsize=10,
    color='#62748A'
)


# Summary box
summary_color = '#E4F3EF' if passed == 5 else '#FCE8E6'
summary_text_color = '#176B59' if passed == 5 else '#B42318'

summary_box = FancyBboxPatch(
    (2.65, 7.05),
    4.7,
    0.55,
    boxstyle='round,pad=0.12',
    facecolor=summary_color,
    edgecolor='none'
)

ax.add_patch(summary_box)

ax.text(
    5, 7.32,
    f'{passed}/5 splits with no detected overlap',
    ha='center',
    va='center',
    fontsize=12,
    fontweight='bold',
    color=summary_text_color
)


# Column headings
ax.text(
    1.1, 6.35,
    'DATA SPLIT',
    fontsize=9,
    fontweight='bold',
    color='#62748A'
)

ax.text(
    4.4, 6.35,
    'TRAINING vs TEST',
    fontsize=9,
    fontweight='bold',
    color='#62748A',
    ha='center'
)

ax.text(
    7.7, 6.35,
    'VALIDATION vs TEST',
    fontsize=9,
    fontweight='bold',
    color='#62748A',
    ha='center'
)


# Draw results for each folder
for i, result in enumerate(results):

    y = 5.65 - i * 0.95

    ax.text(
        1.1,
        y,
        f"Split {result['Folder']}",
        fontsize=11,
        fontweight='bold',
        color='#172B4D',
        va='center'
    )

    comparisons = [
        result['Training-Test Overlap'],
        result['Validation-Test Overlap']
    ]

    x_positions = [3.2, 6.5]

    for x, count in zip(x_positions, comparisons):

        percentage = (
            count / n_test * 100
            if n_test else 0
        )

        if count == 0:
            background = '#E4F3EF'
            foreground = '#176B59'
            status = 'NO OVERLAP'
        else:
            background = '#FCE8E6'
            foreground = '#B42318'
            status = 'OVERLAP FOUND'

        cell = FancyBboxPatch(
            (x, y - 0.28),
            2.4,
            0.58,
            boxstyle='round,pad=0.08',
            facecolor=background,
            edgecolor='none'
        )

        ax.add_patch(cell)

        ax.text(
            x + 1.2,
            y + 0.08,
            f'{count} molecules ({percentage:.1f}%)',
            ha='center',
            va='center',
            fontsize=10,
            fontweight='bold',
            color=foreground
        )

        ax.text(
            x + 1.2,
            y - 0.13,
            status,
            ha='center',
            va='center',
            fontsize=7,
            color=foreground
        )


# Footer
ax.text(
    5,
    0.45,
    f'Shared test set: {n_test} molecules | '
    'Method: exact Drug SMILES matching',
    ha='center',
    fontsize=8,
    color='#62748A'
)


# ==========================================
# 6. EXPORT FIGURES
# ==========================================

plt.savefig(
    DATA_DIR / 'test_set_independence_audit.png',
    dpi=300,
    bbox_inches='tight',
    facecolor=fig.get_facecolor()
)

plt.savefig(
    DATA_DIR / 'test_set_independence_audit.pdf',
    bbox_inches='tight',
    facecolor=fig.get_facecolor()
)

plt.show()

print("\nVisualisations saved successfully.")
print("PNG: test_set_independence_audit.png")
print("PDF: test_set_independence_audit.pdf")
print("CSV: overlap_results.csv")
