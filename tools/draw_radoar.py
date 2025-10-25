import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Updated data with estimated PPV and NPV
data = {
    'Model': ['Ours', 'TimeSformer', 'ViViT', 'VST', 'HSTA', 'I3D', 'SlowFast', 'VideoMamba', 'CTN'],
    'Accuracy': [91, 74, 76, 79, 79, 76, 77, 80, 78],
    'AUC': [93.26, 72.55, 75.69, 80.39, 78.43, 72.55, 75.29, 80, 78.04],
    'Recall': [93.18, 68.15, 70.37, 70.37, 70.37, 67.41, 70.04, 72.59, 78.52],
    'Specificity': [87.1, 77.5, 81.67, 91.67, 87.5, 78.33, 80.83, 88.33, 77.5],
    'PPV': [91.1, 75.8, 78.8, 85.3, 83.3, 77.2, 78.9, 84.2, 77.8],
    'NPV': [90.1, 71.1, 73.2, 74.7, 74.7, 71.7, 73.5, 76.3, 78.3]
}
df = pd.DataFrame(data)

# Radar plot setup
categories = ['Accuracy', 'AUC', 'Recall', 'Specificity', 'PPV', 'NPV']
N = len(categories)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

plt.style.use("seaborn-v0_8-white")
fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
ax.set_facecolor("white")
ax.set_ylim(50, 100)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=12, fontweight='bold')
ax.set_yticklabels([])
ax.spines['polar'].set_visible(False)
ax.grid(color='gray', linestyle='dotted', linewidth=0.8, alpha=0.5)

# Colors
custom_colors = ['#c6d9f0', '#ebc8b4', '#c4d3bf']

# Plot lines
for i, row in df.iterrows():
    values = row[categories].tolist()
    values += values[:1]
    color = custom_colors[i % len(custom_colors)]
    lw = 2.5 if row['Model'] == 'Ours' else 1.2
    alpha = 0.5 if row['Model'] == 'Ours' else 0.3
    ls = '-' if row['Model'] == 'Ours' else '--'

    ax.plot(angles, values, color=color, linewidth=lw, linestyle=ls, label=row['Model'])
    ax.fill(angles, values, color=color, alpha=alpha)

ax.legend(loc='upper right', bbox_to_anchor=(1.4, 1.1), fontsize=10, frameon=False)
plt.title("Model Performance Comparison ", fontsize=16, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig("radar_plot_ppv_npv.png", dpi=300, bbox_inches='tight')
plt.close()
