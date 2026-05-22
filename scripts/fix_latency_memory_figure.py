#!/usr/bin/env python3
"""
Fix latency vs memory figure with better label positioning.
Regenerates deployment/latency_vs_memory.pdf with non-overlapping labels.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

# Create output directory
output_dir = r"E:\S A\paper\figures\deployment"
os.makedirs(output_dir, exist_ok=True)

# Data from the original figure (extracted from paper)
models = [
    'Rule-Based', 'SVM', 'Naive Bayes',
    'Logistic Regression', 'Random Forest',
    'BiLSTM+Attn', 'DistilBERT', 'LGA-Hybrid',
    'RoBERTa'
]

latency_ms = [0.1, 0.11, 2.5, 5.1, 23.6, 68.4, 78.5, 68.4, 142.3]
mem_mb = [10, 50, 100, 150, 250, 1400, 1500, 1500, 2850]
f1_scores = [0.318, 0.879, 0.75, 0.874, 0.82, 0.702, 0.865, 0.884, 0.882]

# Professional B&W color scheme
colors_f1 = plt.cm.gray(np.array(f1_scores) / 1.0)  # B&W gradient
edgecolors = ['black'] * len(models)
linewidth = 1.5

fig, ax = plt.subplots(figsize=(10, 7), dpi=150)

# Scatter plot with bubble size proportional to F1
sizes = np.array(f1_scores) * 300
scatter = ax.scatter(
    latency_ms, mem_mb,
    s=sizes, 
    c=f1_scores,
    cmap='gray',
    alpha=0.7,
    edgecolors=edgecolors,
    linewidth=linewidth,
    vmin=0.0, 
    vmax=1.0
)

# 4GB VRAM limit line
ax.axhline(y=4000, color='black', linestyle='--', linewidth=1.5, label='4GB VRAM Limit')

# Label each point with optimized positioning to avoid overlap
label_offsets = {
    'Rule-Based': (10, -30),
    'SVM': (-45, -25),
    'Naive Bayes': (15, 10),
    'Logistic Regression': (15, 25),
    'Random Forest': (15, 35),
    'BiLSTM+Attn': (15, 45),
    'DistilBERT': (15, 55),
    'LGA-Hybrid': (-120, 15),
    'RoBERTa': (15, 70)
}

for i, model in enumerate(models):
    offset = label_offsets.get(model, (15, 15))
    ax.annotate(
        model,
        xy=(latency_ms[i], mem_mb[i]),
        xytext=offset,
        textcoords='offset points',
        fontsize=8.5,
        fontweight='normal',
        bbox=dict(
            boxstyle='round,pad=0.3',
            facecolor='white',
            edgecolor='black',
            linewidth=0.5,
            alpha=0.8
        ),
        arrowprops=dict(
            arrowstyle='->',
            connectionstyle='arc3,rad=0.2',
            lw=0.8,
            color='black'
        ),
        ha='left'
    )

# Axes labels and formatting
ax.set_xlabel('Inference Latency (ms/query)', fontsize=11, fontweight='bold')
ax.set_ylabel('GPU Memory Footprint (MB)', fontsize=11, fontweight='bold')
ax.set_title(
    'Latency vs Memory Footprint (bubble size = F1-Macro)',
    fontsize=12,
    fontweight='bold',
    pad=15
)

# Log scale for latency (better visualization)
ax.set_xscale('log')

# Grid
ax.grid(True, alpha=0.3, linestyle=':')
ax.set_axisbelow(True)

# Colorbar
cbar = plt.colorbar(scatter, ax=ax, label='F1-Macro Score')
cbar.set_ticks([0.3, 0.5, 0.7, 0.9])

# Legend
ax.legend(loc='upper left', fontsize=9, framealpha=0.95)

# Set limits with padding
ax.set_xlim(0.05, 200)
ax.set_ylim(-100, 4500)

# Tight layout
plt.tight_layout()

# Save in multiple formats
output_pdf = os.path.join(output_dir, 'latency_vs_memory.pdf')
output_png = os.path.join(output_dir, 'latency_vs_memory.png')

plt.savefig(output_pdf, format='pdf', dpi=300, bbox_inches='tight')
plt.savefig(output_png, format='png', dpi=300, bbox_inches='tight')

print(f"✅ Saved {output_pdf}")
print(f"✅ Saved {output_png}")

plt.close()
