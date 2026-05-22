import os
import json
import numpy as np
import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'paper', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

# load matrix if available
MATRIX_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'research_output', 'cross_domain_transfer_matrix.csv')
if os.path.exists(MATRIX_PATH):
    import pandas as pd
    df = pd.read_csv(MATRIX_PATH, index_col=0)
    matrix = df.values
    domains = list(df.columns)
else:
    domains = ['IMDb','Airline','Stock','Twitter']
    matrix = np.array([[0.981,0.268,0.474,0.544],[0.364,0.941,0.171,0.309],[0.353,0.132,0.909,0.404],[0.592,0.337,0.529,0.940]])

fig, ax = plt.subplots(figsize=(5.5,4.5))
im = ax.imshow(matrix, cmap='RdYlGn', vmin=0.1, vmax=1.0, aspect='auto')
cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label('F1-Macro', fontsize=9)

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        val = matrix[i,j]
        color = 'white' if val < 0.35 or val > 0.85 else 'black'
        weight = 'bold' if i == j else 'normal'
        ax.text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=10, color=color, fontweight=weight)

# bold diagonal
for d in range(matrix.shape[0]):
    ax.add_patch(plt.Rectangle((d-0.5, d-0.5),1,1, fill=False, edgecolor='black', linewidth=2.5))

ax.set_xticks(range(len(domains)))
ax.set_yticks(range(len(domains)))
ax.set_xticklabels(['Test: '+d for d in domains], fontsize=9, rotation=30, ha='right')
ax.set_yticklabels(['Train: '+d for d in domains], fontsize=9)
ax.set_title('Cross-Domain F1-Macro Transfer Matrix\n(bold = in-domain)', fontsize=9, fontweight='bold', pad=10)
plt.tight_layout()

out_pdf = os.path.join(OUT_DIR, 'fig13_crossdomain_heatmap.pdf')
out_png = os.path.join(OUT_DIR, 'fig13_crossdomain_heatmap.png')
fig.savefig(out_pdf, dpi=300, bbox_inches='tight')
fig.savefig(out_png, dpi=300, bbox_inches='tight')
print('Saved', out_pdf, out_png)
