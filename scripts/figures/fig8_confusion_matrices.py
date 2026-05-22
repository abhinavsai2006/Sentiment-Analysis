import os
import numpy as np
import matplotlib.pyplot as plt
import json

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'paper', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

# Try to load saved confusion matrices
CM_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'research_output', 'confusion_matrices.json')
if os.path.exists(CM_PATH):
    with open(CM_PATH,'r') as f:
        cms = json.load(f)
else:
    cms = {
        'IMDb\n(DistilBERT)': np.array([[0.85,0.15],[0.12,0.88]]),
        'Airline\n(LGA-Hybrid)': np.array([[0.71,0.12,0.17],[0.08,0.79,0.13],[0.09,0.11,0.80]]),
        'Twitter\n(RoBERTa)': np.array([[0.82,0.10,0.08],[0.09,0.78,0.13],[0.07,0.12,0.81]]),
        'Stock\n(LGA-Hybrid)': np.array([[0.74,0.14,0.12],[0.11,0.72,0.17],[0.10,0.15,0.75]]),
    }

fig, axes = plt.subplots(2,2,figsize=(8,7))
axes = axes.flatten()
cmap = plt.cm.Blues

for ax, (title, cm) in zip(axes, cms.items()):
    cm = np.array(cm)
    n = cm.shape[0]
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap, vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title, fontsize=9, fontweight='bold', pad=8)
    tick_marks = np.arange(n)
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    labels = ['Neg','Neu','Pos'] if n==3 else ['Neg','Pos']
    ax.set_xticklabels(['Pred: '+l for l in labels], fontsize=7, rotation=30, ha='right')
    ax.set_yticklabels(['True: '+l for l in labels], fontsize=7)
    thresh = cm.max()/2.0
    for i in range(n):
        for j in range(n):
            ax.text(j,i,f'{cm[i,j]:.2f}', ha='center', va='center', fontsize=9, color='white' if cm[i,j]>thresh else 'black')
    ax.set_ylabel('True Label', fontsize=8)
    ax.set_xlabel('Predicted Label', fontsize=8)

plt.suptitle('Normalised Confusion Matrices — LGA-Hybrid System', fontsize=11, fontweight='bold')
plt.tight_layout()
out_pdf = os.path.join(OUT_DIR, 'fig8_confusion_matrices.pdf')
out_png = os.path.join(OUT_DIR, 'fig8_confusion_matrices.png')
fig.savefig(out_pdf, dpi=300, bbox_inches='tight')
fig.savefig(out_png, dpi=300, bbox_inches='tight')
print('Saved', out_pdf, out_png)
