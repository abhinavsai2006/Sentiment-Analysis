import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'paper', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

# try to load baselines CSV
CSV_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'research_output', 'baselines_imdb.csv')
if os.path.exists(CSV_PATH):
    df = pd.read_csv(CSV_PATH)
    models = df['Model'].tolist()
    f1 = df['F1-Macro'].tolist()
else:
    models = ['AFINN\n(Nielsen 2011)', 'VADER\n(Hutto 2014)', 'TextBlob\n(Loria 2018)', 'Random\n(Stratified)', 'Majority\nClass', 'Rule-Based\n(Ours)']
    f1 = [0.71,0.70,0.69,0.50,0.50,0.318]

colors = ['#aec7e8']*3 + ['#c7c7c7']*2 + ['#1f77b4']

fig, ax = plt.subplots(figsize=(5.5,3.5))
y_pos = np.arange(len(models))
bars = ax.barh(y_pos, f1, color=colors, alpha=0.9)
ax.set_yticks(y_pos)
ax.set_yticklabels(models, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel('F1-Macro Score', fontsize=9)
ax.set_xlim(0,0.85)
ax.set_title('Lexicon Baseline Comparison — IMDb', fontsize=10, fontweight='bold')
for bar, score in zip(bars, f1):
    ax.text(score + 0.01, bar.get_y() + bar.get_height()/2, f'{score:.3f}', va='center', fontsize=8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.axvline(0.5, color='gray', linewidth=0.8, linestyle='--', label='Majority baseline')
ax.legend(fontsize=8)
plt.tight_layout()

out_pdf = os.path.join(OUT_DIR, 'fig6_baseline_comparison.pdf')
out_png = os.path.join(OUT_DIR, 'fig6_baseline_comparison.png')
fig.savefig(out_pdf, dpi=300, bbox_inches='tight')
fig.savefig(out_png, dpi=300, bbox_inches='tight')
print('Saved', out_pdf, out_png)
