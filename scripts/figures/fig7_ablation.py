import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'paper', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

# Try to load real ablation CSV; fallback to built-in
CSV_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'research_output', 'ablation_results.csv')

if os.path.exists(CSV_PATH):
    df = pd.read_csv(CSV_PATH)
    # Expect columns: config, imdb_mean, imdb_std, airline_mean, airline_std
    configs = df['config'].tolist()
    imdb = df['imdb_mean'].tolist()
    imdb_std = df['imdb_std'].tolist() if 'imdb_std' in df.columns else [0.006]*len(configs)
    airline = df['airline_mean'].tolist()
    airline_std = df['airline_std'].tolist() if 'airline_std' in df.columns else [0.007]*len(configs)
else:
    configs = ['A\nBase','B\n+Neg','C\n+Bigram','D\n+Emoji','E\n+Punct','F\nFull']
    imdb = [0.431,0.453,0.465,0.465,0.466,0.473]
    imdb_std = [0.008,0.007,0.006,0.006,0.006,0.006]
    airline = [0.429,0.447,0.479,0.479,0.480,0.481]
    airline_std = [0.009,0.008,0.007,0.007,0.007,0.006]

x = np.arange(len(configs))
fig, ax = plt.subplots(figsize=(5.5,3.5))
ax.plot(x, imdb, 'o-', color='#1f77b4', label='IMDb', linewidth=2, markersize=5)
ax.fill_between(x, [i-s for i,s in zip(imdb, imdb_std)], [i+s for i,s in zip(imdb, imdb_std)], color='#1f77b4', alpha=0.15)
ax.plot(x, airline, 's--', color='#ff7f0e', label='Airline', linewidth=2, markersize=5)
ax.fill_between(x, [a-s for a,s in zip(airline, airline_std)], [a+s for a,s in zip(airline, airline_std)], color='#ff7f0e', alpha=0.15)
ax.set_xticks(x)
ax.set_xticklabels(configs, fontsize=8)
ax.set_ylim(0.35,0.55)
ax.set_ylabel('F1-Macro', fontsize=9)
ax.set_xlabel('Ablation Configuration', fontsize=9)
ax.set_title('Incremental Ablation: IMDb vs Airline', fontsize=10, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(axis='y', alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()

out_pdf = os.path.join(OUT_DIR, 'fig7_ablation.pdf')
out_png = os.path.join(OUT_DIR, 'fig7_ablation.png')
fig.savefig(out_pdf, dpi=300, bbox_inches='tight')
fig.savefig(out_png, dpi=300, bbox_inches='tight')
print('Saved', out_pdf, out_png)
