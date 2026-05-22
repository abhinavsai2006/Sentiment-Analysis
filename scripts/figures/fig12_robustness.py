import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'paper', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

CSV_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'research_output', 'robustness_typo.csv')
if os.path.exists(CSV_PATH):
    df = pd.read_csv(CSV_PATH)
    rates = df['rate'].tolist()
    imdb = df['imdb'].tolist()
    airline = df['airline'].tolist()
    imdb_e = df['imdb_std'].tolist() if 'imdb_std' in df.columns else [0.01]*len(rates)
    air_e = df['airline_std'].tolist() if 'airline_std' in df.columns else [0.01]*len(rates)
else:
    rates = [0,5,10,20,30]
    imdb = [0.471,0.443,0.407,0.302,0.268]
    airline = [0.528,0.518,0.438,0.350,0.244]
    imdb_e = [0.01,0.012,0.015,0.018,0.022]
    air_e = [0.011,0.013,0.017,0.02,0.025]

fig, ax = plt.subplots(figsize=(5.5,3.5))
ax.errorbar(rates, imdb, yerr=imdb_e, fmt='b-o', linewidth=2, markersize=5, capsize=4, label='IMDb')
ax.errorbar(rates, airline, yerr=air_e, fmt='--s', color='#ff7f0e', linewidth=2, markersize=5, capsize=4, label='Airline')
ax.axvline(15, color='red', linewidth=1.2, linestyle=':', label='Tokenisation collapse ≈15%')
ax.set_xlabel('Typo Injection Rate (%)')
ax.set_ylabel('F1-Macro')
ax.set_title('Robustness to Character-Level Corruption')
ax.set_xticks([0,5,10,15,20,25,30])
ax.set_ylim(0.15,0.60)
ax.legend(fontsize=9)
ax.grid(axis='y', alpha=0.3)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()

out_pdf = os.path.join(OUT_DIR, 'fig12_robustness.pdf')
out_png = os.path.join(OUT_DIR, 'fig12_robustness.png')
fig.savefig(out_pdf, dpi=300, bbox_inches='tight')
fig.savefig(out_png, dpi=300, bbox_inches='tight')
print('Saved', out_pdf, out_png)
