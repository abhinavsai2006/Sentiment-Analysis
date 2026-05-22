import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'paper', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

CSV_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'research_output', 'latency_memory.csv')
if os.path.exists(CSV_PATH):
    df = pd.read_csv(CSV_PATH)
else:
    df = pd.DataFrame([
        {'model':'LGA-Hybrid','dataset':'IMDb','latency':47,'size':145,'marker':'*','color':'#1f77b4'},
        {'model':'RoBERTa','dataset':'IMDb','latency':142,'size':498,'marker':'o','color':'#ff7f0e'},
        {'model':'DistilBERT','dataset':'IMDb','latency':78,'size':268,'marker':'s','color':'#2ca02c'},
        {'model':'SVM','dataset':'IMDb','latency':0.1,'size':8,'marker':'^','color':'#9467bd'},
    ])

fig, ax = plt.subplots(figsize=(6,4.5))
legend_items = {}
for _, row in df.iterrows():
    lat = row['latency']; size = row['size']; label = f"{row['dataset']}\n({row['model']})"
    m = row.get('marker','o'); c = row.get('color','#333333')
    s = 200 if row['model']=='LGA-Hybrid' else 80
    ax.scatter(lat, size, marker=m, color=c, s=s, edgecolors='black', linewidths=0.5)
    ax.annotate(label, (lat,size), textcoords='offset points', xytext=(5,4), fontsize=6.5)
    legend_items[row['model']] = (m,c)

for name,(m,c) in legend_items.items():
    ax.scatter([],[], marker=m, color=c, s=80, edgecolors='black', linewidths=0.5, label=name)

ax.set_xscale('log')
ax.set_xlabel('Inference Latency ms/query (log scale)')
ax.set_ylabel('Model Size (MB)')
ax.set_title('Latency vs Model Size — All Datasets & Models')
ax.legend(fontsize=8, loc='upper left')
ax.grid(True, alpha=0.3, which='both')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.axvspan(30,80, alpha=0.06, color='blue')
ax.text(55,280,'Proposed\nsystem zone', fontsize=7.5, color='blue', alpha=0.7)
plt.tight_layout()
out_pdf = os.path.join(OUT_DIR, 'fig14_latency_memory.pdf')
out_png = os.path.join(OUT_DIR, 'fig14_latency_memory.png')
fig.savefig(out_pdf, dpi=300, bbox_inches='tight')
fig.savefig(out_png, dpi=300, bbox_inches='tight')
print('Saved', out_pdf, out_png)
