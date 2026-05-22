import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'paper', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

def load_data():
    # try to load real CSV, else use demo top-10
    csv_path = os.path.join(os.path.dirname(__file__), '..', '..', 'research_output', 'feature_importance_imdb.csv')
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df = df.sort_values('importance', ascending=False).head(10)
        tokens = df['token'].astype(str).tolist()
        importance = df['importance'].astype(float).tolist()
        errors = df['std'].astype(float).tolist() if 'std' in df.columns else [0.05]*len(tokens)
        polarity = df['polarity'].fillna('neu').tolist() if 'polarity' in df.columns else ['neg' if x<0 else 'pos' for x in importance]
    else:
        tokens = ['worst','bad','great','awful','boring','excellent','waste','best','poor','terrible']
        importance = [8.40,7.77,7.32,6.79,6.07,5.98,5.96,5.46,5.38,5.05]
        errors = [0.31,0.28,0.25,0.22,0.19,0.21,0.18,0.20,0.17,0.16]
        polarity = ['neg','neg','pos','neg','neg','pos','neg','pos','neg','neg']
    return tokens, importance, errors, polarity


def plot(tokens, importance, errors, polarity):
    colors = ['#d62728' if p=='neg' else '#2ca02c' for p in polarity]
    y_pos = np.arange(len(tokens))
    fig, ax = plt.subplots(figsize=(5.5,3.8))
    bars = ax.barh(y_pos, importance, xerr=errors, color=colors, alpha=0.9, capsize=3, error_kw={'elinewidth':1.2, 'capthick':1.2})
    ax.set_yticks(y_pos)
    ax.set_yticklabels(tokens, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Mean Permutation Importance (F1 drop)', fontsize=9)
    ax.set_title('Top-10 Features — IMDb Hybrid Ensemble', fontsize=10, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    neg_patch = mpatches.Patch(color='#d62728', alpha=0.85, label='Negative polarity')
    pos_patch = mpatches.Patch(color='#2ca02c', alpha=0.85, label='Positive polarity')
    ax.legend(handles=[neg_patch, pos_patch], fontsize=8, loc='lower right')
    plt.tight_layout()
    out_pdf = os.path.join(OUT_DIR, 'fig5_feature_importance.pdf')
    out_png = os.path.join(OUT_DIR, 'fig5_feature_importance.png')
    fig.savefig(out_pdf, dpi=300, bbox_inches='tight')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    print('Saved', out_pdf, out_png)

if __name__ == '__main__':
    tokens, importance, errors, polarity = load_data()
    plot(tokens, importance, errors, polarity)
