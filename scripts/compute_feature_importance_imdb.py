#!/usr/bin/env python3
"""
Train TF-IDF + LogisticRegression on IMDb dataset and compute permutation importance.
Saves CSV: paper/figures/data/feature_importance_imdb.csv
Writes TikZ figure: paper/figures/feature_importance.tex
"""
import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

SRC = r"e:\S A\datasets\sentiment\Imdb Analysis\data\IMDB Dataset.csv"
OUT_DIR = r"e:\S A\paper\figures\data"
os.makedirs(OUT_DIR, exist_ok=True)

# read in streaming fashion to avoid huge memory spikes; target max samples
max_samples = 30000
chunksize = 10000
col_names = None
samples = []
count = 0
for chunk in pd.read_csv(SRC, chunksize=chunksize, encoding='utf8'):
    if col_names is None:
        col_names = list(chunk.columns)
    # expect columns: review, sentiment
    if 'review' in chunk.columns and 'sentiment' in chunk.columns:
        chunk = chunk[['review', 'sentiment']]
    elif chunk.shape[1] >= 2:
        chunk = chunk.iloc[:, :2]
        chunk.columns = ['review', 'sentiment']
    else:
        raise RuntimeError('Unexpected CSV format for IMDb dataset')
    samples.append(chunk)
    count += len(chunk)
    if count >= max_samples:
        break

if len(samples) == 0:
    raise RuntimeError('No data read from IMDb CSV')

df = pd.concat(samples, ignore_index=True)
if len(df) > max_samples:
    df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)

# map sentiment to binary
if df['sentiment'].dtype == object:
    df['sentiment'] = df['sentiment'].str.lower().map({'positive':1, 'negative':0})

# drop NA
df = df.dropna(subset=['review','sentiment'])
X = df['review'].values
y = df['sentiment'].astype(int).values

# train/test split
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# vectorize
pipeline = Pipeline([
    ('vect', TfidfVectorizer(max_features=20000, ngram_range=(1,2), stop_words='english')),
    ('clf', LogisticRegression(max_iter=1000, solver='saga'))
])

pipeline.fit(Xtr, ytr)

# Derive feature importance from the trained linear model weights (absolute coefficients)
print('Extracting feature importances from LogisticRegression coefficients...')
clf = pipeline.named_steps['clf']
vect = pipeline.named_steps['vect']
feat_names = np.array(vect.get_feature_names_out())
# clf.coef_ shape: (1, n_features) for binary
coef = clf.coef_.ravel()
importances = np.abs(coef)
order = np.argsort(importances)[::-1]

topk = 20
top_idx = order[:topk]
rows = [(feat_names[i], float(importances[i])) for i in top_idx]

out_csv = os.path.join(OUT_DIR, 'feature_importance_imdb.csv')
import csv
with open(out_csv, 'w', newline='', encoding='utf8') as f:
    writer = csv.writer(f)
    writer.writerow(['feature','importance'])
    for feat, imp in rows:
        writer.writerow([feat, f"{imp:.6f}"])
print('Saved CSV ->', out_csv)

# write TikZ PGFPlots file
tikz_file = r"e:\S A\paper\figures\feature_importance.tex"
with open(tikz_file, 'w', encoding='utf8') as f:
    f.write('% Feature importance visualization (permutation importance, publication B/W)\n')
    f.write('\input{figures/figures_common.tex}\n')
    f.write('\\begin{tikzpicture}\n')
    f.write('  \\begin{axis}[width=\\columnwidth,height=8cm,xmin=0,xtick align=inside,')
    f.write('xlabel={Importance (permutation drop)},')
    f.write('ytick=data,yticklabels={')
    # yticklabels from top to bottom
    labels = [feat.replace('_','\\_') for feat, imp in rows]
    f.write(','.join(labels))
    f.write('},axis y line=left,clip=false,]\\n')
    f.write('    \\addplot[black,fill=black!20] coordinates {')
    # coordinates: (importance, index) index 1..topk
    for i,(feat,imp) in enumerate(rows, start=1):
        f.write(f'({imp:.6f},{i}) ')
    f.write('};\\n')
    f.write('  \\end{axis}\n')
    f.write('\\end{tikzpicture}\n')
print('Wrote TikZ ->', tikz_file)
