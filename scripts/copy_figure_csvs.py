#!/usr/bin/env python3
import shutil
from pathlib import Path

ROOT = Path(r"e:\S A")
SRC = ROOT / 'research_output'
DST = ROOT / 'paper' / 'figures' / 'data'
DST.mkdir(parents=True, exist_ok=True)

files = [
    ('ablation_study_imdb.csv', 'ablation_imdb.csv'),
    ('baselines_imdb.csv', 'baselines_imdb.csv'),
]

for src_name, dst_name in files:
    s = SRC / src_name
    d = DST / dst_name
    if s.exists():
        shutil.copy2(s, d)
        print(f'Copied {s} -> {d}')
    else:
        print(f'Missing source: {s}')

print('Done')
