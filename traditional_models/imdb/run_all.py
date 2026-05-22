"""
Run All Models for IMDB Sentiment Analysis
===========================================
Sequentially executes all 16 model training scripts and
saves reports to traditional_models/reports/.
"""

import subprocess
import sys
import os

DATASET = 'imdb'

SCRIPTS = [
    'logistic_regression.py',
    'naive_bayes.py',
    'svm.py',
    'random_forest.py',
    'decision_tree.py',
    'knn.py',
    'gradient_boosting.py',
    'ann.py',
    'rnn.py',
    'lstm.py',
    'bilstm.py',
    'gru.py',
    'cnn.py',
    'distilbert.py',
    'roberta.py',
    'bert.py',
]

if __name__ == '__main__':
    d = os.path.dirname(os.path.abspath(__file__))
    print(f'Running all {len(SCRIPTS)} models for {DATASET} dataset...\n')

    for s in SCRIPTS:
        print(f'\n{"="*80}')
        print(f'  RUNNING: {s}')
        print(f'{"="*80}')
        try:
            subprocess.run(
                [sys.executable, os.path.join(d, s)],
                cwd=d, timeout=600
            )
        except Exception as e:
            print(f'  ERROR: {e}')

    print(f'\nALL DONE — Reports in traditional_models/reports/')
