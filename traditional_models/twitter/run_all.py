"""
Run All Models — Twitter Sentiment Analysis
===========================================
Sequentially runs all 16 model training scripts.
"""

import subprocess
import sys
import os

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
    results = []

    for s in SCRIPTS:
        print(f'\n{"="*80}')
        print(f'  RUNNING: {s}')
        print(f'{"="*80}')
        try:
            result = subprocess.run(
                [sys.executable, os.path.join(d, s)],
                cwd=d,
                timeout=600
            )
            status = 'OK' if result.returncode == 0 else f'FAILED (code {result.returncode})'
        except subprocess.TimeoutExpired:
            status = 'TIMEOUT (600s)'
        except Exception as e:
            status = f'ERROR: {e}'
        results.append((s, status))
        print(f'  STATUS: {status}')

    # Final summary
    print(f'\n{"="*80}')
    print('  SUMMARY')
    print(f'{"="*80}')
    for script, status in results:
        icon = '✓' if status == 'OK' else '✗'
        print(f'  {icon} {script}: {status}')

    print(f'\nALL DONE — {sum(1 for _, s in results if s == "OK")}/{len(SCRIPTS)} succeeded')
