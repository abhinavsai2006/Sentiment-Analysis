"""
Train Classical ML Models for All Datasets
=========================================
Runs the 7 classical machine learning models for all 4 datasets (Airline, IMDB, Stock, Twitter).
"""

import subprocess
import sys
import os
import time

DATASETS = ['airline', 'imdb', 'stock', 'twitter']
SCRIPTS = [
    'logistic_regression.py',
    'naive_bayes.py',
    'svm.py',
    'random_forest.py',
    'decision_tree.py',
    'knn.py',
    'gradient_boosting.py'
]

if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results = []
    
    t_start = time.time()
    
    for dataset in DATASETS:
        dataset_dir = os.path.join(base_dir, dataset)
        print(f"\n{'='*80}")
        print(f"  TRAINING CLASSICAL MODELS FOR DATASET: {dataset.upper()}")
        print(f"{'='*80}")
        
        for script in SCRIPTS:
            script_path = os.path.join(dataset_dir, script)
            if not os.path.exists(script_path):
                print(f"  [MISSING] {dataset}/{script}")
                results.append((dataset, script, 'MISSING'))
                continue
                
            print(f"  Running: {dataset}/{script}...")
            t0 = time.time()
            try:
                result = subprocess.run(
                    [sys.executable, script_path],
                    cwd=dataset_dir,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=300
                )
                elapsed = time.time() - t0
                if result.returncode == 0:
                    status = f'OK ({elapsed:.2f}s)'
                else:
                    status = f'FAILED (code {result.returncode})'
            except subprocess.TimeoutExpired:
                status = 'TIMEOUT (300s)'
            except Exception as e:
                status = f'ERROR: {e}'
                
            results.append((dataset, script, status))
            print(f"    Status: {status}")
            
    t_total = time.time() - t_start
    
    # Final comparative summary table
    print(f"\n{'='*80}")
    print(f"  CLASSICAL MODELS TRAINING SUMMARY  (Total Time: {t_total:.2f}s)")
    print(f"{'='*80}")
    print(f"  {'Dataset':<10s} | {'Model Script':<25s} | {'Status':<15s}")
    print(f"  {'-'*60}")
    for dataset, script, status in results:
        print(f"  {dataset:<10s} | {script:<25s} | {status:<15s}")
    print(f"{'='*80}")
