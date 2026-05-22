"""
Train ANN Models for All Datasets
================================
Runs the ANN deep learning model for all 4 datasets (Airline, IMDB, Stock, Twitter).
"""

import subprocess
import sys
import os
import time

DATASETS = ['airline', 'imdb', 'stock', 'twitter']

if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results = []
    
    t_start = time.time()
    
    for dataset in DATASETS:
        dataset_dir = os.path.join(base_dir, dataset)
        script_path = os.path.join(dataset_dir, 'ann.py')
        
        if not os.path.exists(script_path):
            print(f"  [MISSING] {dataset}/ann.py")
            results.append((dataset, 'MISSING'))
            continue
            
        print(f"\n{'='*80}")
        print(f"  TRAINING ANN MODEL FOR DATASET: {dataset.upper()}")
        print(f"{'='*80}")
        
        t0 = time.time()
        try:
            result = subprocess.run(
                [sys.executable, script_path],
                cwd=dataset_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=600
            )
            elapsed = time.time() - t0
            if result.returncode == 0:
                status = f'OK ({elapsed:.2f}s)'
            else:
                status = f'FAILED (code {result.returncode})'
                print(result.stderr)
        except subprocess.TimeoutExpired:
            status = 'TIMEOUT (600s)'
        except Exception as e:
            status = f'ERROR: {e}'
            
        results.append((dataset, status))
        print(f"    Status: {status}")
        
    t_total = time.time() - t_start
    
    print(f"\n{'='*80}")
    print(f"  ANN MODELS TRAINING SUMMARY  (Total Time: {t_total:.2f}s)")
    print(f"{'='*80}")
    print(f"  {'Dataset':<15s} | {'Status':<20s}")
    print(f"  {'-'*40}")
    for dataset, status in results:
        print(f"  {dataset:<15s} | {status:<20s}")
    print(f"{'='*80}")
