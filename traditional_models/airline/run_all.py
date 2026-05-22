"""
Run all 16 airline sentiment analysis models sequentially.
Collects results and prints a comparative summary table at the end.
"""
import subprocess
import sys
import os
import json
import glob

DATASET = 'airline'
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
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results = []

    for script in SCRIPTS:
        path = os.path.join(script_dir, script)
        print(f'\n{"="*80}')
        print(f'  RUNNING: {script}')
        print(f'{"="*80}')
        try:
            result = subprocess.run([sys.executable, path], cwd=script_dir, timeout=600)
            if result.returncode != 0:
                print(f'  WARNING: {script} exited with code {result.returncode}')
        except subprocess.TimeoutExpired:
            print(f'  WARNING: {script} timed out after 600s')
        except Exception as e:
            print(f'  ERROR running {script}: {e}')

    # --- Comparative Summary Table ---
    print(f'\n{"="*80}')
    print(f'  COMPARATIVE SUMMARY — {DATASET.upper()} DATASET')
    print(f'{"="*80}')

    # Try to load all saved reports
    reports_dir = os.path.join(os.path.dirname(script_dir), 'reports')
    report_files = glob.glob(os.path.join(reports_dir, f'*_{DATASET}_*.json'))

    if not report_files:
        # Also check for text reports
        report_files = glob.glob(os.path.join(reports_dir, f'*_{DATASET}_*.txt'))

    summary_data = []
    for rf in sorted(report_files):
        try:
            if rf.endswith('.json'):
                with open(rf, 'r') as f:
                    data = json.load(f)
                model_name = data.get('model_name', os.path.basename(rf))
                accuracy = data.get('metrics', {}).get('accuracy', 'N/A')
                f1 = data.get('metrics', {}).get('weighted_f1', data.get('metrics', {}).get('f1_weighted', 'N/A'))
                mcc = data.get('metrics', {}).get('mcc', data.get('metrics', {}).get('matthews_corrcoef', 'N/A'))
                train_time = data.get('train_time', 'N/A')
                summary_data.append((model_name, accuracy, f1, mcc, train_time))
            else:
                # Parse text report for key metrics
                with open(rf, 'r') as f:
                    content = f.read()
                model_name = os.path.basename(rf).split(f'_{DATASET}')[0].replace('_', ' ').title()
                summary_data.append((model_name, 'see report', 'see report', 'see report', 'see report'))
        except Exception as e:
            print(f'  Could not parse {rf}: {e}')

    if summary_data:
        # Print table header
        print(f'\n{"Model":<25} {"Accuracy":<12} {"F1 (wtd)":<12} {"MCC":<12} {"Train Time":<12}')
        print(f'{"-"*25} {"-"*12} {"-"*12} {"-"*12} {"-"*12}')

        for model_name, acc, f1, mcc, tt in summary_data:
            acc_str = f'{acc:.4f}' if isinstance(acc, (int, float)) else str(acc)
            f1_str = f'{f1:.4f}' if isinstance(f1, (int, float)) else str(f1)
            mcc_str = f'{mcc:.4f}' if isinstance(mcc, (int, float)) else str(mcc)
            tt_str = f'{tt:.2f}s' if isinstance(tt, (int, float)) else str(tt)
            print(f'{model_name:<25} {acc_str:<12} {f1_str:<12} {mcc_str:<12} {tt_str:<12}')
    else:
        print('  No report files found. Reports may not have been saved yet.')

    print(f'\n{"="*80}')
    print(f'  ALL MODELS COMPLETE — Reports saved in traditional_models/reports/')
    print(f'{"="*80}')
