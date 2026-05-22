"""
Generate Overall Comparative Report
===================================
Reads all report files in traditional_models/reports/ and creates a beautiful,
centralized markdown file summarizing the metrics for all models across all 4 datasets.
"""

import os
import glob
import re

REPORTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_SUBDIR = os.path.join(REPORTS_DIR, "reports")
OUTPUT_FILE = os.path.join(REPORTS_DIR, "overall_model_comparison.md")

def parse_report_file(filepath):
    """Parses key metrics from a saved report text file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
        
    # Extract Model Name & Dataset
    model_match = re.search(r"MODEL REPORT:\s*(.*)", content)
    dataset_match = re.search(r"Dataset:\s*(.*)", content)
    
    if not model_match or not dataset_match:
        return None
        
    model_name = model_match.group(1).strip()
    dataset = dataset_match.group(1).strip().lower()
    
    # Extract overall metrics
    accuracy = float(re.search(r"Accuracy:\s*([\d\.]+)", content).group(1))
    precision_macro = float(re.search(r"Precision \(macro\):\s*([\d\.]+)", content).group(1))
    recall_macro = float(re.search(r"Recall \(macro\):\s*([\d\.]+)", content).group(1))
    f1_macro = float(re.search(r"F1 Score \(macro\):\s*([\d\.]+)", content).group(1))
    f1_weighted = float(re.search(r"F1 Score \(weighted\):\s*([\d\.]+)", content).group(1))
    mcc = float(re.search(r"MCC:\s*([\d\.-]+)", content).group(1))
    
    # Extract training time if available
    time_match = re.search(r"Training time:\s*([\d\.]+)\s*seconds", content)
    train_time = float(time_match.group(1)) if time_match else 0.0
    
    return {
        'model': model_name,
        'dataset': dataset,
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'mcc': mcc,
        'train_time': train_time
    }

if __name__ == '__main__':
    report_files = glob.glob(os.path.join(REPORTS_SUBDIR, "*.txt"))
    
    data = []
    for filepath in report_files:
        try:
            parsed = parse_report_file(filepath)
            if parsed:
                data.append(parsed)
        except Exception as e:
            print(f"Error parsing {os.path.basename(filepath)}: {e}")
            
    # Group by dataset
    by_dataset = {}
    for item in data:
        ds = item['dataset']
        if ds not in by_dataset:
            by_dataset[ds] = []
        by_dataset[ds].append(item)
        
    # Sort models by accuracy in each dataset
    for ds in by_dataset:
        by_dataset[ds] = sorted(by_dataset[ds], key=lambda x: x['accuracy'], reverse=True)
        
    # Write overall comparative markdown report
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.write("# Overall Model Comparison — Sentiment Analysis\n\n")
        f.write("This report presents a comparative summary of all trained classical and deep learning models across the four sentiment datasets.\n\n")
        
        for ds in sorted(by_dataset.keys()):
            f.write(f"## {ds.upper()} Dataset\n\n")
            f.write("| Model Name | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | F1 (Weighted) | MCC | Training Time (s) |\n")
            f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
            
            for item in by_dataset[ds]:
                f.write(
                    f"| **{item['model']}** | {item['accuracy']:.4f} | {item['precision_macro']:.4f} | "
                    f"{item['recall_macro']:.4f} | {item['f1_macro']:.4f} | "
                    f"{item['f1_weighted']:.4f} | {item['mcc']:.4f} | {item['train_time']:.2f}s |\n"
                )
            f.write("\n")
            
        f.write("\n---\n*Report generated automatically.*")
        
    print(f"Overall summary report written to: {OUTPUT_FILE}")
