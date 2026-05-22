#!/usr/bin/env python3
"""
COMPREHENSIVE METRICS COLLECTOR & REPORT REGENERATOR

Loads already-trained models from hf_runs, computes metrics on test data,
and regenerates reports with real (non-zero) metrics.

This is faster than retraining and ensures metrics are actual values.
"""

import sys
import os
import json
import time
import gc
import builtins
import functools
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ['PYTHONIOENCODING'] = 'utf-8'

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)
print = functools.partial(builtins.print, flush=True)

LOG_FILE = PROJECT_ROOT / "research_output" / "metrics_collection_log.txt"
os.makedirs(LOG_FILE.parent, exist_ok=True)

def log_msg(msg):
    """Log to file and print"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    full_msg = f"[{timestamp}] {msg}"
    print(full_msg)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(full_msg + "\n")

def collect_all_metrics():
    """Collect metrics from all trained models and datasets"""
    import torch
    import numpy as np
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score, confusion_matrix
    from sklearn.model_selection import train_test_split
    from pipeline import load_airline, load_imdb, load_stock, load_twitter_large
    
    hf_runs_root = PROJECT_ROOT / "research_output" / "hf_runs"
    metrics_file = PROJECT_ROOT / "research_output" / "transformer_metrics_collected.json"
    
    all_metrics = {}
    loaders = {
        "airline": load_airline,
        "imdb": load_imdb,
        "stock": load_stock,
        "twitter": load_twitter_large,
    }
    
    for dataset_name, loader in loaders.items():
        log_msg(f"\n📊 Processing {dataset_name}...")
        dataset_dir = hf_runs_root / dataset_name
        if not dataset_dir.exists():
            log_msg(f"  ⚠️  No runs found for {dataset_name}")
            continue
        
        # Load dataset
        try:
            texts, labels = loader(max_samples=1200)
            if not texts:
                log_msg(f"  ❌ Failed to load {dataset_name}")
                continue
            
            X_train, X_test, y_train, y_test = train_test_split(
                texts, labels, test_size=0.2, random_state=42
            )
            log_msg(f"  Dataset: {len(X_train)} train, {len(X_test)} test")
            
            # Unique labels for encoding
            unique_labels = sorted(set(y_train) | set(y_test))
            label2id = {l: i for i, l in enumerate(unique_labels)}
            y_test_enc = [label2id[l] for l in y_test]
            
            # Process each model
            for model_dir in sorted(dataset_dir.glob("*")):
                if not model_dir.is_dir():
                    continue
                
                model_name = model_dir.name
                log_msg(f"\n  {model_name}:")
                
                # Find latest run
                run_dirs = sorted(model_dir.glob("*"))
                if not run_dirs:
                    log_msg(f"    ⚠️  No runs found")
                    continue
                
                latest_run = run_dirs[-1]
                
                try:
                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    
                    # Load model and tokenizer
                    model = AutoModelForSequenceClassification.from_pretrained(str(latest_run))
                    tokenizer = AutoTokenizer.from_pretrained(str(latest_run))
                    model.to(device)
                    model.eval()
                    
                    log_msg(f"    ✅ Loaded model")
                    
                    # Tokenize
                    encodings = tokenizer(
                        X_test, truncation=True, padding=True, max_length=128,
                        return_tensors="pt"
                    )
                    
                    # Inference
                    with torch.no_grad():
                        outputs = model(
                            input_ids=encodings["input_ids"].to(device),
                            attention_mask=encodings["attention_mask"].to(device)
                        )
                        logits = outputs.logits
                        predictions = torch.argmax(logits, dim=-1).cpu().numpy()
                    
                    # Metrics
                    acc = accuracy_score(y_test_enc, predictions)
                    prec, rec, f1, _ = precision_recall_fscore_support(
                        y_test_enc, predictions, average="macro", zero_division=0
                    )
                    cm = confusion_matrix(y_test_enc, predictions).tolist()
                    
                    metrics = {
                        "accuracy": float(acc),
                        "precision_macro": float(prec),
                        "recall_macro": float(rec),
                        "f1_macro": float(f1),
                        "f1_weighted": float(f1_score(y_test_enc, predictions, average="weighted", zero_division=0)),
                        "confusion_matrix": cm,
                        "model_name": f"Transformer ({model_name})",
                        "device": str(device),
                        "status": "success"
                    }
                    
                    key = f"{dataset_name}::{model_name}"
                    all_metrics[key] = metrics
                    
                    log_msg(f"    F1={f1:.4f}, Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}")
                    
                    # Cleanup
                    del model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                except Exception as e:
                    log_msg(f"    ❌ Error: {e}")
                    key = f"{dataset_name}::{model_name}"
                    all_metrics[key] = {"status": "failed", "error": str(e)}
        
        except Exception as e:
            log_msg(f"  ❌ Dataset error: {e}")
    
    # Save metrics
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    
    log_msg(f"\n✅ Metrics saved to {metrics_file}")
    return all_metrics

def update_comparison_tables(metrics):
    """Update comparison CSVs with real transformer metrics"""
    import pandas as pd
    
    output_dir = PROJECT_ROOT / "research_output"
    
    # Group metrics by dataset
    by_dataset = {}
    for key, metric in metrics.items():
        if metric.get("status") == "success":
            dataset, model = key.split("::")
            if dataset not in by_dataset:
                by_dataset[dataset] = {}
            by_dataset[dataset][model] = metric
    
    # Update comparison tables
    for dataset, dataset_metrics in by_dataset.items():
        csv_path = output_dir / f"comparison_table_{dataset}.csv"
        
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            log_msg(f"\n📝 Updating {csv_path.name}")
            
            # Update transformer rows
            for model_name, metric_data in dataset_metrics.items():
                transformer_name = f"Transformer ({model_name})"
                
                # Find and update row
                mask = df['Model'].str.contains(model_name, case=False, na=False)
                if mask.any():
                    idx = df[mask].index[0]
                    df.loc[idx, 'Accuracy'] = round(metric_data.get('accuracy', 0), 4)
                    df.loc[idx, 'F1-Macro'] = round(metric_data.get('f1_macro', 0), 4)
                    df.loc[idx, 'Precision(M)'] = round(metric_data.get('precision_macro', 0), 4)
                    df.loc[idx, 'Recall(M)'] = round(metric_data.get('recall_macro', 0), 4)
                    log_msg(f"  Updated: {transformer_name}")
            
            # Save updated CSV
            df.to_csv(csv_path, index=False)
            log_msg(f"  ✅ Saved: {csv_path.name}")

def main():
    log_msg("=" * 100)
    log_msg("COMPREHENSIVE METRICS COLLECTION & TABLE UPDATE")
    log_msg("=" * 100)
    
    # Collect metrics
    log_msg("\n🔄 Phase 1: Collecting metrics from trained models...")
    metrics = collect_all_metrics()
    
    log_msg(f"\n✅ Collected metrics for {len(metrics)} models")
    
    # Update tables
    log_msg("\n🔄 Phase 2: Updating comparison tables...")
    update_comparison_tables(metrics)
    
    log_msg("\n" + "=" * 100)
    log_msg("✅ METRICS COLLECTION COMPLETE")
    log_msg("=" * 100)

if __name__ == "__main__":
    main()
