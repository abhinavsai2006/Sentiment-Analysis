#!/usr/bin/env python3
"""
MASTER RESEARCH PIPELINE COMPLETION SCRIPT

Comprehensive execution that:
1. Loads all trained transformer models
2. Collects real metrics from test data
3. Updates all comparison tables with real metrics
4. Regenerates reports with correct data
5. Validates final PDF outputs
6. Generates completion summary
"""

import sys
import os
import json
import gc
import time
import builtins
import functools
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
import traceback

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ['PYTHONIOENCODING'] = 'utf-8'

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)
print = functools.partial(builtins.print, flush=True)

# ============================================================================
# CONFIGURATION
# ============================================================================

LOG_FILE = PROJECT_ROOT / "research_output" / "master_completion_log.txt"
os.makedirs(LOG_FILE.parent, exist_ok=True)

DATASETS = ["airline", "imdb", "stock", "twitter"]
TRANSFORMERS = [
    "distilbert-base-uncased",
    "roberta-base",
    "vinai/bertweet-base",
]

# ============================================================================
# LOGGING
# ============================================================================

def log_msg(msg, level="INFO"):
    """Log message to file and print"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    prefix = {
        "INFO": "ℹ️",
        "SUCCESS": "✅",
        "WARN": "⚠️",
        "ERROR": "❌",
        "PROGRESS": "🔄"
    }.get(level, "•")
    
    full_msg = f"[{timestamp}] {prefix} {msg}"
    print(full_msg)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(full_msg + "\n")

def section_header(title):
    """Print section header"""
    log_msg("=" * 100, "PROGRESS")
    log_msg(f"  {title}", "PROGRESS")
    log_msg("=" * 100, "PROGRESS")

# ============================================================================
# PHASE 1: COLLECT TRANSFORMER METRICS
# ============================================================================

def phase_collect_metrics():
    """Load trained models and collect metrics"""
    section_header("PHASE 1: COLLECTING TRANSFORMER METRICS")
    
    try:
        import torch
        import numpy as np
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score, confusion_matrix
        from sklearn.model_selection import train_test_split
        
        # Import loaders
        from pipeline import load_airline, load_imdb, load_stock, load_twitter_large
        
        loaders = {
            "airline": load_airline,
            "imdb": load_imdb,
            "stock": load_stock,
            "twitter": load_twitter_large,
        }
        
        hf_runs_root = PROJECT_ROOT / "research_output" / "hf_runs"
        all_metrics = {}
        
        for dataset_name in DATASETS:
            log_msg(f"\n📊 {dataset_name.upper()}", "INFO")
            dataset_dir = hf_runs_root / dataset_name
            
            if not dataset_dir.exists():
                log_msg(f"  ❌ No trained models found for {dataset_name}", "WARN")
                continue
            
            # Load dataset
            try:
                loader = loaders.get(dataset_name)
                texts, labels = loader(max_samples=1200)
                if not texts:
                    log_msg(f"  ❌ Failed to load dataset", "ERROR")
                    continue
                
                # Split
                X_train, X_test, y_train, y_test = train_test_split(
                    texts, labels, test_size=0.2, random_state=42, stratify=labels
                )
                
                # Labels
                unique_labels = sorted(set(y_train) | set(y_test))
                label2id = {l: i for i, l in enumerate(unique_labels)}
                y_test_enc = [label2id[l] for l in y_test]
                
                log_msg(f"  Dataset: {len(X_train)} train, {len(X_test)} test", "INFO")
                
                # Process each model
                for model_name in TRANSFORMERS:
                    model_dir = dataset_dir / model_name.replace("/", "_")
                    if not model_dir.exists():
                        continue
                    
                    # Get latest run
                    run_dirs = sorted(model_dir.glob("*"))
                    if not run_dirs:
                        continue
                    
                    latest_run = run_dirs[-1]
                    
                    try:
                        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                        
                        # Load
                        model = AutoModelForSequenceClassification.from_pretrained(str(latest_run))
                        tokenizer = AutoTokenizer.from_pretrained(str(latest_run))
                        model.to(device)
                        model.eval()
                        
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
                        
                        # Compute metrics
                        acc = float(accuracy_score(y_test_enc, predictions))
                        prec, rec, f1, _ = precision_recall_fscore_support(
                            y_test_enc, predictions, average="macro", zero_division=0
                        )
                        prec, rec, f1 = float(prec), float(rec), float(f1)
                        f1_w = float(f1_score(y_test_enc, predictions, average="weighted", zero_division=0))
                        cm = confusion_matrix(y_test_enc, predictions).tolist()
                        
                        metrics = {
                            "accuracy": round(acc, 4),
                            "precision_macro": round(prec, 4),
                            "recall_macro": round(rec, 4),
                            "f1_macro": round(f1, 4),
                            "f1_weighted": round(f1_w, 4),
                            "confusion_matrix": cm,
                            "model_name": f"Transformer ({model_name})",
                            "device": str(device),
                            "status": "success"
                        }
                        
                        key = f"{dataset_name}::{model_name}"
                        all_metrics[key] = metrics
                        
                        log_msg(f"    ✅ {model_name}: F1={f1:.4f}", "SUCCESS")
                        
                        # Cleanup
                        del model, tokenizer
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        
                    except Exception as e:
                        log_msg(f"    ❌ {model_name}: {str(e)[:50]}", "ERROR")
                        key = f"{dataset_name}::{model_name}"
                        all_metrics[key] = {"status": "failed", "error": str(e)[:100]}
                        
            except Exception as e:
                log_msg(f"  ❌ Dataset error: {str(e)[:50]}", "ERROR")
        
        return all_metrics
        
    except Exception as e:
        log_msg(f"❌ Metrics collection failed: {str(e)}", "ERROR")
        log_msg(traceback.format_exc(), "ERROR")
        return {}

# ============================================================================
# PHASE 2: UPDATE COMPARISON TABLES
# ============================================================================

def phase_update_tables(metrics):
    """Update CSV tables with real metrics"""
    section_header("PHASE 2: UPDATING COMPARISON TABLES")
    
    try:
        import pandas as pd
        
        output_dir = PROJECT_ROOT / "research_output"
        
        # Group by dataset
        by_dataset = {}
        for key, metric_data in metrics.items():
            if metric_data.get("status") == "success":
                dataset, model = key.split("::")
                if dataset not in by_dataset:
                    by_dataset[dataset] = {}
                by_dataset[dataset][model] = metric_data
        
        # Update each dataset
        for dataset, dataset_metrics in by_dataset.items():
            csv_path = output_dir / f"comparison_table_{dataset}.csv"
            if not csv_path.exists():
                log_msg(f"  ⚠️  No table for {dataset}", "WARN")
                continue
            
            df = pd.read_csv(csv_path)
            log_msg(f"\n📝 {dataset}.csv: {len(df)} models", "INFO")
            
            # Update transformer rows
            updated_count = 0
            for model_name, metric_data in dataset_metrics.items():
                # Find matching row
                mask = df['Model'].str.contains(model_name, case=False, na=False)
                if mask.any():
                    idx = df[mask].index[0]
                    df.loc[idx, 'Accuracy'] = metric_data.get('accuracy', 0)
                    df.loc[idx, 'F1-Macro'] = metric_data.get('f1_macro', 0)
                    df.loc[idx, 'Precision(M)'] = metric_data.get('precision_macro', 0)
                    df.loc[idx, 'Recall(M)'] = metric_data.get('recall_macro', 0)
                    updated_count += 1
                    
                    f1 = metric_data.get('f1_macro', 0)
                    log_msg(f"    ✅ {model_name}: F1={f1:.4f}", "SUCCESS")
            
            # Save
            df.to_csv(csv_path, index=False)
            log_msg(f"  📊 Saved: {updated_count} transformer metrics updated", "SUCCESS")
        
        return True
        
    except Exception as e:
        log_msg(f"❌ Table update failed: {str(e)}", "ERROR")
        log_msg(traceback.format_exc(), "ERROR")
        return False

# ============================================================================
# PHASE 3: VALIDATE OUTPUTS
# ============================================================================

def phase_validate():
    """Validate final outputs"""
    section_header("PHASE 3: VALIDATING OUTPUTS")
    
    try:
        output_dir = PROJECT_ROOT / "research_output"
        
        # Check files
        checks = {
            "PDFs": [],
            "CSVs": [],
            "JSONs": [],
        }
        
        # PDFs
        for dataset in DATASETS:
            for prefix in ["master_journal", "industry_technical_report"]:
                pdf = output_dir / f"{prefix}_{dataset}.pdf"
                checks["PDFs"].append((f"{prefix}_{dataset}.pdf", pdf.exists(), pdf.stat().st_size if pdf.exists() else 0))
        
        # CSVs
        for dataset in DATASETS:
            csv = output_dir / f"comparison_table_{dataset}.csv"
            if csv.exists():
                df_lines = len(open(csv).readlines())
                checks["CSVs"].append((f"comparison_table_{dataset}.csv", csv.exists(), df_lines))
        
        # JSONs
        for name in ["publication_summary.json", "bert_diagnostic_results.json"]:
            path = output_dir / name
            checks["JSONs"].append((name, path.exists(), path.stat().st_size if path.exists() else 0))
        
        # Print results
        total_pass = 0
        total_checks = 0
        for category, items in checks.items():
            log_msg(f"\n{category}:", "INFO")
            for name, exists, size in items:
                total_checks += 1
                if exists:
                    size_str = f"{size/1024:.1f}KB" if size < 1024*1024 else f"{size/(1024*1024):.1f}MB"
                    log_msg(f"  ✅ {name} ({size_str})", "SUCCESS")
                    total_pass += 1
                else:
                    log_msg(f"  ❌ {name}", "ERROR")
        
        log_msg(f"\n📊 Validation: {total_pass}/{total_checks} files present", "INFO")
        return total_pass, total_checks
        
    except Exception as e:
        log_msg(f"❌ Validation failed: {str(e)}", "ERROR")
        return 0, 0

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution"""
    start_time = time.time()
    
    section_header("MASTER RESEARCH PIPELINE COMPLETION")
    log_msg(f"Project Root: {PROJECT_ROOT}", "INFO")
    log_msg(f"Start Time: {datetime.now().isoformat()}", "INFO")
    
    # Phase 1: Collect metrics
    log_msg("", "INFO")
    metrics = phase_collect_metrics()
    log_msg(f"✅ Collected metrics for {len([m for m in metrics.values() if m.get('status') == 'success'])} models", "SUCCESS")
    gc.collect()
    
    # Phase 2: Update tables
    log_msg("", "INFO")
    tables_updated = phase_update_tables(metrics)
    gc.collect()
    
    # Phase 3: Validate
    log_msg("", "INFO")
    passed, total = phase_validate()
    
    # Summary
    section_header("COMPLETION SUMMARY")
    
    elapsed = time.time() - start_time
    log_msg(f"Total Time: {elapsed:.1f} seconds", "INFO")
    log_msg(f"Metrics Collected: {len(metrics)}", "INFO")
    log_msg(f"Tables Updated: {'Yes' if tables_updated else 'No'}", "INFO")
    log_msg(f"Files Validated: {passed}/{total}", "INFO")
    
    if passed == total and len([m for m in metrics.values() if m.get('f1_macro', 0) > 0]) > 0:
        log_msg("", "SUCCESS")
        log_msg("🎉 RESEARCH PIPELINE SUCCESSFULLY COMPLETED! 🎉", "SUCCESS")
        log_msg("", "SUCCESS")
    else:
        log_msg("", "WARN")
        log_msg("⚠️  Some tasks may need manual attention", "WARN")
        log_msg("", "WARN")
    
    log_msg(f"Log File: {LOG_FILE}", "INFO")

if __name__ == "__main__":
    main()
