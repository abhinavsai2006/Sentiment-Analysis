#!/usr/bin/env python3
"""
Load trained BERT models from hf_runs and compute metrics on test data
"""

import sys
import os
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

def load_and_evaluate_transformers():
    """Load trained models from hf_runs and evaluate them"""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score
    import numpy as np
    from pipeline import load_airline, load_imdb, load_stock, load_twitter_large
    
    hf_runs_root = PROJECT_ROOT / "research_output" / "hf_runs"
    
    results = {}
    
    # Load airline dataset for testing
    texts, labels = load_airline(max_samples=400)
    if not texts:
        print("❌ Airline dataset not found")
        return results
    
    # Split into train/test
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42
    )
    
    print(f"Loaded {len(X_test)} test samples")
    
    # Find and evaluate airline models
    airline_dir = hf_runs_root / "airline" / "distilbert-base-uncased"
    if airline_dir.exists():
        # Find the latest run directory
        run_dirs = sorted(airline_dir.glob("*"))
        if run_dirs:
            latest_run = run_dirs[-1]
            print(f"\n  Loading from: {latest_run}")
            
            try:
                # Load model and tokenizer
                model = AutoModelForSequenceClassification.from_pretrained(str(latest_run))
                tokenizer = AutoTokenizer.from_pretrained(str(latest_run))
                
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model.to(device)
                model.eval()
                
                # Encode test data
                encodings = tokenizer(
                    X_test, truncation=True, padding=True, max_length=128,
                    return_tensors="pt"
                )
                
                # Run inference
                with torch.no_grad():
                    outputs = model(
                        input_ids=encodings["input_ids"].to(device),
                        attention_mask=encodings["attention_mask"].to(device)
                    )
                    logits = outputs.logits
                    predictions = torch.argmax(logits, dim=-1).cpu().numpy()
                
                # Compute metrics
                # Convert labels to 0-based indices
                unique_labels = sorted(set(y_test))
                label2id = {l: i for i, l in enumerate(unique_labels)}
                y_test_enc = [label2id[l] for l in y_test]
                
                acc = accuracy_score(y_test_enc, predictions)
                prec, rec, f1, _ = precision_recall_fscore_support(
                    y_test_enc, predictions, average="macro", zero_division=0
                )
                
                results["distilbert-base-uncased"] = {
                    "accuracy": float(acc),
                    "precision_macro": float(prec),
                    "recall_macro": float(rec),
                    "f1_macro": float(f1),
                    "status": "SUCCESS"
                }
                
                print(f"    ✅ distilbert-base-uncased: F1={f1:.4f}, Acc={acc:.4f}")
                
            except Exception as e:
                print(f"    ❌ Failed to load/evaluate: {e}")
                results["distilbert-base-uncased"] = {"status": "FAILED", "error": str(e)}
    
    return results

if __name__ == "__main__":
    print("=" * 100)
    print("TRANSFORMER MODEL DIAGNOSTIC")
    print("=" * 100)
    
    results = load_and_evaluate_transformers()
    
    print("\n" + "=" * 100)
    print("RESULTS")
    print("=" * 100)
    print(json.dumps(results, indent=2))
