#!/usr/bin/env python3
"""
Quick BERT validation - test selected transformers
"""

import sys
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_models import train_bert
from pipeline import load_airline

def test_bert_quick():
    """Quick test of all 4 BERT variants"""
    print("\n" + "="*100)
    print("BERT QUICK VALIDATION - Testing 3 transformers")
    print("="*100)
    
    # Load small airline dataset
    texts, labels = load_airline(max_samples=240)
    test_texts, test_labels = texts[:80], labels[:80]  # Use subset for test
    texts, labels = texts[80:], labels[80:]  # Use rest for training
    
    models = [
        "distilbert-base-uncased",
        "roberta-base",
        "vinai/bertweet-base"
    ]
    
    results = {}
    for model_name in models:
        print(f"\n🔬 Testing: {model_name}")
        try:
            # Test with minimal settings
            result = train_bert(
                X_train_texts=texts,
                y_train=labels,
                X_test_texts=test_texts,
                y_test=test_labels,
                model_name=model_name,
                epochs=1,
                batch_size=8,
                run_tag="validation"
            )
            
            f1 = result.get("f1_macro", result.get("f1", 0)) if isinstance(result, dict) else 0
            has_error = isinstance(result, dict) and bool(result.get("error"))
            if has_error or f1 <= 0:
                err_msg = result.get("error", "zero/invalid metric") if isinstance(result, dict) else "invalid result"
                print(f"  ❌ {model_name}: F1={f1:.4f} | {str(err_msg)[:120]}")
                results[model_name] = {"status": "failed", "f1": f1, "error": str(err_msg)[:120]}
            else:
                print(f"  ✅ {model_name}: F1={f1:.4f}")
                results[model_name] = {"status": "ok", "f1": f1}
            
        except Exception as e:
            print(f"  ❌ {model_name}: {str(e)[:100]}")
            results[model_name] = {"status": "failed", "error": str(e)[:100]}
    
    # Summary
    print("\n" + "="*100)
    print("SUMMARY")
    print("="*100)
    success = sum(1 for r in results.values() if r["status"] == "ok")
    print(f"✅ Passed: {success}/{len(models)}")
    
    for model_name, result in results.items():
        status = "✅" if result["status"] == "ok" else "❌"
        print(f"  {status} {model_name}")
    
    return success == 4

if __name__ == "__main__":
    success = test_bert_quick()
    sys.exit(0 if success else 1)
