#!/usr/bin/env python3
"""
Manual BERT Retraining - Fix DeBERTa and BERTweet zero metrics
"""

import sys
import torch
import builtins
import functools
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)
print = functools.partial(builtins.print, flush=True)

from pipeline import load_airline, load_imdb, load_stock, load_twitter_large
from ml_models import train_bert

def test_single_bert(model_name, dataset_name, max_samples=300):
    """Test single BERT model on dataset"""
    print(f"\n🔬 Testing: {model_name} on {dataset_name}")
    
    # Load data
    loaders = {
        "airline": lambda: load_airline(max_samples),
        "imdb": lambda: load_imdb(max_samples),
        "stock": lambda: load_stock(max_samples),
        "twitter": lambda: load_twitter_large(max_samples)
    }
    
    texts, labels = loaders[dataset_name]()
    test_size = max(10, len(texts) // 5)
    test_texts = texts[:test_size]
    test_labels = labels[:test_size]
    texts = texts[test_size:]
    labels = labels[test_size:]
    
    print(f"  Train: {len(texts)} samples")
    print(f"  Test: {len(test_texts)} samples")
    
    try:
        result = train_bert(
            X_train_texts=texts,
            y_train=labels,
            X_test_texts=test_texts,
            y_test=test_labels,
            model_name=model_name,
            epochs=1,
            batch_size=8,
            run_tag=f"manual_fix_{dataset_name}",
            max_train_samples=len(texts)
        )
        
        f1 = result.get("f1_macro", result.get("f1", 0)) if isinstance(result, dict) else 0
        
        if f1 > 0:
            print(f"  ✅ SUCCESS: F1={f1:.4f}")
            return f1
        else:
            print(f"  ❌ FAILED: F1={f1:.4f}")
            return 0
            
    except Exception as e:
        print(f"  ❌ ERROR: {str(e)[:200]}")
        return 0

def main():
    print("\n" + "="*100)
    print("MANUAL BERT RETRAINING - Fix BERTweet")
    print("="*100)
    
    # Check dependencies first
    print("\n[1] Checking Dependencies...")
    try:
        import tiktoken
        print("  ✅ tiktoken installed")
    except ImportError:
        print("  ❌ tiktoken NOT installed - install with: pip install tiktoken")
        return False
    
    try:
        import sentencepiece
        print("  ✅ sentencepiece installed")
    except ImportError:
        print("  ❌ sentencepiece NOT installed - install with: pip install sentencepiece")
        return False
    
    try:
        import emoji
        print("  ✅ emoji installed")
    except ImportError:
        print("  ❌ emoji NOT installed - install with: pip install emoji==0.6.0")
        return False
    
    # Test problematic models
    print("\n[2] Testing Problematic Models...")
    
    problematic = [
        ("vinai/bertweet-base", "airline"),
    ]
    
    results = {}
    for model_name, dataset in problematic:
        f1 = test_single_bert(model_name, dataset, max_samples=200)
        results[f"{model_name}_{dataset}"] = f1
    
    # Summary
    print("\n" + "="*100)
    print("SUMMARY")
    print("="*100)
    
    success_count = sum(1 for f1 in results.values() if f1 > 0)
    total = len(results)
    
    for test_name, f1 in results.items():
        status = "✅" if f1 > 0 else "❌"
        print(f"  {status} {test_name}: F1={f1:.4f}")
    
    print(f"\nPassed: {success_count}/{total}")
    
    if success_count == total:
        print("\n✅ All models working - ready for full retraining")
        return True
    else:
        print("\n❌ Some models still failing")
        print("\nTroubleshooting:")
        print("1. Clear HuggingFace cache: rm -rf ~/.cache/huggingface/hub/models--microsoft*")
        print("2. Upgrade transformers: pip install --upgrade transformers")
        print("3. Check torch compatibility: python -c 'import torch; print(torch.__version__)'")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
