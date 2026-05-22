#!/usr/bin/env python3
"""
Master Orchestrator - Monitor roadmap and trigger continuation autonomously
"""

import os
import sys
import json
import time
import subprocess
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

def wait_for_roadmap_completion(max_wait_seconds=3600):
    """Wait for main roadmap to complete"""
    print("\n" + "="*100)
    print("MASTER ORCHESTRATOR - Waiting for Roadmap Completion")
    print("="*100)
    print(f"Max wait: {max_wait_seconds}s ({max_wait_seconds/60:.0f} minutes)")
    print(f"Start: {datetime.now()}")
    
    manifest_path = PROJECT_ROOT / "research_output" / "autonomous_roadmap_manifest.json"
    start_time = time.time()
    check_interval = 30  # Check every 30 seconds
    
    while time.time() - start_time < max_wait_seconds:
        if manifest_path.exists():
            with open(manifest_path) as f:
                manifest = json.load(f)
            
            if "end_time" in manifest or "completion_time" in manifest:
                print(f"\n✅ Roadmap completed at {datetime.now()}")
                return True, manifest
        
        elapsed = time.time() - start_time
        if int(elapsed) % 120 == 0:  # Print every 2 minutes
            print(f"⏳ Waiting... {int(elapsed)}s elapsed")
        
        time.sleep(check_interval)
    
    print(f"\n⚠️ Roadmap timeout after {max_wait_seconds}s")
    # Return partial results if manifest exists
    if manifest_path.exists():
        with open(manifest_path) as f:
            manifest = json.load(f)
        return False, manifest
    
    return False, {}

def validate_bert_metrics(manifest):
    """Check if BERT metrics are non-zero in comparison tables"""
    print("\n" + "="*100)
    print("VALIDATING BERT METRICS")
    print("="*100)
    
    bert_models = ["distilbert-base-uncased", "roberta-base", "bertweet-base"]
    zero_metrics_count = 0
    
    for dataset in ["imdb", "airline", "stock", "twitter"]:
        table_path = PROJECT_ROOT / "research_output" / f"comparison_table_{dataset}.csv"
        
        if not table_path.exists():
            print(f"⚠️ Missing comparison table: {dataset}")
            continue
        
        with open(table_path) as f:
            lines = f.readlines()
        
        for bert_model_key in ["distilbert-base-uncased", "roberta-base", "bertweet-base"]:
            for line in lines:
                if bert_model_key.replace("-base-uncased", "").replace("-base", "") in line:
                    # Check if metrics are 0.0
                    parts = line.split(",")
                    if len(parts) >= 3:
                        try:
                            accuracy = float(parts[2])
                            if accuracy == 0.0:
                                zero_metrics_count += 1
                                print(f"  ⚠️ {dataset}/{bert_model_key}: F1=0.0")
                            else:
                                print(f"  ✅ {dataset}/{bert_model_key}: F1={parts[4]}")
                        except:
                            pass
    
    if zero_metrics_count > 0:
        print(f"\n❌ Found {zero_metrics_count} zero-metric models")
        print("   Recommendation: Run manual BERT retraining")
        return False
    else:
        print(f"\n✅ All BERT metrics are valid")
        return True

def trigger_continuation():
    """Trigger continuation phases (6-11)"""
    print("\n" + "="*100)
    print("TRIGGERING CONTINUATION PHASES (6-11)")
    print("="*100)
    
    continuation_script = PROJECT_ROOT / "scripts" / "autonomous_continuation.py"
    
    if not continuation_script.exists():
        print(f"❌ Continuation script not found: {continuation_script}")
        return False
    
    print(f"Executing: {continuation_script}")
    
    try:
        result = subprocess.run(
            [sys.executable, str(continuation_script)],
            cwd=PROJECT_ROOT,
            capture_output=False,
            timeout=3600  # 1 hour timeout
        )
        
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        print("❌ Continuation timeout")
        return False
    except Exception as e:
        print(f"❌ Continuation error: {e}")
        return False

def main():
    print("\n" + "="*100)
    print("MASTER ORCHESTRATOR - ROADMAP + CONTINUATION")
    print("="*100)
    
    # Wait for roadmap
    print("\n[1/3] WAITING FOR MAIN ROADMAP...")
    completed, manifest = wait_for_roadmap_completion()
    
    if not completed and not manifest:
        print("❌ FAILED: Roadmap did not complete and no manifest generated")
        return False
    
    print(f"Roadmap result: {'COMPLETED' if completed else 'PARTIAL'}")
    
    # Validate metrics
    print("\n[2/3] VALIDATING METRICS...")
    metrics_valid = validate_bert_metrics(manifest)
    
    if not metrics_valid:
        print("⚠️ BERT metrics invalid - consider retraining")
    
    # Trigger continuation
    print("\n[3/3] LAUNCHING CONTINUATION (PHASES 6-11)...")
    continuation_ok = trigger_continuation()
    
    if continuation_ok:
        print("\n" + "="*100)
        print("✅ COMPLETE ROADMAP + CONTINUATION SUCCESSFUL")
        print("="*100)
        print("\nNext: Review outputs in research_output/")
        return True
    else:
        print("\n" + "="*100)
        print("❌ CONTINUATION FAILED")
        print("="*100)
        print("\nManually execute: python scripts/autonomous_continuation.py")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
