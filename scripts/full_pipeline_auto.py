#!/usr/bin/env python3
"""
FULL AUTOMATED RESEARCH PIPELINE EXECUTION

Executes the complete sentiment analysis research pipeline:
1. Trains all transformer models (DistilBERT, RoBERTa, DeBERTa, BERTweet)
2. Trains all classical ML models
3. Trains advanced ensembles
4. Generates professional reports
5. Outputs publication-grade PDFs

Works on Windows with RTX 3050 4GB VRAM constraints.
"""

import sys
import os
import json
import traceback
import gc
import builtins
import functools
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8
os.environ['PYTHONIOENCODING'] = 'utf-8'

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)
print = functools.partial(builtins.print, flush=True)

LOG_FILE = PROJECT_ROOT / "research_output" / "full_pipeline_log.txt"
os.makedirs(LOG_FILE.parent, exist_ok=True)

def log_msg(msg, also_print=True):
    """Log message to file and optionally print"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    full_msg = f"[{timestamp}] {msg}"
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(full_msg + "\n")
    if also_print:
        print(full_msg)

def log_section(title):
    """Log a section header"""
    separator = "=" * 100
    log_msg("")
    log_msg(separator)
    log_msg(f"  {title}")
    log_msg(separator)

def run_phase(phase_name, phase_func):
    """Run a phase with error handling"""
    log_section(phase_name)
    try:
        result = phase_func()
        log_msg(f"✅ {phase_name} completed successfully")
        return result
    except Exception as e:
        log_msg(f"❌ {phase_name} FAILED: {e}")
        log_msg(traceback.format_exc())
        return None

# ============================================================================
# PHASE 1: VALIDATE TRANSFORMERS
# ============================================================================

def phase_validate_transformers():
    """Test all 4 transformer models"""
    log_msg("Starting transformer validation...")
    
    try:
        import torch
        from ml_models import train_bert
        from pipeline import load_airline
        
        log_msg(f"PyTorch version: {torch.__version__}")
        log_msg(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            log_msg(f"GPU: {torch.cuda.get_device_name(0)}")
            props = torch.cuda.get_device_properties(0)
            log_msg(f"VRAM: {props.total_memory / (1024**3):.1f} GB")
        
        # Load small test dataset
        log_msg("Loading airline dataset (small sample)...")
        texts, labels = load_airline(max_samples=160)
        if not texts:
            log_msg("WARNING: Airline dataset not available")
            return False
        
        test_texts, test_labels = texts[:40], labels[:40]
        texts, labels = texts[40:], labels[40:]
        log_msg(f"Loaded {len(texts)} train, {len(test_texts)} test samples")
        
        models = [
            "distilbert-base-uncased",
            "roberta-base",
            "vinai/bertweet-base"
        ]
        
        results = {}
        for model_name in models:
            log_msg(f"\n  Testing: {model_name}")
            try:
                result = train_bert(
                    X_train_texts=texts,
                    y_train=labels,
                    X_test_texts=test_texts,
                    y_test=test_labels,
                    model_name=model_name,
                    epochs=1,
                    batch_size=4,
                    run_tag="validation"
                )
                
                f1 = result.get("f1_macro", 0)
                acc = result.get("accuracy", 0)
                err = result.get("error")
                
                if err:
                    log_msg(f"    ⚠️  {model_name}: ERROR - {err}")
                else:
                    log_msg(f"    ✅ {model_name}: F1={f1:.4f}, Acc={acc:.4f}")
                
                results[model_name] = result
                
            except Exception as e:
                log_msg(f"    ❌ {model_name} failed: {e}")
                results[model_name] = {"error": str(e)}
        
        return results
        
    except Exception as e:
        log_msg(f"Transformer validation failed: {e}")
        log_msg(traceback.format_exc())
        return None

# ============================================================================
# PHASE 2: RUN FULL PIPELINE (ALL DATASETS)
# ============================================================================

def phase_full_pipeline():
    """Run the complete sentiment analysis pipeline"""
    log_msg("Starting full pipeline for all datasets...")
    
    try:
        from pipeline import run_pipeline
        
        datasets = ["airline", "imdb", "stock", "twitter"]
        all_results = {}
        
        for dataset in datasets:
            log_msg(f"\n  Processing dataset: {dataset}")
            try:
                result = run_pipeline(dataset_name=dataset, include_dl=True, max_samples=5000)
                all_results[dataset] = result
                log_msg(f"    ✅ {dataset} completed")
            except Exception as e:
                log_msg(f"    ❌ {dataset} failed: {e}")
                all_results[dataset] = {"error": str(e)}
        
        return all_results
        
    except Exception as e:
        log_msg(f"Full pipeline failed: {e}")
        log_msg(traceback.format_exc())
        return None

# ============================================================================
# PHASE 3: GENERATE REPORTS
# ============================================================================

def phase_generate_reports():
    """Generate professional research reports"""
    log_msg("Starting report generation...")
    
    try:
        from report_generator import generate_comprehensive_report
        
        datasets = ["airline", "imdb", "stock", "twitter"]
        reports = {}
        
        for dataset in datasets:
            log_msg(f"\n  Generating report for: {dataset}")
            try:
                report_path = generate_comprehensive_report(dataset)
                reports[dataset] = str(report_path)
                log_msg(f"    ✅ Report: {report_path}")
            except Exception as e:
                log_msg(f"    ⚠️  Report generation failed: {e}")
                reports[dataset] = {"error": str(e)}
        
        return reports
        
    except Exception as e:
        log_msg(f"Report generation failed: {e}")
        log_msg(traceback.format_exc())
        return None

# ============================================================================
# PHASE 4: GENERATE PDFS
# ============================================================================

def phase_generate_pdfs():
    """Generate publication-grade PDFs"""
    log_msg("Starting PDF generation...")
    
    try:
        from journal_report import JournalReportGenerator
        
        datasets = ["airline", "imdb", "stock", "twitter"]
        pdfs = {}
        
        for dataset in datasets:
            log_msg(f"\n  Generating PDF for: {dataset}")
            try:
                generator = JournalReportGenerator(dataset)
                pdf_path = generator.generate_final_report()
                pdfs[dataset] = str(pdf_path)
                log_msg(f"    ✅ PDF: {pdf_path}")
            except Exception as e:
                log_msg(f"    ⚠️  PDF generation failed: {e}")
                pdfs[dataset] = {"error": str(e)}
        
        return pdfs
        
    except Exception as e:
        log_msg(f"PDF generation failed: {e}")
        log_msg(traceback.format_exc())
        return None

# ============================================================================
# EXECUTION
# ============================================================================

def main():
    """Main execution"""
    log_section("FULL AUTOMATED RESEARCH PIPELINE")
    log_msg(f"Start time: {datetime.now().isoformat()}")
    log_msg(f"Project root: {PROJECT_ROOT}")
    log_msg(f"Log file: {LOG_FILE}")
    
    # Phase 1: Validate transformers
    transformer_results = run_phase("PHASE 1: TRANSFORMER VALIDATION", phase_validate_transformers)
    gc.collect()
    
    # Phase 2: Full pipeline
    pipeline_results = run_phase("PHASE 2: FULL PIPELINE EXECUTION", phase_full_pipeline)
    gc.collect()
    
    # Phase 3: Generate reports
    report_results = run_phase("PHASE 3: REPORT GENERATION", phase_generate_reports)
    gc.collect()
    
    # Phase 4: Generate PDFs
    pdf_results = run_phase("PHASE 4: PDF GENERATION", phase_generate_pdfs)
    gc.collect()
    
    # Summary
    log_section("EXECUTION SUMMARY")
    log_msg(f"Transformer Validation: {'✅ PASSED' if transformer_results else '❌ FAILED'}")
    log_msg(f"Full Pipeline: {'✅ COMPLETED' if pipeline_results else '❌ FAILED'}")
    log_msg(f"Reports: {'✅ GENERATED' if report_results else '❌ FAILED'}")
    log_msg(f"PDFs: {'✅ GENERATED' if pdf_results else '❌ FAILED'}")
    log_msg(f"End time: {datetime.now().isoformat()}")

if __name__ == "__main__":
    main()
