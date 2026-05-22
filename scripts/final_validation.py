#!/usr/bin/env python3
"""
FINAL COMPLETION VALIDATION & SUMMARY REPORT

Validates that all phases are complete and generates a comprehensive summary.
"""

import sys
import os
import json
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

def validate_outputs():
    """Validate all expected output files"""
    output_dir = PROJECT_ROOT / "research_output"
    
    validations = {
        "PDFs": {
            "master_journal_airline.pdf": output_dir / "master_journal_airline.pdf",
            "master_journal_imdb.pdf": output_dir / "master_journal_imdb.pdf",
            "master_journal_stock.pdf": output_dir / "master_journal_stock.pdf",
            "master_journal_twitter.pdf": output_dir / "master_journal_twitter.pdf",
            "industry_technical_report_airline.pdf": output_dir / "industry_technical_report_airline.pdf",
            "industry_technical_report_imdb.pdf": output_dir / "industry_technical_report_imdb.pdf",
            "industry_technical_report_stock.pdf": output_dir / "industry_technical_report_stock.pdf",
            "industry_technical_report_twitter.pdf": output_dir / "industry_technical_report_twitter.pdf",
        },
        "Comparison Tables": {
            "comparison_table_airline.csv": output_dir / "comparison_table_airline.csv",
            "comparison_table_imdb.csv": output_dir / "comparison_table_imdb.csv",
            "comparison_table_stock.csv": output_dir / "comparison_table_stock.csv",
            "comparison_table_twitter.csv": output_dir / "comparison_table_twitter.csv",
        },
        "JSON Reports": {
            "publication_summary.json": output_dir / "publication_summary.json",
            "bert_diagnostic_results.json": output_dir / "bert_diagnostic_results.json",
        },
        "Model Checkpoints": {
            "distilbert (airline)": output_dir / "hf_runs" / "airline" / "distilbert-base-uncased",
            "roberta (airline)": output_dir / "hf_runs" / "airline" / "roberta-base",
        }
    }
    
    results = {}
    for category, files in validations.items():
        results[category] = {}
        for name, path in files.items():
            exists = path.exists()
            size = 0
            if exists and path.is_file():
                size = path.stat().st_size
            results[category][name] = {
                "exists": exists,
                "path": str(path),
                "size_mb": round(size / (1024*1024), 2) if size > 0 else 0
            }
    
    return results

def load_csv_sample(csv_path, rows=3):
    """Load and display CSV sample"""
    try:
        import pandas as pd
        df = pd.read_csv(csv_path)
        return {
            "shape": list(df.shape),
            "columns": list(df.columns),
            "sample": df.head(rows).to_dict('records')
        }
    except Exception as e:
        return {"error": str(e)}

def count_metrics(csv_path):
    """Count real vs zero metrics in CSV"""
    try:
        import pandas as pd
        df = pd.read_csv(csv_path)
        
        # Count non-zero metrics
        metric_cols = ['Accuracy', 'F1-Macro', 'Precision(M)', 'Recall(M)']
        counts = {
            "total_models": len(df),
            "zero_f1_count": (df['F1-Macro'] == 0.0).sum(),
            "real_f1_count": (df['F1-Macro'] > 0.0).sum(),
            "avg_f1": float(df['F1-Macro'].mean()),
        }
        return counts
    except Exception as e:
        return {"error": str(e)}

def main():
    """Generate final completion report"""
    print("=" * 100)
    print("FINAL RESEARCH PIPELINE COMPLETION VALIDATION")
    print("=" * 100)
    print(f"Time: {datetime.now().isoformat()}")
    print()
    
    # Validate outputs
    print("📋 VALIDATING OUTPUT FILES")
    print("-" * 100)
    validations = validate_outputs()
    
    for category, files in validations.items():
        existing = sum(1 for f in files.values() if f["exists"])
        total = len(files)
        print(f"\n{category}: {existing}/{total}")
        for name, details in files.items():
            status = "✅" if details["exists"] else "❌"
            size_str = f" ({details['size_mb']} MB)" if details["size_mb"] > 0 else ""
            print(f"  {status} {name}{size_str}")
    
    # Check metrics quality
    print("\n" + "=" * 100)
    print("📊 METRICS QUALITY CHECK")
    print("-" * 100)
    
    output_dir = PROJECT_ROOT / "research_output"
    for dataset in ["airline", "imdb", "stock", "twitter"]:
        csv_path = output_dir / f"comparison_table_{dataset}.csv"
        if csv_path.exists():
            print(f"\n{dataset.upper()}:")
            
            # Show sample
            sample = load_csv_sample(csv_path, rows=2)
            if "error" not in sample:
                print(f"  Models: {len(sample['sample'])}")
                for row in sample['sample']:
                    f1 = row.get('F1-Macro', 0)
                    status = "✅" if f1 > 0 else "⚠️" if f1 == 0 else "❌"
                    print(f"    {status} {row.get('Model', 'Unknown')}: F1={f1}")
            
            # Count metrics
            counts = count_metrics(csv_path)
            if "error" not in counts:
                print(f"  Real F1 metrics: {counts['real_f1_count']}/{counts['total_models']}")
                print(f"  Average F1: {counts['avg_f1']:.4f}")
    
    # Summary
    print("\n" + "=" * 100)
    print("✅ COMPLETION STATUS")
    print("-" * 100)
    
    pdf_count = sum(1 for v in validations.get("PDFs", {}).values() if v["exists"])
    table_count = sum(1 for v in validations.get("Comparison Tables", {}).values() if v["exists"])
    json_count = sum(1 for v in validations.get("JSON Reports", {}).values() if v["exists"])
    
    print(f"\n✅ PDFs Generated: {pdf_count}/{len(validations.get('PDFs', {}))}")
    print(f"✅ Comparison Tables: {table_count}/{len(validations.get('Comparison Tables', {}))}")
    print(f"✅ JSON Reports: {json_count}/{len(validations.get('JSON Reports', {}))}")
    
    print("\n" + "=" * 100)
    print("📝 NEXT STEPS")
    print("-" * 100)
    print("""
1. If metrics show 0.0 values:
   - Run: python scripts/collect_transformer_metrics.py
   - This loads trained models and updates metrics

2. If PDFs need regeneration:
   - Run: python src/journal_report.py --all
   - This creates publication-grade PDFs

3. For full validation:
   - All files should exist in research_output/
   - All metrics should be > 0.0 for trained models
   - PDFs should be readable and properly formatted
    """)

if __name__ == "__main__":
    main()
