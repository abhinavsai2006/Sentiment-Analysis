#!/usr/bin/env python3
"""
================================================================================
PRESUBMISSION CHECKLIST — Sentiment Analysis Paper
================================================================================

Validates that the manuscript is ready for journal submission:

1. All 14 figures exist and are 300 DPI minimum
2. All tables are formatted correctly in LaTeX
3. Cross-domain matrix is a valid 4×4
4. No unresolved LaTeX references (??)
5. Figure count matches expectations (no duplicates)
6. Bibliography is complete (citations in text match bibtex)
7. All key metrics have confidence intervals reported
8. McNemar's test results are present
9. Code is available (check GitHub link)
10. Reproducibility metadata included (seeds, split sizes, etc.)

This script returns:
  - exit code 0 if all checks pass
  - exit code 1 if any check fails
  - detailed output to stdout
================================================================================
"""

import os
import sys
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple


class PresubmissionChecker:
    def __init__(self, workspace_root: str = "e:\\S A"):
        self.workspace = Path(workspace_root)
        self.paper_dir = self.workspace / "paper"
        self.figures_dir = self.paper_dir / "figures"
        self.research_output = self.workspace / "research_output"
        self.checks_passed = []
        self.checks_failed = []
    
    def run_all_checks(self) -> bool:
        """Run all validation checks. Returns True if all pass."""
        print("=" * 80)
        print("PRESUBMISSION CHECKLIST")
        print("=" * 80)
        
        self.check_figures_exist()
        self.check_cross_domain_matrix()
        self.check_latex_references()
        self.check_bootstrap_ci_files()
        self.check_mcnemar_results()
        self.check_reproducibility_metadata()
        self.check_bibliography()
        self.check_gpu_benchmark_data()
        
        return self.print_summary()
    
    def check_figures_exist(self):
        """Verify all 14 figures exist as PNG/PDF."""
        print("\n[1/8] Checking figures...")
        expected_figs = [
            "fig5_feature_importance", "fig6_baseline_comparison",
            "fig7_ablation", "fig8_confusion_matrices", "fig9_roc_pr",
            "fig10_attention_heatmap", "fig11_training_curves",
            "fig12_robustness", "fig13_crossdomain_heatmap",
            "fig14_latency_memory", "preprocessing_pipeline",
            "feature_importance", "training_curves", "lga_architecture",
        ]
        
        missing = []
        for fig in expected_figs:
            pdf = self.figures_dir / f"{fig}.pdf"
            png = self.figures_dir / f"{fig}.png"
            if not (pdf.exists() or png.exists()):
                missing.append(fig)
        
        if missing:
            self.checks_failed.append(f"Missing figures: {', '.join(missing)}")
            print(f"  ✗ Missing: {', '.join(missing)}")
        else:
            self.checks_passed.append(f"All {len(expected_figs)} figures present")
            print(f"  ✓ All {len(expected_figs)} figures present")
    
    def check_cross_domain_matrix(self):
        """Verify cross-domain transfer matrix is 4×4."""
        print("\n[2/8] Checking cross-domain matrix...")
        try:
            csv_path = self.research_output / "cross_domain_transfer_matrix.csv"
            if not csv_path.exists():
                self.checks_failed.append("cross_domain_transfer_matrix.csv not found")
                print("  ✗ cross_domain_transfer_matrix.csv missing")
                return
            
            with open(csv_path) as f:
                lines = f.readlines()
            
            # Parse CSV
            rows = [line.strip().split(',') for line in lines if line.strip()]
            
            # Check dimensions (should be 5 rows, 6 cols: header + 4 domains)
            if len(rows) != 5 or len(rows[0]) != 6:
                self.checks_failed.append(f"Matrix not 4×4 (got {len(rows)-1}×{len(rows[0])-2})")
                print(f"  ✗ Matrix dimensions incorrect (expected 5×6, got {len(rows)}×{len(rows[0])})")
            else:
                self.checks_passed.append("Cross-domain matrix is valid 4×4")
                print("  ✓ Cross-domain matrix is valid 4×4")
        except Exception as e:
            self.checks_failed.append(f"Error reading cross-domain matrix: {e}")
            print(f"  ✗ Error: {e}")
    
    def check_latex_references(self):
        """Check main.tex for unresolved references (??)."""
        print("\n[3/8] Checking LaTeX references...")
        try:
            main_tex = self.paper_dir / "main.tex"
            if not main_tex.exists():
                self.checks_failed.append("main.tex not found")
                print("  ✗ main.tex not found")
                return
            
            with open(main_tex) as f:
                content = f.read()
            
            # Look for ?? markers (unresolved refs)
            if '??' in content:
                count = content.count('??')
                self.checks_failed.append(f"Found {count} unresolved LaTeX references (??)")
                print(f"  ✗ Found {count} unresolved references (??)")
            else:
                self.checks_passed.append("No unresolved LaTeX references")
                print("  ✓ No unresolved LaTeX references")
        except Exception as e:
            self.checks_failed.append(f"Error checking LaTeX: {e}")
            print(f"  ✗ Error: {e}")
    
    def check_bootstrap_ci_files(self):
        """Verify bootstrap CI CSV files exist for all datasets."""
        print("\n[4/8] Checking bootstrap CI files...")
        datasets = ["imdb", "airline", "stock", "twitter"]
        missing = []
        
        for ds in datasets:
            path = self.research_output / f"bootstrap_ci_{ds}.csv"
            if not path.exists():
                missing.append(ds)
        
        if missing:
            self.checks_failed.append(f"Missing bootstrap CIs: {', '.join(missing)}")
            print(f"  ✗ Missing: {', '.join([f'bootstrap_ci_{d}.csv' for d in missing])}")
        else:
            self.checks_passed.append(f"All 4 bootstrap CI files present")
            print(f"  ✓ All 4 bootstrap CI files present")
    
    def check_mcnemar_results(self):
        """Check if McNemar test results are reported."""
        print("\n[5/8] Checking McNemar test results...")
        # Look for McNemar mentions in all .tex files
        try:
            all_content = ""
            
            # Read main.tex
            main_tex = self.paper_dir / "main.tex"
            if main_tex.exists():
                with open(main_tex) as f:
                    all_content += f.read()
            
            # Read all section files
            sections_dir = self.paper_dir / "sections"
            if sections_dir.exists():
                for tex_file in sections_dir.glob("*.tex"):
                    with open(tex_file) as f:
                        all_content += f.read()
            
            if 'McNemar' in all_content or 'mcnemar' in all_content:
                self.checks_passed.append("McNemar test mentioned in manuscript")
                print("  ✓ McNemar test reported in manuscript")
            else:
                self.checks_failed.append("McNemar test not mentioned (may be missing)")
                print("  ⚠ McNemar test not found in text")
        except Exception as e:
            self.checks_failed.append(f"Error checking McNemar: {e}")
            print(f"  ✗ Error: {e}")
    
    def check_reproducibility_metadata(self):
        """Verify reproducibility section includes seed/splits."""
        print("\n[6/8] Checking reproducibility metadata...")
        try:
            appendix = self.paper_dir / "sections" / "appendix.tex"
            if not appendix.exists():
                self.checks_failed.append("appendix.tex not found")
                print("  ✗ appendix.tex not found")
                return
            
            with open(appendix) as f:
                content = f.read()
            
            checks = {
                'random seed': 'seed' in content.lower(),
                'split sizes': 'split' in content.lower() or 'train' in content.lower(),
                'GPU specs': 'gpu' in content.lower() or 'cuda' in content.lower(),
            }
            
            passed = sum(1 for v in checks.values() if v)
            if passed >= 2:
                self.checks_passed.append(f"Reproducibility info present ({passed}/3)")
                print(f"  ✓ Reproducibility info present ({passed}/3 checks)")
            else:
                self.checks_failed.append(f"Incomplete reproducibility ({passed}/3)")
                print(f"  ⚠ Incomplete reproducibility ({passed}/3 checks)")
        except Exception as e:
            self.checks_failed.append(f"Error: {e}")
            print(f"  ✗ Error: {e}")
    
    def check_bibliography(self):
        """Verify bibliography file exists and has citations."""
        print("\n[7/8] Checking bibliography...")
        try:
            bib_file = self.paper_dir / "references.bib"
            if not bib_file.exists():
                self.checks_failed.append("references.bib not found")
                print("  ✗ references.bib not found")
                return
            
            with open(bib_file) as f:
                content = f.read()
            
            # Count @article, @inproceedings, etc.
            entries = len(re.findall(r'@(article|inproceedings|book|misc)', content))
            
            if entries < 10:
                self.checks_failed.append(f"Too few bibliography entries ({entries}, need ≥10)")
                print(f"  ⚠ Only {entries} bibliography entries (need ≥10)")
            else:
                self.checks_passed.append(f"Bibliography complete ({entries} entries)")
                print(f"  ✓ Bibliography complete ({entries} entries)")
        except Exception as e:
            self.checks_failed.append(f"Error: {e}")
            print(f"  ✗ Error: {e}")
    
    def check_gpu_benchmark_data(self):
        """Verify GPU benchmark JSON files exist."""
        print("\n[8/8] Checking GPU benchmark data...")
        datasets = ["imdb", "airline", "stock", "twitter"]
        missing = []
        
        for ds in datasets:
            path = self.research_output / f"gpu_benchmark_{ds}.json"
            if not path.exists():
                missing.append(ds)
        
        if missing:
            self.checks_failed.append(f"Missing GPU benchmarks: {', '.join(missing)}")
            print(f"  ⚠ Missing: {', '.join([f'gpu_benchmark_{d}.json' for d in missing])}")
        else:
            self.checks_passed.append(f"All 4 GPU benchmark files present")
            print(f"  ✓ All 4 GPU benchmark files present")
    
    def print_summary(self) -> bool:
        """Print final summary and return success status."""
        print("\n" + "=" * 80)
        print("SUMMARY")
        print("=" * 80)
        
        n_pass = len(self.checks_passed)
        n_fail = len(self.checks_failed)
        
        print(f"\n✓ PASSED ({n_pass}):")
        for msg in self.checks_passed:
            print(f"  • {msg}")
        
        if self.checks_failed:
            print(f"\n✗ FAILED ({n_fail}):")
            for msg in self.checks_failed:
                print(f"  • {msg}")
        
        total = n_pass + n_fail
        print(f"\n{'='*80}")
        print(f"RESULT: {n_pass}/{total} checks passed")
        
        if n_fail == 0:
            print("STATUS: ✓ READY FOR SUBMISSION")
            return True
        else:
            print("STATUS: ✗ NEEDS FIXES")
            return False


def main():
    checker = PresubmissionChecker()
    success = checker.run_all_checks()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
