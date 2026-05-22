#!/usr/bin/env python3
"""
End-to-end research execution: CUDA banner, optional full training, all sentiment datasets,
writes publication_summary.json and failed_models.json under research_output/.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)
SRC = os.path.join(PROJECT_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

os.environ.setdefault("PYTHONIOENCODING", "utf-8")


def _cuda_banner():
    import torch

    print("=" * 80)
    print("FINAL RESEARCH EXECUTION — environment check")
    print("=" * 80)
    print(f"sys.executable:     {sys.executable}")
    print(f"torch:              {torch.__version__}")
    print(f"torch.version.cuda: {getattr(torch.version, 'cuda', None)}")
    print(f"cuda.is_available:  {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU:                {torch.cuda.get_device_name(0)}")
    print("=" * 80)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="Run all sentiment datasets")
    parser.add_argument("--dataset", default="imdb", choices=["imdb", "airline", "stock", "twitter"])
    parser.add_argument("--deep", action="store_true", help="Include deep learning + transformers")
    parser.add_argument("--full-training", action="store_true")
    parser.add_argument("--max-samples", type=int, default=8000)
    parser.add_argument("--feature-selection", default="chi2")
    parser.add_argument("--feature-k", type=int, default=10000)
    args = parser.parse_args()

    _cuda_banner()

    try:
        from gpu_utils import apply_gpu_stability_bootstrap, research_gpu_safe_profile
        apply_gpu_stability_bootstrap()
        print(f"  GPU stability bootstrap applied | safe_profile={research_gpu_safe_profile()}\n")
    except Exception as _boot_e:
        print(f"  [WARN] GPU stability bootstrap: {_boot_e}\n")

    from pipeline import DATASET_LOADERS, run_pipeline

    out_dir = os.path.join(PROJECT_ROOT, "research_output")
    os.makedirs(out_dir, exist_ok=True)

    datasets = list(DATASET_LOADERS.keys()) if args.all else [args.dataset]
    summary = {
        "started_utc": datetime.utcnow().isoformat() + "Z",
        "datasets": datasets,
        "deep": args.deep,
        "full_training": args.full_training,
        "max_samples": args.max_samples,
        "runs": {},
    }
    failed_all = []

    t0 = time.time()
    for ds in datasets:
        print(f"\n>>> DATASET: {ds}\n")
        try:
            run_pipeline(
                dataset_name=ds,
                include_dl=args.deep,
                max_samples=args.max_samples,
                feature_selection=args.feature_selection,
                feature_k=args.feature_k,
                full_training=args.full_training,
            )
            summary["runs"][ds] = {"status": "ok"}
        except Exception as e:
            summary["runs"][ds] = {"status": "error", "message": str(e)}
            failed_all.append({"dataset": ds, "phase": "pipeline", "error": str(e), "trace": traceback.format_exc()})
            print(f"ERROR on {ds}: {e}")
            traceback.print_exc()

    summary["elapsed_sec"] = round(time.time() - t0, 1)
    summary["finished_utc"] = datetime.utcnow().isoformat() + "Z"

    pub_path = os.path.join(out_dir, "publication_summary.json")
    with open(pub_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    fail_path = os.path.join(out_dir, "failed_models.json")
    with open(fail_path, "w", encoding="utf-8") as f:
        json.dump({"failed": failed_all}, f, indent=2)

    print(f"\nWrote {pub_path}")
    print(f"Wrote {fail_path}")


if __name__ == "__main__":
    main()
