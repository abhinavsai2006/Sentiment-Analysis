import os
import sys
import json
import time
import argparse
import builtins
import functools
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)
print = functools.partial(builtins.print, flush=True)

from gpu_utils import get_gpu_info, append_gpu_log
from pipeline import run_pipeline, load_imdb, load_airline, load_stock, load_twitter_large
from cross_domain import compute_transfer_matrix, transfer_degradation_analysis
from hpo_optuna import optimize_logreg_tfidf
from lexicon_guided_attention import train_lga_model_with_peft
from productionization import export_lga_to_onnx, validate_onnx_inference
from advanced_statistics import bootstrap_all_metrics

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "research_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _load_domains(max_samples=4000):
    domain_data = {}
    for name, loader in [
        ("imdb", load_imdb),
        ("airline", load_airline),
        ("stock", load_stock),
        ("twitter", load_twitter_large),
    ]:
        texts, labels = loader(max_samples=max_samples)
        if texts and labels:
            domain_data[name] = (texts, labels)
    return domain_data


def _factory():
    return LogisticRegression(max_iter=3000, class_weight="balanced", n_jobs=1, random_state=42)


def main():
    parser = argparse.ArgumentParser(description="Autonomous roadmap executor")
    parser.add_argument("--quick", action="store_true", help="Run a reduced quick validation pass")
    args = parser.parse_args()

    quick = bool(args.quick)
    pipeline_max_samples = 1200 if quick else 5000
    domain_max_samples = 1000 if quick else 2500
    hpo_trials = 6 if quick else 20
    lga_epochs = 1 if quick else 2

    t0 = time.time()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest = {
        "run_id": run_id,
        "start_time": datetime.now().isoformat(),
        "phases": {},
    }

    gpu = get_gpu_info()
    manifest["gpu"] = gpu.__dict__
    append_gpu_log("autonomous_roadmap_start", manifest["gpu"])

    if not gpu.torch_available:
        raise RuntimeError("Critical blocker: torch unavailable")

    # Phase 1/9/10/11: Full pipeline retraining + outputs per dataset
    datasets = ["imdb", "airline", "stock", "twitter"]
    for ds in datasets:
        try:
            run_pipeline(
                dataset_name=ds,
                include_dl=True,
                max_samples=pipeline_max_samples,
                feature_selection="chi2",
                feature_k=10000,
            )
            manifest["phases"][f"pipeline_{ds}"] = "ok"
        except Exception as e:
            manifest["phases"][f"pipeline_{ds}"] = f"error: {e}"

    # Phase 6: Cross-domain experiments
    domain_data = _load_domains(max_samples=domain_max_samples)
    if len(domain_data) >= 2:
        tm = compute_transfer_matrix(domain_data, model_factory=_factory, max_samples=domain_max_samples)
        tm_path = os.path.join(OUTPUT_DIR, "cross_domain_transfer_matrix.csv")
        tm.to_csv(tm_path)

        deg = transfer_degradation_analysis(tm)
        deg_path = os.path.join(OUTPUT_DIR, "cross_domain_degradation.csv")
        deg.to_csv(deg_path, index=False)

        manifest["phases"]["cross_domain"] = {"matrix": tm_path, "degradation": deg_path}

    # Phase 7: Optuna HPO per domain
    hpo_summary = {}
    for ds, (texts, labels) in domain_data.items():
        try:
            best_path = os.path.join(OUTPUT_DIR, f"optuna_best_{ds}.json")
            trials_path = os.path.join(OUTPUT_DIR, f"optuna_trials_{ds}.csv")
            r = optimize_logreg_tfidf(
                texts=texts[:3000],
                labels=labels[:3000],
                n_trials=hpo_trials,
                output_json_path=best_path,
                output_trials_csv_path=trials_path,
            )
            hpo_summary[ds] = {"best_score": r.get("best_score"), "best_params": r.get("best_params")}
        except Exception as e:
            hpo_summary[ds] = {"error": str(e)}
    manifest["phases"]["hpo_optuna"] = hpo_summary

    # Phase 2/3/4/10: Transformer + PEFT + LGA + ONNX benchmark artifact
    onnx_records = {}
    for ds, (texts, labels) in domain_data.items():
        if len(texts) < 200:
            continue
        X_train, X_test, y_train, y_test = train_test_split(
            texts[:1200], labels[:1200], test_size=0.2, random_state=42, stratify=labels[:1200]
        )
        try:
            metrics = train_lga_model_with_peft(
                X_train_texts=list(X_train),
                y_train=list(y_train),
                X_test_texts=list(X_test),
                y_test=list(y_test),
                model_name="distilbert-base-uncased",
                epochs=lga_epochs,
                batch_size=8,
                max_len=96,
            )
            model_obj = metrics.get("model_obj")
            if model_obj is not None:
                onnx_path = os.path.join(OUTPUT_DIR, f"lga_{ds}.onnx")
                export_info = export_lga_to_onnx(model_obj, onnx_path, max_len=96)
                val = validate_onnx_inference(onnx_path, max_len=96)
                onnx_records[ds] = {
                    "f1_macro": metrics.get("f1_macro"),
                    "onnx": export_info,
                    "onnx_validation": val,
                }
            else:
                onnx_records[ds] = {"warning": "no model_obj in metrics"}
        except Exception as e:
            onnx_records[ds] = {"error": str(e)}

    onnx_manifest_path = os.path.join(OUTPUT_DIR, "onnx_export_manifest.json")
    with open(onnx_manifest_path, "w", encoding="utf-8") as f:
        json.dump(onnx_records, f, indent=2)
    manifest["phases"]["onnx_export"] = onnx_manifest_path

    # Phase 8: aggregate statistical rigour artifact from available rule predictions
    # Fallback: summarize existing bootstrap tables generated by pipeline runs.
    bootstrap_files = [
        f for f in os.listdir(OUTPUT_DIR)
        if f.startswith("bootstrap_ci_") and f.endswith(".csv")
    ]
    manifest["phases"]["bootstrap_tables"] = bootstrap_files

    manifest["end_time"] = datetime.now().isoformat()
    manifest["elapsed_sec"] = round(time.time() - t0, 2)

    manifest_path = os.path.join(OUTPUT_DIR, "autonomous_roadmap_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    append_gpu_log("autonomous_roadmap_end", {"elapsed_sec": manifest["elapsed_sec"]})
    print("Autonomous roadmap complete:", manifest_path)


if __name__ == "__main__":
    main()
