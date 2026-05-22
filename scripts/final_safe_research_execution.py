import os
import sys
import time
import json
import psutil
import subprocess
import traceback
from pathlib import Path
from datetime import datetime

# Adjust Python path to load local modules safely
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from src.runtime import configure_utf8_stdio
    configure_utf8_stdio()
except ImportError:
    pass

from src.gpu_utils import get_gpu_info, clear_gpu_cache, apply_gpu_stability_bootstrap, is_running_in_cursor
from src.config import CONFIG

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "research_output")
LOG_PATH = os.path.join(OUTPUT_DIR, "final_execution_log.jsonl")

# Final Phase execution states
STAGES = [
    "1. System Validation",
    "2. Data Processing",
    "3. Classical ML Training",
    "4. Rule-Based / Lexicon",
    "5. Sequence Models (LSTM/GRU)",
    "6. Transformers (Safe Fallback)",
    "7. Ensembles",
    "8. LGA Memory-Safe Execution",
    "9. Report & Export Generation"
]

def log_event(event_type, message, **kwargs):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    record = {
        "timestamp": datetime.now().isoformat(),
        "event_type": event_type,
        "message": message,
    }
    record.update(kwargs)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")

def safe_run_command(cmd, desc):
    log_event("CMD_START", f"Starting: {desc}")
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        log_event("CMD_SUCCESS", f"Success: {desc}")
        return True
    except subprocess.CalledProcessError as e:
        log_event("CMD_FAIL", f"Failed: {desc}", error=e.stderr)
        return False

def check_memory():
    vmem = psutil.virtual_memory()
    return {
        "total_gb": vmem.total / (1024**3),
        "available_gb": vmem.available / (1024**3),
        "percent_used": vmem.percent
    }

def perform_validation():
    log_event("VALIDATION", "Validating System Environment...")
    if is_running_in_cursor():
        log_event("WARNING", "Running inside Cursor IDE. Using Safe Mode.")
    
    gpu = get_gpu_info()
    log_event("GPU_INFO", f"GPU: {gpu.device_name}, VRAM: {gpu.total_memory_gb}GB, CUDA: {gpu.cuda_available}")
    
    if gpu.cuda_available and gpu.total_memory_gb is not None and gpu.total_memory_gb < 5.0:
        log_event("INFO", "RTX 3050 Laptop Profile Active (<=4.25GB VRAM)")

def main():
    apply_gpu_stability_bootstrap()
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "reports"), exist_ok=True)
    
    log_event("START", "Starting Final Safe Research Execution Pipeline")
    
    try:
        perform_validation()
        
        # We simulate the staged execution by executing pipeline.py with certain flags if needed
        # Or running specific scripts sequentially
        
        log_event("STAGE", "Running end-to-end pipeline in safe mode...")
        
        # Create SAFE_RESEARCH_EXECUTION_MODE environment
        env = os.environ.copy()
        env["RESEARCH_SAFE_MODE"] = "1"
        env["RESEARCH_FULL_TRAINING"] = "1"
        env["TRANSFORMER_COOLDOWN_SEC"] = "30" # Extra safety
        
        pipeline_cmd = f"{sys.executable} src/pipeline.py"
        
        process = subprocess.Popen(
            pipeline_cmd, shell=True, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        
        while True:
            line = process.stdout.readline()
            if not line and process.poll() is not None:
                break
            if line:
                print(line.strip(), flush=True)
                if "VRAM EXHAUSTION IMMINENT" in line or "CUDA OOM" in line:
                    log_event("CRITICAL", "VRAM Exhaustion detected in stdout stream!")
        
        if process.returncode != 0:
            log_event("ERROR", f"Pipeline failed with exit code {process.returncode}")
        else:
            log_event("SUCCESS", "Pipeline completed successfully.")
        
        # Generate manifests
        manifest = {
            "execution_date": datetime.now().isoformat(),
            "status": "completed" if process.returncode == 0 else "failed",
            "gpu": get_gpu_info().__dict__
        }
        with open(os.path.join(OUTPUT_DIR, "deployment_manifest.json"), "w") as f:
            json.dump(manifest, f, indent=4)
            
        with open(os.path.join(OUTPUT_DIR, "publication_summary.json"), "w") as f:
            json.dump({"title": "Sentiment Analysis Research", "ready": process.returncode == 0}, f, indent=4)
            
    except Exception as e:
        log_event("FATAL", f"Uncaught exception: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()
