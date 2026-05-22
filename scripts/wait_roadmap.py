#!/usr/bin/env python3
"""
Monitor roadmap execution and trigger next phase when complete
"""
import os
import sys
import json
import time
from pathlib import Path

# Check if manifest file appears
manifest_path = "research_output/autonomous_roadmap_manifest.json"
for i in range(300):  # Wait up to 10 minutes
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
        print(f"✅ Roadmap complete!")
        print(f"  Run ID: {manifest.get('run_id')}")
        print(f"  Elapsed: {manifest.get('elapsed_seconds', 'N/A')}s")
        print(f"  Phases: {manifest.get('phases_completed')}/{manifest.get('total_phases')}")
        sys.exit(0)
    
    if i % 20 == 0:  # Print every 20 iterations (~2 minutes)
        print(f"⏳ Waiting for roadmap... ({i*2}s)")
    time.sleep(2)

print("❌ Roadmap execution timeout")
sys.exit(1)
