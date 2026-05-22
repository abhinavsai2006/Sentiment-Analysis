#!/usr/bin/env python3
import json
from pathlib import Path
import os

ROOT = Path(r"e:\S A\research_output")
OUT = Path(r"e:\S A\paper\figures\data\latency_memory.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

rows = []
for jsonf in ROOT.glob('gpu_benchmark_*.json'):
    name = jsonf.stem.replace('gpu_benchmark_','')
    try:
        data = json.loads(jsonf.read_text(encoding='utf8'))
    except Exception:
        continue
    bench = data.get('benchmark',{})
    # prefer gpu_latency_ms, fall back to cpu_latency_ms
    latency = bench.get('gpu_latency_ms') if bench.get('gpu_latency_ms') is not None else bench.get('cpu_latency_ms')
    # find matching onnx
    onnx_candidates = list(Path(r"e:\S A\research_output").glob(f'lga_{name}*.onnx'))
    if not onnx_candidates:
        # try any onnx for that name
        onnx_candidates = list(Path(r"e:\S A\research_output").glob(f'*{name}*.onnx'))
    size_mb = None
    if onnx_candidates:
        size_mb = onnx_candidates[0].stat().st_size/1024/1024
    else:
        # fallback: try any onnx
        anyonnx = list(Path(r"e:\S A\research_output").glob('*.onnx'))
        if anyonnx:
            size_mb = anyonnx[0].stat().st_size/1024/1024

    if latency is None or size_mb is None:
        continue

    rows.append({'model': name, 'latency_ms': float(latency), 'memory_mb': float(size_mb)})

if not rows:
    print('No benchmark data found')
else:
    # simple heuristic for label offsets to reduce collisions: spread by index
    with open(OUT,'w',encoding='utf8') as f:
        f.write('model,latency_ms,memory_mb,xshift_pt,yshift_pt\n')
        for i,r in enumerate(rows):
            xshift = (i%3 -1)*12  # -12,0,12
            yshift = (i//3)*10
            f.write(f"{r['model']},{r['latency_ms']},{r['memory_mb']},{xshift},{yshift}\n")
    print('Wrote', OUT)
