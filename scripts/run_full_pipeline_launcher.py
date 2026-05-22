import os
import runpy
import sys

# Prepend NVRTC/CUDA bins to PATH for GPU JIT
nvrtc_paths = [r"E:\Yolo\yolov9_gpu\bin", r"E:\Yolo\yolov9_gpu\Lib\site-packages\nvidia\cuda_nvrtc\bin"]
os.environ['PATH'] = ';'.join(nvrtc_paths) + ';' + os.environ.get('PATH', '')

print("[launcher] PATH prepended with NVRTC bins")
print(os.environ['PATH'].split(';')[:5])

# Run the full pipeline script
runpy.run_path('scripts/full_pipeline_auto.py', run_name='__main__')
