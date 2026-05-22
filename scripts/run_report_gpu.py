import os
import sys
import runpy
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime


class _Tee:
	def __init__(self, *streams):
		self._streams = streams

	def write(self, data):
		for stream in self._streams:
			stream.write(data)
			stream.flush()

	def flush(self):
		for stream in self._streams:
			stream.flush()


def _prepare_log_file():
	script_dir = os.path.dirname(os.path.abspath(__file__))
	log_dir = os.path.join(script_dir, "research_output", "logs")
	os.makedirs(log_dir, exist_ok=True)
	timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	log_path = os.path.join(log_dir, f"run_report_gpu_{timestamp}.log")
	return log_path


nvrtc_paths = [r"E:\Yolo\yolov9_gpu\bin", r"E:\Yolo\yolov9_gpu\Lib\site-packages\nvidia\cuda_nvrtc\bin"]
os.environ['PATH'] = ';'.join(nvrtc_paths) + ';' + os.environ.get('PATH', '')

log_path = _prepare_log_file()
with open(log_path, "w", encoding="utf-8", buffering=1) as log_file:
	tee_stdout = _Tee(sys.__stdout__, log_file)
	tee_stderr = _Tee(sys.__stderr__, log_file)
	with redirect_stdout(tee_stdout), redirect_stderr(tee_stderr):
		print('[run_report_gpu] PATH prepended')
		print(f'[run_report_gpu] Logging to {log_path}')
		report_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src', 'report_generator.py')
		runpy.run_path(report_path, run_name='__main__')
