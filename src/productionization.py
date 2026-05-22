"""
Production utilities: ONNX export and validation for LGA model.
"""

from __future__ import annotations
import os
from typing import Dict, Any


def export_lga_to_onnx(model, output_path: str, max_len: int = 128, opset: int = 14) -> Dict[str, Any]:
    try:
        import torch
    except Exception as e:
        return {"error": f"torch unavailable: {e}"}

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    model.eval()

    class _OnnxWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, lex_scores):
            return self.m(input_ids, attention_mask, lex_scores)["logits"]

    wrapper = _OnnxWrapper(model)
    device = next(model.parameters()).device
    dummy_input_ids = torch.randint(0, 1000, (1, max_len), dtype=torch.long, device=device)
    dummy_mask = torch.ones((1, max_len), dtype=torch.long, device=device)
    dummy_lex = torch.zeros((1, max_len), dtype=torch.float32, device=device)

    torch.onnx.export(
        wrapper,
        (dummy_input_ids, dummy_mask, dummy_lex),
        output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input_ids", "attention_mask", "lex_scores"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "lex_scores": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
    )

    return {"onnx_path": output_path, "max_len": max_len, "opset": opset}


def validate_onnx_inference(onnx_path: str, max_len: int = 128) -> Dict[str, Any]:
    try:
        import numpy as np
        import onnxruntime as ort
    except Exception as e:
        return {"error": f"onnxruntime unavailable: {e}"}

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inputs = {
        "input_ids": np.random.randint(0, 1000, size=(1, max_len), dtype=np.int64),
        "attention_mask": np.ones((1, max_len), dtype=np.int64),
        "lex_scores": np.zeros((1, max_len), dtype=np.float32),
    }
    outputs = sess.run(None, inputs)
    shape = tuple(outputs[0].shape)
    return {"onnx_valid": True, "logits_shape": shape, "providers": sess.get_providers()}
