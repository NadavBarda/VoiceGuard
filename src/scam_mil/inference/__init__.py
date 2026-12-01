"""Standalone window inference (PyTorch GPU / ONNX CPU), ONNX export, and streaming detector."""

from scam_mil.inference.export_onnx import export_window_classifier_to_onnx
from scam_mil.inference.predictor import (
    OnnxWindowPredictor,
    PyTorchWindowPredictor,
    WindowPredictor,
    load_predictor,
)
from scam_mil.inference.streaming import ScanResult, StreamEvent, StreamingScamDetector

__all__ = [
    "OnnxWindowPredictor",
    "PyTorchWindowPredictor",
    "ScanResult",
    "StreamEvent",
    "StreamingScamDetector",
    "WindowPredictor",
    "export_window_classifier_to_onnx",
    "load_predictor",
]
