"""Standalone window classifier, pluggable instance-space MIL pooling, and composite losses."""

from scam_mil.model.losses import LossOutput, MILCompositeLoss
from scam_mil.model.mil_model import MILForwardOutput, MILScamDetector, WindowScamClassifier
from scam_mil.model.pooling import (
    LogSumExpPooling,
    MaxPooling,
    MILPooling,
    NoisyORPooling,
    PoolingOutput,
    TopKMeanPooling,
    build_pooling,
)

__all__ = [
    "LogSumExpPooling",
    "LossOutput",
    "MILCompositeLoss",
    "MILForwardOutput",
    "MILPooling",
    "MILScamDetector",
    "MaxPooling",
    "NoisyORPooling",
    "PoolingOutput",
    "TopKMeanPooling",
    "WindowScamClassifier",
    "build_pooling",
]
