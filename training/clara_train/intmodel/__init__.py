"""Integer Gemma 4 text decoder: exact int64 prefill on numpy or torch, its quantiser, commitment and fidelity report.

Arithmetic spec: training/INTMODEL.md.
"""

from .fidelity import FidelityReport, fidelity
from .model import IntModel, IntResult, QuantConfig, extract, float_forward, forward, quantize
from .ops import NumpyOps, TorchOps

__all__ = ["FidelityReport", "IntModel", "IntResult", "NumpyOps", "QuantConfig", "TorchOps", "extract", "fidelity",
           "float_forward", "forward", "quantize"]
