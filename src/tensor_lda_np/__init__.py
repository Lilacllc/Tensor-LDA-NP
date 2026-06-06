"""Tensor LDA (T-LDA) classifier and a Neyman-Pearson threshold helper."""

from .np_threshold import np_threshold
from .tlda import TensorLDA

__all__ = ["TensorLDA", "np_threshold"]
__version__ = "0.1.0"
