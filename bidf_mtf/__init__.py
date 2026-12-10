"""BiDF-MTF: a compact PyTorch reference implementation.

This package is an independent re-implementation of the architecture described in
the thesis "Text Generation from Knowledge Graph with Bi-Directional Flow for
Multi-Spatial Interactive Transformers with Fine-Grained Modeling" (BiDF-MTF,
2021-11-23). It is *not* a recovery of the original author's code or weights.

Scope: model code, unit tests, a toy training/generation smoke run, documentation
and implementation deviations. No benchmark / SOTA claims are made here.
"""

__version__ = "0.1.0"

from .config import ModelConfig, TrainConfig  # noqa: F401
from .vocab import Vocab  # noqa: F401
from .model import BiDFMTF  # noqa: F401
