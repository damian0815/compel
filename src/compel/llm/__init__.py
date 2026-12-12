"""
LLM support for Compel (CompelForLLM and backends).

IMPORTANT: this package __init__ must never import a concrete backend's heavy
dependencies (mlx, mlx_lm, ...) at package import time. Backend modules import
those lazily inside their own files and raise clear errors when the optional
dependency is missing.
"""

from compel.llm.compel_for_llm import CompelForLLM
from compel.llm.types import (
    AlignmentStrategy,
    ChatTemplateConfig,
    FragmentWeightingMode,
    GenerationConfig,
    LLMBackend,
    LLMConditioning,
    PadFillMode,
)

__all__ = [
    "AlignmentStrategy",
    "ChatTemplateConfig",
    "CompelForLLM",
    "FragmentWeightingMode",
    "GenerationConfig",
    "LLMBackend",
    "LLMConditioning",
    "PadFillMode",
]
