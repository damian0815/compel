"""
Backend-agnostic core types for CompelForLLM.

This module MUST remain free of any hard dependency on a specific LLM runtime:
`mlx`/`mlx_lm` (and any future backend-only dependencies) are imported only by
concrete backend modules (e.g. compel.llm.mlx_backend), never here.

Public tensor boundary: all embeddings crossing the backend interface are
`numpy.ndarray` with dtype `np.float32`, C-contiguous, shaped
(seq_len, hidden_size).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Literal, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

__all__ = [
    "AlignmentStrategy",
    "PadFillMode",
    "FragmentWeightingMode",
    "ChatTemplateConfig",
    "LLMConditioning",
    "GenerationConfig",
    "LLMBackend",
]


class AlignmentStrategy(Enum):
    """How branches of unequal token length are aligned before blending.

    SHARED_AFFIX_* preserve any longest common token-id prefix and suffix
    across all branches exactly (never padded or blended), and pad only the
    divergent middle span. LEFT/RIGHT variants left/right-align the divergent
    spans so that the final tokens (causal recency) or the leading tokens
    respectively line up.
    """
    SHARED_AFFIX_LEFT = auto()   # default: shared affixes exact, left-pad the divergent middle
    SHARED_AFFIX_RIGHT = auto()  # shared affixes exact, right-pad the divergent middle
    LEFT_PAD = auto()            # pad all shorter sequences on the left to max_len
    RIGHT_PAD = auto()           # pad all shorter sequences on the right to max_len


class PadFillMode(Enum):
    """What vector is used to fill padded positions (and as the 'neutral'
    interpolation target for fragment weighting).

    SPACE is the default: the embedding of the tokenizer's space token is an
    in-distribution, low-semantic, non-EOS neutral vector. PAD_TOKEN is
    explicitly opt-in because many HF tokenizers fall back to eos_token_id
    when no pad token is defined, which poisons generation with premature
    stop signals. ZERO is a baseline only: under Pre-Norm RMSNorm,
    RMSNorm(w * e + (1 - w) * 0) == RMSNorm(e), so zero padding fails to
    attenuate the non-padded branch at layer-0 attention.
    """
    SPACE = auto()          # default: embedding of " " (falls back to MEAN_EMBEDDING if unavailable)
    MEAN_EMBEDDING = auto() # mean of the model's token embedding table
    PAD_TOKEN = auto()      # embedding of backend.pad_token_id (opt-in, EOS-fallback risk)
    ZERO = auto()           # zero vector (opt-in empirical baseline only)


class FragmentWeightingMode(Enum):
    """How fragment weights (word+, (word)1.1) are applied to input embeddings.

    INTERPOLATE_NEUTRAL is the default because causal LMs apply RMSNorm before
    attention: naive scaling e' = w * e is a no-op for 0 < w < 1
    (RMSNorm(0.1 * e) == RMSNorm(e)) and discontinuously collapses at w = 0.
    Interpolating toward a neutral embedding e_neutral (see PadFillMode),
    e' = (1 - w) * e_neutral + w * e, rotates direction continuously and
    survives normalization, with exact identity at w = 1.0 and extrapolation
    beyond the neutral point for w > 1.
    """
    INTERPOLATE_NEUTRAL = auto() # default: e' = (1 - w) * e_neutral + w * e
    SCALE = auto()               # e' = w * e (opt-in baseline for empirical comparison)


@dataclass(frozen=True)
class ChatTemplateConfig:
    """Conversation context used when compiling a prompt with the model's chat
    template (control tokens outside the user turn are never blended or scaled)."""
    system_prompt: Optional[str] = None
    history: tuple[dict[str, str], ...] = ()
    add_generation_prompt: bool = True


@dataclass(frozen=True)
class LLMConditioning:
    """The public output of CompelForLLM: a prompt embedding sequence ready
    for a causal LM prefill, plus provenance (source prompt and, when
    meaningful, the per-branch token ids that produced it)."""
    inputs_embeds: np.ndarray
    prompt: str
    token_ids_per_branch: Optional[tuple[tuple[int, ...], ...]] = None

    def __post_init__(self):
        embeds = self.inputs_embeds
        if not isinstance(embeds, np.ndarray):
            raise ValueError(f"inputs_embeds must be a numpy.ndarray, got {type(embeds).__name__}")
        if embeds.ndim != 2:
            raise ValueError(f"inputs_embeds must be 2-dimensional (seq_len, hidden_size), got shape {embeds.shape}")
        if embeds.dtype != np.float32:
            raise ValueError(f"inputs_embeds must have dtype float32, got {embeds.dtype}")
        if not embeds.flags["C_CONTIGUOUS"]:
            # enforce the public tensor boundary without surprising the caller:
            # same values, canonical layout.
            object.__setattr__(self, "inputs_embeds", np.ascontiguousarray(embeds))


@dataclass(frozen=True)
class GenerationConfig:
    """Decoding parameters passed to LLMBackend.generate()."""
    max_new_tokens: int = 128
    temperature: float = 0.0  # 0.0 == greedy
    top_p: float = 1.0
    stop_token_ids: tuple[int, ...] = ()


@runtime_checkable
class LLMBackend(Protocol):
    """Minimal backend contract for CompelForLLM.

    Concrete implementations (MLXBackend, DummyLLMBackend, ...) own tokenizer
    and model access; everything crossing this boundary is numpy float32.
    """

    @property
    def hidden_size(self) -> int: ...

    @property
    def num_layers(self) -> int: ...

    @property
    def pad_token_id(self) -> int:
        """Explicit pad token id, falling back to eos_token_id when the
        tokenizer has no pad token."""
        ...

    @property
    def eos_token_id(self) -> int: ...

    def tokenize(self, text: str, add_special_tokens: bool = False) -> list[int]: ...

    def tokenize_with_offsets(
        self, text: str, add_special_tokens: bool = False
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """Return (token_ids, char_spans) where each char_span is a
        (start_char, end_char) offset into `text`, so that
        "".join(text[s:e] for s, e in spans) == text for any input."""
        ...

    def embed_tokens(self, token_ids: Sequence[int]) -> np.ndarray:
        """Look up input embeddings: float32, shape (len(token_ids), hidden_size)."""
        ...

    def get_mean_embedding(self) -> np.ndarray:
        """Cached mean over the vocab embedding table: float32, shape (hidden_size,)."""
        ...

    def render_chat_template(
        self, messages: Sequence[dict[str, str]], add_generation_prompt: bool = True
    ) -> str:
        """Render a message list with the tokenizer's chat template.
        Raises ValueError if the tokenizer has no chat template."""
        ...

    def generate(
        self, conditioning: LLMConditioning, config: Optional[GenerationConfig] = None
    ) -> str: ...

    def extract_activations(
        self,
        prompts: Sequence[str],
        layers: Sequence[int],
        token_position: Literal["last", "mean", "all"] = "last",
    ) -> dict[int, list[np.ndarray]]: ...
