"""
MLXBackend: LLMBackend implementation for Apple Silicon using mlx + mlx-lm.

Strictly optional dependency: `mlx`/`mlx_lm` are imported only inside
`_require_mlx()`, which runs at construction time - never at module or package
import time. Install with `uv pip install 'compel[mlx]'`.

All tensors crossing the LLMBackend boundary are contiguous np.float32.
The loaded mlx_lm model is never mutated (no monkey-patching): activations and
logits come from the explicit `_forward_step` loop over model.model.layers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from compel.llm.types import GenerationConfig, LLMConditioning

__all__ = ["MLXBackend"]

_MISSING_MLX_MESSAGE = "MLXBackend requires mlx and mlx-lm. Install with: uv pip install 'compel[mlx]'"


def _require_mlx():
    """Import and return (mlx.core, mlx_lm), or raise a clear ImportError."""
    try:
        import mlx.core as mx
        import mlx_lm
    except ImportError as exc:
        raise ImportError(_MISSING_MLX_MESSAGE) from exc
    return mx, mlx_lm


class MLXBackend:
    """Drives an mlx_lm causal LM (Qwen2/Llama/Gemma/...) through the
    LLMBackend protocol for CompelForLLM on Apple Silicon."""

    def __init__(self, model: Any, tokenizer: Any):
        mx, _ = _require_mlx()
        self._mx = mx
        self.model = model
        self.tokenizer = tokenizer

        backbone = getattr(model, "model", None)
        for attribute in ("embed_tokens", "layers", "norm"):
            if backbone is None or getattr(backbone, attribute, None) is None:
                raise TypeError(
                    f"MLXBackend needs an mlx_lm-style transformer with model.{attribute}; "
                    f"got unsupported architecture {type(model).__name__}. "
                    "Load a supported model with MLXBackend.from_pretrained(path)."
                )
        self._num_layers = len(backbone.layers)
        # infer hidden_size uniformly (works for quantized and unquantized
        # embed_tokens, which expose different internal shapes)
        self._hidden_size = int(self.embed_tokens([0]).shape[1])
        self._mean_embedding: Optional[np.ndarray] = None

    @classmethod
    def from_pretrained(cls, model_path: str) -> "MLXBackend":
        """Load a Hugging Face / mlx-community model by id or local path."""
        _, mlx_lm = _require_mlx()
        model, tokenizer = mlx_lm.load(model_path)
        return cls(model, tokenizer)

    # ------------------------------------------------------- model inspection

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def eos_token_id(self) -> int:
        return int(self.tokenizer.eos_token_id)

    @property
    def pad_token_id(self) -> int:
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is not None:
            return int(pad_id)
        return self.eos_token_id  # EOS-fallback; CompelForLLM only uses this for opt-in PadFillMode.PAD_TOKEN

    # ------------------------------------------------------------- tokenizing

    def tokenize(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [int(id_) for id_ in self.tokenizer.encode(text, add_special_tokens=add_special_tokens)]

    def tokenize_with_offsets(
        self, text: str, add_special_tokens: bool = False
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """(token_ids, char_spans). Prefers the HF fast tokenizer's
        return_offsets_mapping; falls back to a deterministic character-cursor
        scan over per-token decodes for tokenizers without offset support."""
        hf_tokenizer = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
        try:
            encoded = hf_tokenizer(
                text, add_special_tokens=add_special_tokens, return_offsets_mapping=True
            )
            token_ids = [int(id_) for id_ in encoded["input_ids"]]
            char_spans = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
            if len(token_ids) != len(char_spans):
                raise ValueError("tokenizer returned offsets and ids of different lengths")
            return token_ids, char_spans
        except (TypeError, ValueError, IndexError, KeyError, NotImplementedError):
            return self._tokenize_with_cursor_offsets(text, add_special_tokens)

    def _tokenize_with_cursor_offsets(
        self, text: str, add_special_tokens: bool
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """Fallback: advance a cursor over `text`, locating each token's decoded
        piece at-or-after the cursor. Tokens that are not part of `text`
        (e.g. injected specials) get a zero-width span, so
        "".join(text[s:e] for s, e in spans) == text is preserved."""
        token_ids = self.tokenize(text, add_special_tokens=add_special_tokens)
        char_spans: list[tuple[int, int]] = []
        cursor = 0
        for token_id in token_ids:
            piece = self.tokenizer.decode([token_id])
            found = text.find(piece, cursor) if piece else -1
            if found < 0:
                char_spans.append((cursor, cursor))
            else:
                end = found + len(piece)
                char_spans.append((cursor, end))  # whitespace between cursor and piece joins the previous token's span
                cursor = end
        return token_ids, char_spans

    # ------------------------------------------------------------ embedding

    def embed_tokens(self, token_ids: Sequence[int]) -> np.ndarray:
        """float32 (len(token_ids), hidden_size) input embeddings."""
        mx = self._mx
        if len(token_ids) == 0:
            return np.zeros((0, self._hidden_size), dtype=np.float32)
        embeddings = self.model.model.embed_tokens(mx.array(list(token_ids), dtype=mx.int32))
        return np.ascontiguousarray(np.asarray(embeddings), dtype=np.float32)

    def get_mean_embedding(self) -> np.ndarray:
        """Mean over the full vocab embedding table (cached). Chunked lookups
        keep this viable for quantized embed_tokens, where materializing the
        whole dequantized table would be wasteful."""
        if self._mean_embedding is not None:
            return self._mean_embedding
        mx = self._mx
        embed_tokens = self.model.model.embed_tokens
        vocab_size = self._vocab_size()
        accumulator = np.zeros(self._hidden_size, dtype=np.float64)
        chunk_size = 4096
        for start in range(0, vocab_size, chunk_size):
            ids = mx.arange(start, min(start + chunk_size, vocab_size), dtype=mx.int32)
            accumulator += np.asarray(embed_tokens(ids), dtype=np.float64).sum(axis=0)
        self._mean_embedding = (accumulator / vocab_size).astype(np.float32)
        return self._mean_embedding

    def _vocab_size(self) -> int:
        weight = getattr(self.model.model.embed_tokens, "weight", None)
        if weight is not None and len(weight.shape) >= 1:
            return int(weight.shape[0])
        return len(self.tokenizer)

    # -------------------------------------------------------- chat template

    def render_chat_template(
        self, messages: Sequence[dict[str, str]], add_generation_prompt: bool = True
    ) -> str:
        if getattr(self.tokenizer, "chat_template", None) is None:
            raise ValueError("Tokenizer does not define a chat_template; use raw completion mode instead")
        return self.tokenizer.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=add_generation_prompt
        )

    # ------------------------------------------------------- forward passes

    def _project_logits(self, h: Any) -> Any:
        """Normalized hidden states -> vocab logits, honoring tied embeddings
        (Qwen/Gemma-style models omit lm_head; embed_tokens.as_linear is the
        tied output head)."""
        lm_head = getattr(self.model, "lm_head", None)
        if lm_head is not None:
            return lm_head(h)
        return self.model.model.embed_tokens.as_linear(h)

    def _forward_step(self, h: Any, cache: Optional[list], capture_layers: Sequence[int] = ()):
        """One explicit forward pass over model.model.layers with no
        monkey-patching: advances `cache` (None for stateless full forwards),
        returns ({layer_index: hidden_states}, normalized_hidden, logits).
        `h` must be batched: shape (1, seq_len, hidden_size)."""
        from mlx_lm.models.base import create_attention_mask

        mx = self._mx
        backbone = self.model.model
        layer_caches = list(cache) if cache is not None else [None] * self._num_layers
        first_cache = layer_caches[0] if layer_caches else None
        mask = create_attention_mask(h, first_cache)
        capture = {int(layer) for layer in capture_layers}
        captured: Dict[int, Any] = {}
        for index, (layer, layer_cache) in enumerate(zip(backbone.layers, layer_caches)):
            h = layer(h, mask, layer_cache)
            if index in capture:
                captured[index] = h
        normalized = backbone.norm(h)
        logits = self._project_logits(normalized)
        mx.eval(*captured.values(), normalized, logits)
        return captured, normalized, logits

    # ---------------------------------------------------------- generation

    def generate(
        self, conditioning: LLMConditioning, config: Optional[GenerationConfig] = None
    ) -> str:
        """Greedy/sampled completion from compiled input embeddings, using the
        model's own KV cache. Stops on max_new_tokens, EOS, or stop_token_ids."""
        from mlx_lm.models.cache import make_prompt_cache

        if config is None:
            config = GenerationConfig()
        mx = self._mx
        embeds = np.asarray(conditioning.inputs_embeds, dtype=np.float32)
        if embeds.ndim != 2 or embeds.shape[1] != self._hidden_size:
            raise ValueError(
                f"conditioning.inputs_embeds must be shaped (seq_len, {self._hidden_size}), got {embeds.shape}"
            )
        if embeds.shape[0] == 0:
            raise ValueError("conditioning.inputs_embeds is empty; nothing to prefill")

        cache = make_prompt_cache(self.model)
        _, _, logits = self._forward_step(mx.array(embeds)[None], cache)
        stop_ids = {self.eos_token_id} | {int(id_) for id_ in config.stop_token_ids}
        generated: list[int] = []
        next_id = self._sample_token(logits, config)
        while len(generated) < config.max_new_tokens:
            if next_id in stop_ids:
                break
            generated.append(next_id)
            step_embeds = mx.array(self.embed_tokens([generated[-1]])[None])  # (1, 1, hidden)
            _, _, logits = self._forward_step(step_embeds, cache)
            next_id = self._sample_token(logits, config)
        return self.tokenizer.decode(generated) if generated else ""

    def _sample_token(self, logits: Any, config: GenerationConfig) -> int:
        mx = self._mx
        last_logits = logits[0, -1, :]
        if config.temperature <= 0.0:
            return int(mx.argmax(last_logits).item())
        scaled = last_logits / mx.array(config.temperature, dtype=last_logits.dtype)
        nucleus = scaled
        if config.top_p < 1.0:
            # nucleus: most probable first, keep tokens until cumulative
            # probability crosses top_p (the crossing token is kept)
            descending = mx.sort(scaled)
            descending = descending[::-1]
            probabilities = mx.softmax(descending)
            cumulative = mx.cumsum(probabilities)
            keep = (cumulative - probabilities) < config.top_p
            threshold = mx.max(mx.where(keep, descending, mx.array(-np.inf, dtype=descending.dtype)))
            nucleus = mx.where(scaled >= threshold, scaled, mx.array(-np.inf, dtype=scaled.dtype))
        # temperature scaling is already applied above via `scaled`
        return int(mx.random.categorical(nucleus[None])[0].item())

    # ------------------------------------------------------- activations

    def extract_activations(
        self,
        prompts: Sequence[str],
        layers: Sequence[int],
        token_position: Literal["last", "mean", "all"] = "last",
    ) -> dict[int, list[np.ndarray]]:
        """Per-layer hidden states for raw prompt tokenizations:
        float32 arrays of shape (hidden_size,) for 'last'/'mean', or
        (seq_len, hidden_size) for 'all'. Negative layer ids index from the
        top (Python convention); out-of-range raises ValueError."""
        if token_position not in ("last", "mean", "all"):
            raise ValueError(f"unknown token_position '{token_position}'")
        layer_ids = sorted({layer + self._num_layers if layer < 0 else layer for layer in (int(l) for l in layers)})
        for layer in layer_ids:
            if not 0 <= layer < self._num_layers:
                raise ValueError(f"layer {layer} out of range [0, {self._num_layers})")
        mx = self._mx
        result: dict[int, list[np.ndarray]] = {layer: [] for layer in layer_ids}
        for prompt in prompts:
            embeds = self.embed_tokens(self.tokenize(prompt))
            if embeds.shape[0] == 0:
                raise ValueError(f"extract_activations requires a non-empty prompt, got {prompt!r}")
            captured, _, _ = self._forward_step(mx.array(embeds)[None], None, layer_ids)
            for layer in layer_ids:
                hidden = np.asarray(captured[layer][0], dtype=np.float32)
                if token_position == "last":
                    result[layer].append(np.ascontiguousarray(hidden[-1]))
                elif token_position == "mean":
                    result[layer].append(np.ascontiguousarray(hidden.mean(axis=0, dtype=np.float64), dtype=np.float32))
                else:
                    result[layer].append(np.ascontiguousarray(hidden))
        return result
