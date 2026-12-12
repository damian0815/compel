"""
CompelForLLM: compile Compel prompt strings into LLMConditioning for causal
LLM backends.

No backend-specific dependency (mlx, mlx_lm, ...) may be imported here; this
module works purely against the LLMBackend protocol and numpy float32 tensors.

Design (see the compel-4w6 epic):
* Blending of unequal-length branches aligns them first (AlignmentStrategy)
  and fills pad positions with a neutral in-distribution vector (PadFillMode),
  never with an EOS-fallback embedding unless explicitly opted into.
* Fragment weighting interpolates toward the neutral vector rather than
  scaling (which RMSNorm would undo), keeping w=1.0 a bit-exact identity.
* Tokenization is span-preserving: the whole branch text is tokenized in one
  pass with character offsets, so BPE word/space merges are identical to
  tokenizing the plain prompt.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from compel.llm.types import (
    AlignmentStrategy,
    ChatTemplateConfig,
    FragmentWeightingMode,
    LLMBackend,
    LLMConditioning,
    PadFillMode,
)
from compel.prompt_parser import (
    Blend,
    CrossAttentionControlledFragment,
    FlattenedPrompt,
    PromptParser,
)

__all__ = ["CompelForLLM", "apply_fragment_weights", "align_embedding_sequences", "blend_embeddings"]

USER_PROMPT_SENTINEL = "__COMPEL_USER_PROMPT_SENTINEL__"


class CompelForLLM:
    """Turns prompt strings (weighted fragments, blends) into input-embedding
    conditioning for a causal LLM backend.

    Raw completion mode by default; pass a ChatTemplateConfig to route through
    the model's chat template, which keeps all control tokens unblended,
    unpadded and unweighted (only the user-turn content is compiled)."""

    def __init__(
        self,
        backend: LLMBackend,
        alignment_strategy: AlignmentStrategy = AlignmentStrategy.SHARED_AFFIX_LEFT,
        pad_fill_mode: PadFillMode = PadFillMode.SPACE,
        fragment_weighting_mode: FragmentWeightingMode = FragmentWeightingMode.INTERPOLATE_NEUTRAL,
        add_bos_token: bool = True,
        chat_template: Optional[ChatTemplateConfig] = None,
    ):
        self.backend = backend
        self.alignment_strategy = alignment_strategy
        self.pad_fill_mode = pad_fill_mode
        self.fragment_weighting_mode = fragment_weighting_mode
        self.add_bos_token = add_bos_token
        self.chat_template = chat_template
        self._prompt_parser = PromptParser()
        self._neutral_embedding: Optional[np.ndarray] = None

    def build_conditioning(self, prompt: str) -> LLMConditioning:
        """Compile a prompt into a single blended embedding sequence. Delegates
        to build_chat_conditioning() if a default chat_template was given."""
        if self.chat_template is not None:
            return self.build_chat_conditioning(prompt)
        return self._build_raw_conditioning(prompt, self.add_bos_token)

    def build_chat_conditioning(
        self, prompt: str, chat_config: Optional[ChatTemplateConfig] = None
    ) -> LLMConditioning:
        """Compile `prompt` as the user turn of a chat conversation. The chat
        template's control tokens are embedded verbatim around it and are never
        blended, padded, or scaled; no extra BOS is prepended (the template
        supplies its own leading tokens)."""
        chat_config = chat_config if chat_config is not None else (self.chat_template or ChatTemplateConfig())
        prefix_str, suffix_str = self._split_chat_template(chat_config)
        prefix_ids = self.backend.tokenize(prefix_str, add_special_tokens=False)
        suffix_ids = self.backend.tokenize(suffix_str, add_special_tokens=False)
        raw = self._build_raw_conditioning(prompt, add_bos_token=False)
        segments = [self.backend.embed_tokens(prefix_ids), raw.inputs_embeds, self.backend.embed_tokens(suffix_ids)]
        full_embeds = np.ascontiguousarray(
            np.concatenate([segment for segment in segments if segment.shape[0] > 0], axis=0), dtype=np.float32
        )
        wrapped_branches = tuple(
            tuple(prefix_ids) + branch_ids + tuple(suffix_ids) for branch_ids in raw.token_ids_per_branch
        )
        return LLMConditioning(
            inputs_embeds=full_embeds,
            prompt=prompt,
            token_ids_per_branch=wrapped_branches,
        )

    def _build_raw_conditioning(self, prompt: str, add_bos_token: bool) -> LLMConditioning:
        """Core completion-mode compilation path (shared by raw and chat modes)."""
        branches, branch_weights, normalize_weights = self._parse_prompt(prompt)
        compiled = [self._compile_branch(branch, add_bos_token) for branch in branches]
        embeddings_per_branch = [embeddings for embeddings, _ in compiled]
        token_ids_per_branch = tuple(tuple(ids) for _, ids in compiled)

        if len(embeddings_per_branch) == 1:
            return LLMConditioning(
                inputs_embeds=embeddings_per_branch[0],
                prompt=prompt,
                token_ids_per_branch=token_ids_per_branch,
            )

        aligned = align_embedding_sequences(
            embeddings_per_branch,
            list(token_ids_per_branch),
            self.alignment_strategy,
            self.get_neutral_embedding(),
        )
        blended = blend_embeddings(aligned, branch_weights, normalize_weights)
        return LLMConditioning(
            inputs_embeds=blended,
            prompt=prompt,
            token_ids_per_branch=token_ids_per_branch,
        )

    def get_neutral_embedding(self) -> np.ndarray:
        """The PadFillMode fill vector: the neutral target for both padding
        and INTERPOLATE_NEUTRAL fragment weighting (cached)."""
        if self._neutral_embedding is None:
            self._neutral_embedding = _resolve_neutral_embedding(self.backend, self.pad_fill_mode)
        return self._neutral_embedding

    # ------------------------------------------------------------ internals

    def _parse_prompt(self, prompt: str) -> Tuple[List[FlattenedPrompt], List[float], bool]:
        conjunction = self._prompt_parser.parse_conjunction(prompt)
        if conjunction.lora_weights:
            raise NotImplementedError("LoRA syntax (.withLora) is not supported for LLMs")
        if len(conjunction.prompts) != 1:
            raise NotImplementedError(
                "Conjunctions (.and()) are not supported for LLMs; use .blend() for embedding "
                "interpolation or weighted fragments for sequential prompts."
            )
        (only_prompt,) = conjunction.prompts
        if isinstance(only_prompt, Blend):
            return list(only_prompt.prompts), list(only_prompt.weights), only_prompt.normalize_weights
        return [only_prompt], [1.0], False

    def _split_chat_template(self, chat_config: ChatTemplateConfig) -> Tuple[str, str]:
        """Render the conversation shell around a sentinel standing in for the
        user prompt, and split it into the (prefix, suffix) control-token text.
        The sentinel must survive rendering intact and appear exactly once."""
        messages: List[dict] = []
        if chat_config.system_prompt is not None:
            messages.append({"role": "system", "content": chat_config.system_prompt})
        messages.extend(chat_config.history)
        messages.append({"role": "user", "content": USER_PROMPT_SENTINEL})
        rendered = self.backend.render_chat_template(messages, chat_config.add_generation_prompt)
        if rendered.count(USER_PROMPT_SENTINEL) != 1:
            raise ValueError(
                f"chat template must preserve the user prompt sentinel exactly once; "
                f"found {rendered.count(USER_PROMPT_SENTINEL)} occurrences of {USER_PROMPT_SENTINEL!r}"
            )
        return rendered.split(USER_PROMPT_SENTINEL, 1)

    def _compile_branch(self, branch: FlattenedPrompt, add_bos_token: bool) -> Tuple[np.ndarray, List[int]]:
        if any(isinstance(fragment, CrossAttentionControlledFragment) for fragment in branch.children):
            raise NotImplementedError("Cross-attention swap (.swap()) is not supported for LLMs")
        token_ids, fragment_weights = self._tokenize_weighted_fragments(branch)
        embeddings = self.backend.embed_tokens(token_ids)
        embeddings = apply_fragment_weights(
            embeddings, fragment_weights, self.fragment_weighting_mode, self.get_neutral_embedding()
        )
        if add_bos_token:
            bos_ids = self.backend.tokenize("", add_special_tokens=True)
            if bos_ids:
                # BOS is prepended AFTER fragment weighting so it is never distorted
                embeddings = np.concatenate(
                    [self.backend.embed_tokens(bos_ids), embeddings.astype(np.float32, copy=False)], axis=0
                )
                token_ids = list(bos_ids) + token_ids
        return embeddings, token_ids

    def _tokenize_weighted_fragments(self, branch: FlattenedPrompt) -> Tuple[List[int], List[float]]:
        """BPE-safe span-preserving tokenization: rebuild the branch text from its
        fragments (single-space separated, exactly as the parser's fragment-fusing
        canonicalizes it), tokenize the whole text in ONE pass with character
        offsets, and attribute each token to the fragment covering it. Never
        tokenize fragments individually: that would break BPE leading-space
        merges (" red" vs "red")."""
        separator = " "
        fragment_spans: List[Tuple[int, int, float]] = []
        cursor = 0
        for index, fragment in enumerate(branch.children):
            start = cursor
            if index > 0:
                cursor += len(separator)  # the separator space belongs to the following fragment
            cursor += len(fragment.text)
            fragment_spans.append((start, cursor, fragment.weight))
        full_text = separator.join(fragment.text for fragment in branch.children)
        token_ids, char_spans = self.backend.tokenize_with_offsets(full_text, add_special_tokens=False)
        return token_ids, [_weight_of_span(fragment_spans, start, end) for start, end in char_spans]


def apply_fragment_weights(
    embeddings: np.ndarray,
    weights: Sequence[float],
    mode: FragmentWeightingMode,
    neutral_embedding: np.ndarray,
) -> np.ndarray:
    """Apply per-token fragment weights to input embeddings.

    INTERPOLATE_NEUTRAL: e' = (1 - w) * neutral + w * e - rotates the embedding
    direction continuously toward/through the neutral vector, which survives
    the RMSNorm that pre-norm causal LLMs apply (plain scaling does not).
    SCALE: e' = w * e.
    Tokens at w == 1.0 are left bit-for-bit unchanged (identity invariant).
    """
    if len(weights) != embeddings.shape[0]:
        raise ValueError(f"expected {embeddings.shape[0]} weights, got {len(weights)}")
    result = embeddings.astype(np.float32, copy=True)
    weight_array = np.asarray(weights, dtype=np.float32)
    weighted_rows = weight_array != np.float32(1.0)
    if not weighted_rows.any():
        return result
    ws = weight_array[weighted_rows, None]
    if mode is FragmentWeightingMode.SCALE:
        result[weighted_rows] = ws * result[weighted_rows]
    else:
        neutral = np.asarray(neutral_embedding, dtype=np.float32)[None, :]
        result[weighted_rows] = (np.float32(1.0) - ws) * neutral + ws * result[weighted_rows]
    return result


def align_embedding_sequences(
    sequences: List[np.ndarray],
    token_ids_per_branch: List[List[int]],
    strategy: AlignmentStrategy,
    pad_embedding: np.ndarray,
) -> List[np.ndarray]:
    """Pad all branches to a common (max_len, hidden_size) shape so that they
    can be blended position-by-position, preserving whatever alignment matters
    (shared affixes, the recency-critical final tokens, or the prefix)."""
    if len(sequences) != len(token_ids_per_branch):
        raise ValueError("sequences and token_ids_per_branch must have the same length")
    if len(sequences) < 2:
        return [np.ascontiguousarray(seq, dtype=np.float32) for seq in sequences]

    if strategy in (AlignmentStrategy.SHARED_AFFIX_LEFT, AlignmentStrategy.SHARED_AFFIX_RIGHT):
        prefix_len = _common_prefix_length(token_ids_per_branch)
        min_len = min(len(ids) for ids in token_ids_per_branch)
        suffix_len = min(_common_suffix_length(token_ids_per_branch), min_len - prefix_len)
        segments = [
            (
                sequence[:prefix_len],
                sequence[prefix_len:sequence.shape[0] - suffix_len] if suffix_len else sequence[prefix_len:],
                sequence[sequence.shape[0] - suffix_len:] if suffix_len else sequence[0:0],
            )
            for sequence in sequences
        ]
        max_middle_len = max(middle.shape[0] for _, middle, _ in segments)
        aligned: List[np.ndarray] = []
        for prefix, middle, suffix in segments:
            pad = _pad_rows(max_middle_len - middle.shape[0], pad_embedding)
            parts = [prefix] + ([pad, middle] if strategy is AlignmentStrategy.SHARED_AFFIX_LEFT else [middle, pad]) + [suffix]
            aligned.append(np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32))
        return aligned

    max_len = max(sequence.shape[0] for sequence in sequences)
    aligned = []
    for sequence in sequences:
        pad = _pad_rows(max_len - sequence.shape[0], pad_embedding)
        parts = [pad, sequence] if strategy is AlignmentStrategy.LEFT_PAD else [sequence, pad]
        aligned.append(np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32))
    return aligned


def blend_embeddings(
    aligned_sequences: List[np.ndarray],
    weights: Sequence[float],
    normalize_weights: bool,
) -> np.ndarray:
    """Weighted sum of identically-shaped float32 embedding sequences."""
    if normalize_weights:
        total = sum(abs(float(w)) for w in weights)
        if total == 0:
            raise ValueError("Blend weights sum to zero")
        weights = [float(w) / total for w in weights]
    blended = np.zeros_like(np.asarray(aligned_sequences[0], dtype=np.float32))
    for sequence, weight in zip(aligned_sequences, weights):
        blended += np.asarray(sequence, dtype=np.float32) * np.float32(weight)
    return np.ascontiguousarray(blended, dtype=np.float32)


def _resolve_neutral_embedding(backend: LLMBackend, pad_fill_mode: PadFillMode) -> np.ndarray:
    if pad_fill_mode is PadFillMode.SPACE:
        space_ids = backend.tokenize(" ", add_special_tokens=False)
        if space_ids:
            return backend.embed_tokens([space_ids[-1]])[0].astype(np.float32)
        return backend.get_mean_embedding().astype(np.float32)  # no space token: fall back to mean
    if pad_fill_mode is PadFillMode.MEAN_EMBEDDING:
        return backend.get_mean_embedding().astype(np.float32)
    if pad_fill_mode is PadFillMode.PAD_TOKEN:
        return backend.embed_tokens([backend.pad_token_id])[0].astype(np.float32)
    return np.zeros([backend.hidden_size], dtype=np.float32)


def _weight_of_span(fragment_spans: List[Tuple[int, int, float]], start: int, end: int) -> float:
    midpoint = (start + end) // 2
    for fragment_start, fragment_end, weight in fragment_spans:
        if fragment_start <= midpoint < fragment_end:
            return weight
    # no fragment contains the midpoint (e.g. zero-width token span): use max overlap
    best_weight = 1.0
    best_overlap = 0
    for fragment_start, fragment_end, weight in fragment_spans:
        overlap = min(end, fragment_end) - max(start, fragment_start)
        if overlap > best_overlap:
            best_weight, best_overlap = weight, overlap
    return best_weight


def _common_prefix_length(token_id_lists: List[List[int]]) -> int:
    length = 0
    for tokens in zip(*token_id_lists):
        if len(set(tokens)) != 1:
            break
        length += 1
    return length


def _common_suffix_length(token_id_lists: List[List[int]]) -> int:
    return _common_prefix_length([list(reversed(ids)) for ids in token_id_lists])


def _pad_rows(count: int, pad_embedding: np.ndarray) -> np.ndarray:
    pad = np.asarray(pad_embedding, dtype=np.float32).reshape(1, -1)
    if count <= 0:
        return np.zeros([0, pad.shape[1]], dtype=np.float32)
    return np.repeat(pad, count, axis=0)
