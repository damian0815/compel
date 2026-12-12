"""
Deterministic, CPU-only test fixtures for the compel.llm package.

DummyLLMBackend implements the full LLMBackend protocol with numpy math only:
no torch/diffusers model weights and no mlx are touched, so LLM tests run fast
everywhere. Never download models in these tests.
"""

from typing import Literal, Optional, Sequence

import numpy as np

from compel.llm import GenerationConfig, LLMBackend, LLMConditioning
from prompting_test_utils import KNOWN_WORDS

DEFAULT_HIDDEN_SIZE = 8
DEFAULT_NUM_LAYERS = 3

CHATML_TEMPLATE = "<|im_start|>{role}\n{content}<|im_end|>\n"


def _make_embedding_table(vocab_size: int, hidden_size: int, seed: int = 1234) -> np.ndarray:
    """Deterministic float32 embedding table; rows are distinct and non-zero."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal([vocab_size, hidden_size]).astype(np.float32)


class DummyLLMBackend:
    """A tiny deterministic 'model' satisfying LLMBackend.

    Vocabulary: KNOWN_WORDS (a, b, c, gone, home, into, punctuation - unknown
    words tokenize to unk_token_id), the " " space token, BOS/EOS/PAD, and
    ChatML-style control tokens.

    The 'model' is a 3-layer causal mean-pool: the hidden state at each layer
    for each position is the row-mean of the previous layer over positions
    0..i (float32, float64 accumulation). Greedy decoding reads logits from
    layer 0 hidden states at the last position: a plain numpy matrix product,
    so outputs are reproducible across runs and platforms.
    """

    def __init__(
        self,
        hidden_size: int = DEFAULT_HIDDEN_SIZE,
        num_layers: int = DEFAULT_NUM_LAYERS,
        seed: int = 1234,
        has_pad_token: bool = True,
        chat_template: Optional[str] = CHATML_TEMPLATE,
    ):
        # token order: known words, then space and special/control tokens
        self.tokens = list(KNOWN_WORDS) + [" ", "<|bos|>", "<|pad|>", "<|eos|>", "<|im_start|>", "<|im_end|>"]
        self.unk_token_id = len(self.tokens)
        self.tokens.append("<|unk|>")
        self.space_token_id = self.tokens.index(" ")
        self.bos_token_id = self.tokens.index("<|bos|>")
        self.pad_token_id_value = self.tokens.index("<|pad|>") if has_pad_token else None
        self.eos_token_id_value = self.tokens.index("<|eos|>")
        self.chat_template = chat_template

        self._hidden_size = hidden_size
        self._num_layers = num_layers
        self.embedding_table = _make_embedding_table(len(self.tokens), hidden_size, seed)
        # vocab_size + 1 so that generated ids can include '\n' (a plain char,
        # never a vocab token), keeping greedy decoding out of the stop set
        rng = np.random.default_rng(seed + 1)
        self._logit_matrix = rng.standard_normal([self.vocab_size + 1, hidden_size]).astype(np.float32)
        self._mean_embedding: Optional[np.ndarray] = None

    # --------------------------------------------------------------- protocol

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def pad_token_id(self) -> int:
        # falls back to eos_token_id when the tokenizer has no pad token
        if self.pad_token_id_value is not None:
            return self.pad_token_id_value
        return self.eos_token_id

    @property
    def eos_token_id(self) -> int:
        return self.eos_token_id_value

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def tokenize(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.tokenize_with_offsets(text, add_special_tokens)[0]

    def tokenize_with_offsets(
        self, text: str, add_special_tokens: bool = False
    ) -> tuple[list[int], list[tuple[int, int]]]:
        token_ids: list[int] = []
        char_spans: list[tuple[int, int]] = []

        def add(token_id: int, start: int, end: int):
            token_ids.append(token_id)
            char_spans.append((start, end))

        if add_special_tokens:
            add(self.bos_token_id, 0, 0)
        cursor = 0
        while cursor < len(text):
            char = text[cursor]
            if char.isspace():
                # runs of whitespace collapse into single space tokens
                end = cursor
                while end < len(text) and text[end].isspace():
                    end += 1
                add(self.space_token_id, cursor, end)
                cursor = end
                continue
            matched = self._match_special_at(text, cursor)
            if matched is not None:
                token, token_length = matched
                add(self.tokens.index(token), cursor, cursor + token_length)
                cursor += token_length
                continue
            if char.isalnum():
                end = cursor
                while end < len(text) and text[end].isalnum():
                    end += 1
                add(self._word_token_id(text[cursor:end]), cursor, end)
                cursor = end
                continue
            add(self._word_token_id(char), cursor, cursor + 1)
            cursor += 1
        return token_ids, char_spans

    def embed_tokens(self, token_ids: Sequence[int]) -> np.ndarray:
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.size and (ids.min() < 0 or ids.max() >= self.vocab_size):
            raise ValueError(f"token id out of range [0, {self.vocab_size}) in {token_ids}")
        return self.embedding_table[ids].astype(np.float32)

    def get_mean_embedding(self) -> np.ndarray:
        if self._mean_embedding is None:
            self._mean_embedding = self.embedding_table.mean(axis=0).astype(np.float32)
        return self._mean_embedding

    def render_chat_template(
        self, messages: Sequence[dict[str, str]], add_generation_prompt: bool = True
    ) -> str:
        if self.chat_template is None:
            raise ValueError("Tokenizer does not define a chat_template; use raw completion mode instead")
        rendered = "".join(
            self.chat_template.format(role=message["role"], content=message["content"])
            for message in messages
        )
        if add_generation_prompt:
            rendered += "<|im_start|>assistant\n"
        return rendered

    def generate(self, conditioning: LLMConditioning, config: Optional[GenerationConfig] = None) -> str:
        if config is None:
            config = GenerationConfig()
        stop_ids = set(config.stop_token_ids) | {self.eos_token_id}
        prefill_embeds = self._embed(conditioning.inputs_embeds)
        generated: list[int] = []
        for _ in range(config.max_new_tokens):
            hidden = self._forward_causal_mean(
                np.concatenate([prefill_embeds, self.embed_tokens(generated)], axis=0)
            )
            logits = hidden[-1][-1] @ self._logit_matrix.T
            next_id = int(np.argmax(logits))
            if next_id in stop_ids:
                break
            generated.append(next_id)
        return "".join(self._decode_char(token_id) for token_id in generated)

    def extract_activations(
        self,
        prompts: Sequence[str],
        layers: Sequence[int],
        token_position: Literal["last", "mean", "all"] = "last",
    ) -> dict[int, list[np.ndarray]]:
        if token_position not in ("last", "mean", "all"):
            raise ValueError(f"unknown token_position '{token_position}'")
        layer_ids = sorted(set(int(layer) if layer >= 0 else int(layer) + self.num_layers for layer in layers))
        for layer in layer_ids:
            if not 0 <= layer < self.num_layers:
                raise ValueError(f"layer {layer} out of range [0, {self.num_layers})")

        result: dict[int, list[np.ndarray]] = {layer: [] for layer in layer_ids}
        for prompt in prompts:
            hidden_by_layer = self._forward_causal_mean(self._embed(self.embed_tokens(self.tokenize(prompt))))
            for layer in layer_ids:
                hidden = hidden_by_layer[layer]
                if token_position == "last":
                    result[layer].append(hidden[-1])
                elif token_position == "mean":
                    result[layer].append(hidden.mean(axis=0, dtype=np.float64).astype(np.float32))
                else:
                    result[layer].append(hidden.copy())
        return result

    # ------------------------------------------------------------ internals

    def _match_special_at(self, text: str, position: int):
        """Longest vocab special token (one starting with '<') matching at position."""
        if text[position] != "<":
            return None
        best = None
        for token in self.tokens:
            if token.startswith("<") and token != "<":
                if text.startswith(token, position) and (best is None or len(token) > len(best[0])):
                    best = (token, len(token))
        return best

    def _word_token_id(self, word: str) -> int:
        try:
            return self.tokens.index(word)
        except ValueError:
            pass
        if word + "</w>" in self.tokens:  # KNOWN_WORDS use RoBERTa-style end-of-word variants
            return self.tokens.index(word + "</w>")
        if word.endswith("</w>") and word[:-len("</w>")] in self.tokens:
            return self.tokens.index(word[:-len("</w>")])
        return self.unk_token_id

    def _decode_char(self, token_id: int) -> str:
        if 0 <= token_id < len(self.tokens):
            return self.tokens[token_id]
        return chr(ord("a") + (token_id - len(self.tokens)) % 26)

    def _embed(self, inputs_embeds: np.ndarray) -> np.ndarray:
        if inputs_embeds.ndim != 2 or inputs_embeds.shape[1] != self.hidden_size:
            raise ValueError(
                f"inputs_embeds must be shaped (seq_len, {self.hidden_size}), got {inputs_embeds.shape}"
            )
        return inputs_embeds.astype(np.float32)

    def _forward_causal_mean(self, embeddings: np.ndarray) -> list[np.ndarray]:
        """Run the num_layers 'transformer' layers. Returns a list indexed by
        layer id of (seq_len, hidden_size) float32 hidden states, where each
        position is the mean over positions 0..i of the previous layer (a
        causal pooling 'attention' with deterministic per-layer scaling)."""
        hidden = embeddings.astype(np.float32)
        hidden_by_layer: list[np.ndarray] = []
        for layer in range(self.num_layers):
            cumulative = np.cumsum(hidden.astype(np.float64), axis=0)
            counts = np.arange(1, hidden.shape[0] + 1, dtype=np.float64)[:, None]
            hidden = ((cumulative / counts) * (0.5 ** layer)).astype(np.float32)
            hidden_by_layer.append(hidden)
        return hidden_by_layer
