"""
Tests for MLXBackend (compel-4w6.4).

Two layers:
* Synthetic tests build a tiny in-memory mlx.nn.Module matching the mlx_lm
  structure (model.model.embed_tokens / layers / norm, optional lm_head) plus a
  dummy tokenizer, so no model files are ever downloaded.
* A real-model smoke test, gated on COMPEL_RUN_MLX_SMOKE_TESTS=1, loads
  COMPEL_MLX_TEST_MODEL (default mlx-community/Qwen2.5-0.5B-Instruct-4bit).

The MLX tests also skip cleanly when mlx is installed but Metal is not usable
(e.g. headless/sandboxed sessions without MTLSharedEvent support).
"""

import os
import subprocess
import sys
import unittest

import numpy as np

HAS_MLX = False
_mx = None
_nn = None
try:
    import mlx.core as _mx
    import mlx.nn as _nn
    import mlx_lm  # noqa: F401

    _probe = _mx.array([[1.0, 2.0], [3.0, 4.0]])
    _product = _mx.matmul(_probe, _probe)
    _mx.eval(_product)
    HAS_MLX = float(_product[0, 0].item()) == 7.0
except Exception:
    HAS_MLX = False

if HAS_MLX:
    from compel.llm.mlx_backend import MLXBackend


VOCAB_CHARS = ["a", "b", "c", "d", "e"]
SPECIALS = ["<|bos|>", "<|eos|>", "<|pad|>", "<|im_start|>", "<|im_end|>"]
CHATML_TEMPLATE = "<|im_start|>{role}\n{content}<|im_end|>\n"
SPACE_TOKEN = " "


class SyntheticTokenizer:
    """Char-level tokenizer over a tiny vocab, mimicking the parts of the
    mlx_lm TokenizerWrapper / HF interface MLXBackend uses.

    supports_offsets=False models a slow tokenizer: __call__ with
    return_offsets_mapping raises TypeError, forcing the backend's
    character-cursor fallback."""

    def __init__(
        self,
        has_pad_token=True,
        supports_offsets=True,
        chat_template=CHATML_TEMPLATE,
        add_bos_on_special=False,
    ):
        self.tokens = VOCAB_CHARS + [SPACE_TOKEN] + SPECIALS
        self.bos_token_id = self.tokens.index("<|bos|>")
        self.eos_token_id = self.tokens.index("<|eos|>")
        self.pad_token_id = self.tokens.index("<|pad|>") if has_pad_token else None
        self.chat_template = chat_template
        self.supports_offsets = supports_offsets
        self.add_bos_on_special = add_bos_on_special

    def _token_id(self, char):
        return self.tokens.index(char) if char in self.tokens else self.tokens.index("a")

    def encode(self, text, add_special_tokens=False):
        ids = [self._token_id(char) for char in text]
        if add_special_tokens and self.add_bos_on_special:
            ids = [self.bos_token_id] + ids
        return ids

    def decode(self, ids, skip_special_tokens=True):
        pieces = []
        for token_id in ids:
            token = self.tokens[int(token_id)] if 0 <= int(token_id) < len(self.tokens) else "?"
            if token in SPECIALS and token != SPACE_TOKEN:
                continue
            pieces.append(token)
        return "".join(pieces)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        if return_offsets_mapping and not self.supports_offsets:
            raise TypeError("This tokenizer does not implement offset mappings")
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_offsets_mapping:
            spans = [(index, index + 1) for index in range(len(ids))]
            return {"input_ids": ids, "offset_mapping": spans}
        return {"input_ids": ids}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        rendered = "".join(
            self.chat_template.format(role=m["role"], content=m["content"]) for m in messages
        )
        if add_generation_prompt:
            rendered += "<|im_start|>assistant\n"
        return rendered

    def __len__(self):
        return len(self.tokens)


if HAS_MLX:

    class TinyBlock(_nn.Module):
        """Stateless stand-in for a transformer layer: affine and observable."""

        def __call__(self, h, mask=None, cache=None):
            return h * 0.5 + 1.0

    class ConstantLogitHead(_nn.Module):
        """Ignores hidden states and emits fixed vocab logits (deterministic greedy decoding)."""

        def __init__(self, logits):
            super().__init__()
            self.logits = _mx.array([logits], dtype=_mx.float32)
            self.vocab_size = len(logits)

        def __call__(self, h):
            batch, seq_len, _ = h.shape
            return _mx.broadcast_to(self.logits.reshape(1, 1, -1), (batch, seq_len, self.vocab_size))

    class TinyBackbone(_nn.Module):
        def __init__(self, vocab_size, hidden_size, num_layers=2, quantize=False):
            super().__init__()
            embedding = _nn.Embedding(vocab_size, hidden_size)
            if quantize:
                group_size = max(g for g in (32, 64, 128) if hidden_size % g == 0)
                self.embed_tokens = _nn.QuantizedEmbedding.from_embedding(embedding, group_size=group_size, bits=4)
            else:
                self.embed_tokens = embedding
            self.layers = [TinyBlock() for _ in range(num_layers)]
            self.norm = _nn.RMSNorm(hidden_size)

    class TinyCausalModel(_nn.Module):
        """Matches the mlx_lm Model shape: model.model.{embed_tokens,layers,norm}
        (+ lm_head when untied), with make_cache() like real mlx_lm models."""

        def __init__(self, hidden_size=8, vocab_size=None, num_layers=2, tied=True, quantize=False, lm_head=None):
            super().__init__()
            vocab_size = vocab_size or len(VOCAB_CHARS + [SPACE_TOKEN] + SPECIALS)
            self.model = TinyBackbone(vocab_size, hidden_size, num_layers, quantize=quantize)
            if not tied and lm_head is None:
                self.lm_head = _nn.Linear(hidden_size, vocab_size, bias=False)
            elif lm_head is not None:
                self.lm_head = lm_head
            self._num_layers = num_layers

        def make_cache(self):
            return [None] * self._num_layers


def make_backend(**model_kwargs):
    model = TinyCausalModel(**model_kwargs)
    return MLXBackend(model, SyntheticTokenizer())


@unittest.skipUnless(HAS_MLX, "mlx not installed or Metal unavailable")
class TestConstructionAndInspection(unittest.TestCase):
    def test_protocol_compliance(self):
        from compel.llm import LLMBackend

        self.assertIsInstance(make_backend(), LLMBackend)

    def test_inspection_matches_model(self):
        backend = make_backend(hidden_size=6, num_layers=3)
        self.assertEqual(backend.hidden_size, 6)
        self.assertEqual(backend.num_layers, 3)
        self.assertEqual(len(backend.model.model.layers), 3)

    def test_unsupported_architecture_raises_type_error(self):
        class NotALanguageModel:
            pass

        with self.assertRaisesRegex(TypeError, "unsupported architecture"):
            MLXBackend(NotALanguageModel(), SyntheticTokenizer())
        with self.assertRaisesRegex(TypeError, "model.norm"):
            backbone_less = TinyCausalModel()
            delattr(backbone_less.model, "norm")
            MLXBackend(backbone_less, SyntheticTokenizer())

    def test_pad_token_id_falls_back_to_eos(self):
        backend = MLXBackend(TinyCausalModel(), SyntheticTokenizer(has_pad_token=False))
        self.assertEqual(backend.pad_token_id, backend.eos_token_id)
        with_pad = MLXBackend(TinyCausalModel(), SyntheticTokenizer(has_pad_token=True))
        self.assertNotEqual(with_pad.pad_token_id, with_pad.eos_token_id)


@unittest.skipUnless(HAS_MLX, "mlx not installed or Metal unavailable")
class TestTokenization(unittest.TestCase):
    def test_tokenize_delegates(self):
        backend = make_backend()
        self.assertEqual(backend.tokenize("abc"), backend.tokenizer.encode("abc"))
        self.assertEqual(backend.tokenize("abc", add_special_tokens=True), backend.tokenizer.encode("abc", True))

    def test_offsets_fast_path(self):
        backend = make_backend()  # supports_offsets=True
        token_ids, spans = backend.tokenize_with_offsets("abc")
        self.assertEqual(len(token_ids), len(spans))
        self.assertEqual("".join("abc"[s:e] for s, e in spans), "abc")
        self.assertEqual(spans, [(0, 1), (1, 2), (2, 3)])

    def test_offsets_cursor_fallback_is_span_preserving(self):
        backend = MLXBackend(
            TinyCausalModel(), SyntheticTokenizer(supports_offsets=False, add_bos_on_special=True)
        )
        text = "a b c"
        token_ids, spans = backend.tokenize_with_offsets(text)
        self.assertEqual(len(token_ids), len(spans))
        self.assertEqual("".join(text[s:e] for s, e in spans), text)
        # specials are not part of the text: zero-width, then cursor resumes
        ids_special, spans_special = backend.tokenize_with_offsets(text, add_special_tokens=True)
        self.assertEqual(ids_special[0], backend.tokenizer.bos_token_id)
        self.assertEqual(spans_special[0], (0, 0))
        self.assertEqual(len(ids_special), len(spans_special))

    def test_render_chat_template(self):
        backend = make_backend()
        rendered = backend.render_chat_template([{"role": "user", "content": "hello"}])
        self.assertIn("<|im_start|>user\nhello<|im_end|>", rendered)
        self.assertTrue(rendered.endswith("<|im_start|>assistant\n"))
        without_generation = backend.render_chat_template(
            [{"role": "user", "content": "hi"}], add_generation_prompt=False
        )
        self.assertFalse(without_generation.endswith("<|im_start|>assistant\n"))

    def test_render_chat_template_requires_template(self):
        backend = MLXBackend(TinyCausalModel(), SyntheticTokenizer(chat_template=None))
        with self.assertRaisesRegex(ValueError, "chat_template"):
            backend.render_chat_template([{"role": "user", "content": "x"}])


@unittest.skipUnless(HAS_MLX, "mlx not installed or Metal unavailable")
class TestEmbeddings(unittest.TestCase):
    def test_embed_tokens_float32_contiguous(self):
        backend = make_backend()
        embeddings = backend.embed_tokens([0, 1, 2, 3])
        self.assertEqual(embeddings.shape, (4, backend.hidden_size))
        self.assertEqual(embeddings.dtype, np.float32)
        self.assertTrue(embeddings.flags["C_CONTIGUOUS"])
        # exact table lookup
        weight = np.asarray(backend.model.model.embed_tokens.weight)
        np.testing.assert_allclose(embeddings, weight[[0, 1, 2, 3]], rtol=1e-6)

    def test_embed_tokens_empty(self):
        backend = make_backend()
        embeddings = backend.embed_tokens([])
        self.assertEqual(embeddings.shape, (0, backend.hidden_size))
        self.assertEqual(embeddings.dtype, np.float32)

    def test_mean_embedding_shapes_and_cache(self):
        backend = make_backend()
        mean = backend.get_mean_embedding()
        self.assertEqual(mean.shape, (backend.hidden_size,))
        self.assertEqual(mean.dtype, np.float32)
        self.assertTrue(mean.flags["C_CONTIGUOUS"])
        self.assertIs(backend.get_mean_embedding(), mean)  # cached
        weight = np.asarray(backend.model.model.embed_tokens.weight, dtype=np.float64)
        np.testing.assert_allclose(mean, weight.mean(axis=0), rtol=1e-4, atol=1e-6)

    def test_mean_embedding_quantized(self):
        backend = MLXBackend(TinyCausalModel(hidden_size=64, quantize=True), SyntheticTokenizer())
        mean = backend.get_mean_embedding()
        self.assertEqual(mean.shape, (backend.hidden_size,))
        rows = np.stack([backend.embed_tokens([i])[0] for i in range(len(backend.tokenizer))])
        np.testing.assert_allclose(mean, rows.mean(axis=0, dtype=np.float64), rtol=1e-4, atol=1e-6)

    def test_tied_projection_uses_as_linear(self):
        backend = make_backend(tied=True)
        self.assertFalse(hasattr(backend.model, "lm_head"))
        h = backend._mx.ones((1, 3, backend.hidden_size), dtype=backend._mx.float32)
        logits = backend._project_logits(h)
        self.assertEqual(logits.shape, (1, 3, len(backend.tokenizer)))


@unittest.skipUnless(HAS_MLX, "mlx not installed or Metal unavailable")
class TestExtractActivations(unittest.TestCase):
    def setUp(self):
        self.backend = make_backend(hidden_size=5, num_layers=2)

    def _assert_float32(self, array):
        self.assertEqual(array.dtype, np.float32)
        self.assertTrue(array.flags["C_CONTIGUOUS"])

    def test_last_mean_all_shapes(self):
        token_ids = self.backend.tokenize("abcd")
        for position, expected_shape in [("last", (5,)), ("mean", (5,)), ("all", (len(token_ids), 5))]:
            result = self.backend.extract_activations(["abcd"], [0, 1], token_position=position)
            self.assertEqual(set(result), {0, 1})
            self.assertEqual(len(result[0]), 1)
            for array in result.values():
                self._assert_float32(array[0])
                self.assertEqual(array[0].shape, expected_shape)

    def test_values_match_forward(self):
        # TinyBlock is h * 0.5 + 1.0, so layer 0 = f0(embeds), layer 1 = f1(f0(embeds))
        embeds = self.backend.embed_tokens(self.backend.tokenize("abc"))
        expected = embeds * 0.5 + 1.0
        result = self.backend.extract_activations(["abc"], [0], token_position="all")[0][0]
        np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)
        expected_second = expected * 0.5 + 1.0
        result_second = self.backend.extract_activations(["abc"], [1], token_position="all")[1][0]
        np.testing.assert_allclose(result_second, expected_second, rtol=1e-5, atol=1e-6)

    def test_multiple_prompts_and_negative_layers(self):
        result = self.backend.extract_activations(["ab", "abc"], [-1], token_position="last")
        self.assertEqual(set(result), {1})  # -1 normalized to last layer
        self.assertEqual(len(result[1]), 2)
        self.assertEqual(result[1][0].shape, (5,))

    def test_invalid_layers_and_position(self):
        with self.assertRaisesRegex(ValueError, "out of range"):
            self.backend.extract_activations(["ab"], [2])
        with self.assertRaisesRegex(ValueError, "out of range"):
            self.backend.extract_activations(["ab"], [-3])
        with self.assertRaisesRegex(ValueError, "token_position"):
            self.backend.extract_activations(["ab"], [0], token_position="middle")
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.backend.extract_activations([""], [0])


@unittest.skipUnless(HAS_MLX, "mlx not installed or Metal unavailable")
class TestGenerate(unittest.TestCase):
    def _backend_with_head(self, logits, **kwargs):
        head = ConstantLogitHead(logits)
        model = TinyCausalModel(lm_head=head, **kwargs)
        return MLXBackend(model, SyntheticTokenizer())

    def _conditioning(self, backend, text="abc"):
        from compel.llm import LLMConditioning

        return LLMConditioning(backend.embed_tokens(backend.tokenize(text)), text)

    def test_greedy_follows_argmax(self):
        logits = [0.0] * len(VOCAB_CHARS + [SPACE_TOKEN] + SPECIALS)
        logits[3] = 10.0  # always pick token id 3 ('d')
        backend = self._backend_with_head(logits)
        from compel.llm import GenerationConfig

        out = backend.generate(self._conditioning(backend), GenerationConfig(temperature=0.0, max_new_tokens=4))
        self.assertEqual(out, "dddd")

    def test_stops_on_eos(self):
        from compel.llm import GenerationConfig

        class CountingHead(_nn.Module):
            """Picks token 'd' for the first two steps, then EOS."""

            def __init__(self, vocab_size, eos_id):
                super().__init__()
                self.step = 0
                self.vocab_size = vocab_size
                self.eos_id = eos_id

            def __call__(self, h):
                choice = 3 if self.step < 2 else self.eos_id
                self.step += 1
                row = [0.0] * self.vocab_size
                row[choice] = 10.0
                return _mx.array([[row]], dtype=_mx.float32)

        tokenizer = SyntheticTokenizer()
        head = CountingHead(len(tokenizer.tokens), tokenizer.eos_token_id)
        backend = MLXBackend(TinyCausalModel(lm_head=head), tokenizer)
        out = backend.generate(self._conditioning(backend), GenerationConfig(max_new_tokens=10))
        self.assertEqual(out, "dd")

    def test_stop_token_ids_and_max_new_tokens(self):
        from compel.llm import GenerationConfig

        logits = [0.0] * len(VOCAB_CHARS + [SPACE_TOKEN] + SPECIALS)
        logits[3] = 10.0
        backend = self._backend_with_head(logits)
        out = backend.generate(
            self._conditioning(backend), GenerationConfig(max_new_tokens=5, stop_token_ids=(3,))
        )
        self.assertEqual(out, "")
        out = backend.generate(self._conditioning(backend), GenerationConfig(max_new_tokens=2))
        self.assertEqual(out, "dd")

    def test_greedy_is_deterministic(self):
        model = TinyCausalModel()
        _mx.random.seed(42)
        backend = MLXBackend(model, SyntheticTokenizer())
        conditioning = self._conditioning(backend)
        first = backend.generate(conditioning)
        second = backend.generate(conditioning)
        self.assertEqual(first, second)

    def test_rejects_bad_conditioning(self):
        from compel.llm import LLMConditioning

        backend = make_backend()
        wrong_hidden = np.ones((3, backend.hidden_size + 1), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "seq_len"):
            backend.generate(LLMConditioning(wrong_hidden, "x"))
        with self.assertRaisesRegex(ValueError, "empty"):
            backend.generate(LLMConditioning(np.zeros((0, backend.hidden_size), dtype=np.float32), "x"))

    def test_temperature_top_p_samples_from_nucleus(self):
        from compel.llm import GenerationConfig

        tokenizer = SyntheticTokenizer()
        logits = [0.0] * len(tokenizer.tokens)
        logits[3] = 8.0   # 'd' dominant
        logits[4] = 7.0   # 'e' close second
        backend = self._backend_with_head(logits)
        _mx.random.seed(0)
        sampled = backend.generate(
            self._conditioning(backend), GenerationConfig(temperature=1.0, top_p=0.5, max_new_tokens=16)
        )
        self.assertTrue(set(sampled) <= {"d", "e"}, f"nucleus violated: {sampled!r}")
        self.assertGreater(len(sampled), 0)

    def test_generate_from_compel_blend_conditioning(self):
        """End-to-end: CompelForLLM blending against a real (synthetic) MLXBackend."""
        from compel.llm import CompelForLLM, GenerationConfig

        logits = [0.0] * len(VOCAB_CHARS + [SPACE_TOKEN] + SPECIALS)
        logits[0] = 10.0  # always 'a'
        model = TinyCausalModel(lm_head=ConstantLogitHead(logits))
        backend = MLXBackend(model, SyntheticTokenizer())
        compel_llm = CompelForLLM(backend)
        conditioning = compel_llm.build_conditioning('("a b", "b a").blend(0.6, 0.4)')
        out = backend.generate(conditioning, GenerationConfig(max_new_tokens=3))
        self.assertEqual(out, "aaa")


class TestNoMlxAtImportTime(unittest.TestCase):
    """Constraint 1: importing the compel packages must never import mlx."""

    def test_import_compel_does_not_import_mlx(self):
        code = (
            "import sys, compel, compel.llm, compel.llm.mlx_backend;"
            "assert 'mlx' not in sys.modules, sorted(m for m in sys.modules if m.startswith('mlx'))"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(HAS_MLX, "mlx not installed or Metal unavailable")
@unittest.skipUnless(
    os.environ.get("COMPEL_RUN_MLX_SMOKE_TESTS") == "1",
    "set COMPEL_RUN_MLX_SMOKE_TESTS=1 to run real-model MLX smoke tests",
)
class TestRealModelSmoke(unittest.TestCase):
    """Loads a real quantized mlx_lm model on Apple Silicon and exercises the
    full path: blend sweep -> generation, plus activation extraction."""

    @classmethod
    def setUpClass(cls):
        from compel.llm import CompelForLLM

        model_id = os.environ.get("COMPEL_MLX_TEST_MODEL", "mlx-community/Qwen2.5-0.5B-Instruct-4bit")
        cls.backend = MLXBackend.from_pretrained(model_id)
        cls.compel_llm = CompelForLLM(cls.backend)

    def test_blend_sweep_generates_coherent_text(self):
        from compel.llm import GenerationConfig

        config = GenerationConfig(temperature=0.0, max_new_tokens=24)
        outputs = {}
        for weight in (0.0, 0.5, 1.0):
            prompt = f'("Describe a cat in one sentence.", "Describe a dog in one sentence.").blend({weight}, {1 - weight:.1f})'
            conditioning = self.compel_llm.build_conditioning(prompt)
            self.assertGreater(conditioning.inputs_embeds.shape[0], 0)
            outputs[weight] = self.backend.generate(conditioning, config).strip()
            self.assertGreater(len(outputs[weight]), 0, f"empty output at weight {weight}")
        self.assertNotEqual(outputs[0.0], outputs[1.0])

    def test_extract_activations_real_model(self):
        for position, dim in [("last", 1), ("mean", 1), ("all", 2)]:
            result = self.backend.extract_activations(["hello world"], [0, -1], token_position=position)
            for layer_array in result.values():
                array = layer_array[0]
                self.assertEqual(array.dtype, np.float32)
                self.assertEqual(array.ndim, dim)
                self.assertEqual(array.shape[-1], self.backend.hidden_size)


if __name__ == "__main__":
    unittest.main()
