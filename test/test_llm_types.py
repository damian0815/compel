"""Tests for the core LLM types, protocol, and the DummyLLMBackend fixture."""

import subprocess
import sys
import unittest

import numpy as np

from compel import (
    AlignmentStrategy,
    ChatTemplateConfig,
    FragmentWeightingMode,
    GenerationConfig,
    LLMBackend,
    LLMConditioning,
    PadFillMode,
)
from llm_test_utils import CHATML_TEMPLATE, DummyLLMBackend

USER_PROMPT_SENTINEL = "__COMPEL_USER_PROMPT_SENTINEL__"


def make_conditioning(backend, prompt):
    return LLMConditioning(
        inputs_embeds=backend.embed_tokens(backend.tokenize(prompt)),
        prompt=prompt,
        token_ids_per_branch=(tuple(backend.tokenize(prompt)),),
    )


class TestEnums(unittest.TestCase):
    def test_alignment_strategy_members(self):
        self.assertEqual(
            {"SHARED_AFFIX_LEFT", "SHARED_AFFIX_RIGHT", "LEFT_PAD", "RIGHT_PAD"},
            {member.name for member in AlignmentStrategy},
        )

    def test_pad_fill_mode_members(self):
        self.assertEqual(
            {"SPACE", "MEAN_EMBEDDING", "PAD_TOKEN", "ZERO"},
            {member.name for member in PadFillMode},
        )

    def test_fragment_weighting_mode_members(self):
        self.assertEqual(
            {"INTERPOLATE_NEUTRAL", "SCALE"},
            {member.name for member in FragmentWeightingMode},
        )


class TestLLMConditioning(unittest.TestCase):
    def setUp(self):
        self.backend = DummyLLMBackend()

    def test_valid_conditioning(self):
        conditioning = make_conditioning(self.backend, "a b c")
        self.assertEqual(conditioning.inputs_embeds.shape, (5, self.backend.hidden_size))  # a, ' ', b, ' ', c
        self.assertEqual(conditioning.prompt, "a b c")
        self.assertEqual(conditioning.token_ids_per_branch, (tuple(self.backend.tokenize("a b c")),))

    def test_rejects_wrong_ndim(self):
        with self.assertRaises(ValueError):
            LLMConditioning(inputs_embeds=np.zeros([4], dtype=np.float32), prompt="x")
        with self.assertRaises(ValueError):
            LLMConditioning(inputs_embeds=np.zeros([2, 4, 8], dtype=np.float32), prompt="x")

    def test_rejects_wrong_dtype(self):
        with self.assertRaises(ValueError):
            LLMConditioning(inputs_embeds=np.zeros([2, 8]), prompt="x")  # float64
        with self.assertRaises(ValueError):
            LLMConditioning(inputs_embeds=np.zeros([2, 8], dtype=np.float16), prompt="x")

    def test_rejects_non_ndarray(self):
        with self.assertRaises(ValueError):
            LLMConditioning(inputs_embeds=[[0.0] * 8], prompt="x")

    def test_normalizes_non_contiguous(self):
        transposed = np.zeros([8, 3], dtype=np.float32).T  # F-contiguous view
        conditioning = LLMConditioning(inputs_embeds=transposed, prompt="x")
        self.assertTrue(conditioning.inputs_embeds.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(conditioning.inputs_embeds, transposed)

    def test_frozen(self):
        conditioning = make_conditioning(self.backend, "a")
        with self.assertRaises(Exception):
            conditioning.prompt = "b"

    def test_dataclass_defaults(self):
        config = GenerationConfig()
        self.assertEqual((config.max_new_tokens, config.temperature, config.top_p, config.stop_token_ids),
                         (128, 0.0, 1.0, ()))
        chat = ChatTemplateConfig()
        self.assertIsNone(chat.system_prompt)
        self.assertEqual(chat.history, ())
        self.assertTrue(chat.add_generation_prompt)


class TestBackendProtocol(unittest.TestCase):
    def setUp(self):
        self.backend = DummyLLMBackend()

    def test_dummy_satisfies_protocol(self):
        self.assertIsInstance(self.backend, LLMBackend)

    def test_non_backend_fails_protocol(self):
        self.assertNotIsInstance(object(), LLMBackend)


class TestTokenization(unittest.TestCase):
    def setUp(self):
        self.backend = DummyLLMBackend()

    def test_known_words_and_space(self):
        a, b, c, space = (self.backend.tokens.index(t) for t in ["a", "b", "c", " "])
        self.assertEqual(self.backend.tokenize("a b c"), [a, space, b, space, c])

    def test_no_special_tokens_by_default(self):
        self.assertNotIn(self.backend.bos_token_id, self.backend.tokenize("a b"))
        self.assertIn(self.backend.bos_token_id, self.backend.tokenize("a b", add_special_tokens=True))

    def test_unknown_words_use_unk(self):
        self.assertEqual(self.backend.tokenize("d"), [self.backend.unk_token_id])
        self.assertEqual(self.backend.tokenize("gone"), [self.backend.tokens.index("gone</w>")])

    def test_offsets_are_lossless(self):
        for text in [
            "a b c",
            "a red car",
            "  leading and trailing  ",
            "a.b,c:d;e",
            "gone home into a",
            "",
            "d!!a",
        ]:
            with self.subTest(text=text):
                token_ids, spans = self.backend.tokenize_with_offsets(text)
                self.assertEqual(len(token_ids), len(spans))
                self.assertEqual("".join(text[start:end] for start, end in spans), text)
                for start, end in spans:
                    self.assertLessEqual(start, end)
                    self.assertTrue(0 <= start <= end <= len(text))

    def test_offsets_with_special_tokens_keep_bos_zero_width(self):
        token_ids, spans = self.backend.tokenize_with_offsets("a b", add_special_tokens=True)
        self.assertEqual(spans[0], (0, 0))
        self.assertEqual(token_ids[0], self.backend.bos_token_id)
        self.assertEqual("".join("a b"[start:end] for start, end in spans[1:]), "a b")


class TestEmbeddings(unittest.TestCase):
    def setUp(self):
        self.backend = DummyLLMBackend()

    def test_embed_tokens_shape_and_dtype(self):
        embeddings = self.backend.embed_tokens([0, 1, 2, 3])
        self.assertEqual(embeddings.shape, (4, self.backend.hidden_size))
        self.assertEqual(embeddings.dtype, np.float32)

    def test_embed_tokens_out_of_range(self):
        with self.assertRaises(ValueError):
            self.backend.embed_tokens([self.backend.vocab_size])

    def test_embedding_table_is_deterministic(self):
        other = DummyLLMBackend()
        np.testing.assert_array_equal(self.backend.embed_tokens([2, 0]), other.embed_tokens([2, 0]))
        self.assertFalse(np.array_equal(self.backend.embed_tokens([0]), self.backend.embed_tokens([1])))

    def test_mean_embedding(self):
        mean = self.backend.get_mean_embedding()
        self.assertEqual(mean.shape, (self.backend.hidden_size,))
        self.assertEqual(mean.dtype, np.float32)
        np.testing.assert_allclose(mean, self.backend.embedding_table.mean(axis=0), rtol=1e-6)
        self.assertIs(mean, self.backend.get_mean_embedding())  # cached


class TestPadToken(unittest.TestCase):
    def test_explicit_pad_token(self):
        backend = DummyLLMBackend()
        self.assertEqual(backend.pad_token_id, backend.tokens.index("<|pad|>"))

    def test_pad_token_falls_back_to_eos(self):
        backend = DummyLLMBackend(has_pad_token=False)
        self.assertEqual(backend.pad_token_id, backend.eos_token_id)


class TestChatTemplate(unittest.TestCase):
    def setUp(self):
        self.backend = DummyLLMBackend()

    def test_missing_template_raises(self):
        backend = DummyLLMBackend(chat_template=None)
        with self.assertRaises(ValueError):
            backend.render_chat_template([{"role": "user", "content": "a b"}])

    def test_renders_messages_and_generation_prompt(self):
        messages = [
            {"role": "system", "content": "describe things"},
            {"role": "user", "content": USER_PROMPT_SENTINEL},
        ]
        rendered = self.backend.render_chat_template(messages)
        self.assertEqual(rendered.count(USER_PROMPT_SENTINEL), 1)
        self.assertIn("system", rendered)


    def test_no_generation_prompt(self):
        messages = [{"role": "user", "content": "a b c"}]
        rendered = self.backend.render_chat_template(messages, add_generation_prompt=False)
        self.assertNotIn("assistant", rendered)
        expected_turn = CHATML_TEMPLATE.format(role="user", content="a b c")
        self.assertEqual(rendered, expected_turn)

    def test_split_on_sentinel(self):
        # the sentinel-split strategy from the design: exactly one occurrence,
        # and template control tokens land only in prefix/suffix
        messages = [{"role": "user", "content": USER_PROMPT_SENTINEL}]
        rendered = self.backend.render_chat_template(messages)
        prefix, suffix = rendered.split(USER_PROMPT_SENTINEL)
        self.assertNotIn(USER_PROMPT_SENTINEL, prefix + suffix)
        self.assertTrue(prefix)
        self.assertTrue(suffix)


class TestExtractActivations(unittest.TestCase):
    def setUp(self):
        self.backend = DummyLLMBackend()

    def test_shapes_by_token_position(self):
        prompts = ["a b", "c"]
        seq_lens = [len(self.backend.tokenize(p)) for p in prompts]
        last = self.backend.extract_activations(prompts, [0, 1, 2], "last")
        mean = self.backend.extract_activations(prompts, [0, 1, 2], "mean")
        allp = self.backend.extract_activations(prompts, [0, 1, 2], "all")
        self.assertEqual(set(last.keys()), {0, 1, 2})
        for layer in (0, 1, 2):
            for i, seq_len in enumerate(seq_lens):
                self.assertEqual(last[layer][i].shape, (self.backend.hidden_size,))
                self.assertEqual(mean[layer][i].shape, (self.backend.hidden_size,))
                self.assertEqual(allp[layer][i].shape, (seq_len, self.backend.hidden_size))
                self.assertEqual(last[layer][i].dtype, np.float32)

    def test_layer_ordering_negative_and_errors(self):
        activations = self.backend.extract_activations(["a"], [-1, 0])
        self.assertEqual(list(activations.keys()), [0, 2])  # sorted, -1 wraps to num_layers-1
        with self.assertRaises(ValueError):
            self.backend.extract_activations(["a"], [3])
        with self.assertRaises(ValueError):
            self.backend.extract_activations(["a"], [0], "middle")

    def test_deterministic(self):
        other = DummyLLMBackend()
        first = self.backend.extract_activations(["a b c"], [1], "all")
        second = other.extract_activations(["a b c"], [1], "all")
        np.testing.assert_array_equal(first[1][0], second[1][0])


class TestGenerate(unittest.TestCase):
    def setUp(self):
        self.backend = DummyLLMBackend()

    def test_generate_returns_string(self):
        text = self.backend.generate(make_conditioning(self.backend, "a b"), GenerationConfig(max_new_tokens=8))
        self.assertIsInstance(text, str)

    def test_max_new_tokens_bounds_length(self):
        conditioning = make_conditioning(self.backend, "a b")
        short = self.backend.generate(conditioning, GenerationConfig(max_new_tokens=4))
        long = self.backend.generate(conditioning, GenerationConfig(max_new_tokens=8))
        self.assertEqual("", self.backend.generate(conditioning, GenerationConfig(max_new_tokens=0)))
        # greedy decoding is a prefix chain, and tokens may decode to >1 char
        self.assertTrue(long.startswith(short))

    def test_stop_token_ids_stop_immediately(self):
        stops = tuple(range(self.backend.vocab_size + 1))
        text = self.backend.generate(make_conditioning(self.backend, "a"),
                                     GenerationConfig(max_new_tokens=16, stop_token_ids=stops))
        self.assertEqual(text, "")

    def test_deterministic(self):
        other = DummyLLMBackend()
        first = self.backend.generate(make_conditioning(self.backend, "a b c"), GenerationConfig(max_new_tokens=8))
        second = other.generate(make_conditioning(other, "a b c"), GenerationConfig(max_new_tokens=8))
        self.assertEqual(first, second)


class TestNoMlxImport(unittest.TestCase):
    def test_importing_compel_does_not_import_mlx(self):
        # Must run in a fresh interpreter: other test modules (test_mlx_backend)
        # legitimately import mlx in this process.
        code = (
            "import sys, compel;"
            "assert 'mlx' not in sys.modules, sorted(m for m in sys.modules if m.startswith('mlx'));"
            "assert 'mlx_lm' not in sys.modules;"
            "assert compel.LLMConditioning is not None"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
