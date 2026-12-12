"""Unit & integration tests for CompelForLLM (CPU, DummyLLMBackend only)."""

import unittest

import numpy as np

from compel import (
    AlignmentStrategy,
    ChatTemplateConfig,
    CompelForLLM,
    FragmentWeightingMode,
    GenerationConfig,
    LLMConditioning,
    PadFillMode,
)
from llm_test_utils import CHATML_TEMPLATE, DummyLLMBackend


def plain_ids(backend, text):
    return [backend.bos_token_id] + backend.tokenize(text)


class TestPlainPrompt(unittest.TestCase):
    def setUp(self):
        self.backend = DummyLLMBackend()
        self.compel = CompelForLLM(self.backend)

    def test_bos_prepended_and_embeddings_exact(self):
        conditioning = self.compel.build_conditioning("a b c")
        self.assertEqual(list(conditioning.token_ids_per_branch[0]), plain_ids(self.backend, "a b c"))
        np.testing.assert_array_equal(conditioning.inputs_embeds, self.backend.embed_tokens(plain_ids(self.backend, "a b c")))
        self.assertEqual(conditioning.prompt, "a b c")

    def test_add_bos_token_false(self):
        compel = CompelForLLM(self.backend, add_bos_token=False)
        conditioning = compel.build_conditioning("a b c")
        self.assertEqual(list(conditioning.token_ids_per_branch[0]), self.backend.tokenize("a b c"))

    def test_empty_prompt_is_bos_only(self):
        conditioning = self.compel.build_conditioning("")
        self.assertEqual(list(conditioning.token_ids_per_branch[0]), [self.backend.bos_token_id])

    def test_returns_valid_conditioning(self):
        conditioning = self.compel.build_conditioning("a b")
        self.assertIsInstance(conditioning, LLMConditioning)
        self.assertEqual(conditioning.inputs_embeds.dtype, np.float32)
        self.assertTrue(conditioning.inputs_embeds.flags["C_CONTIGUOUS"])


class TestIdentityInvariant(unittest.TestCase):
    def setUp(self):
        self.backend = DummyLLMBackend()
        self.compel = CompelForLLM(self.backend)

    def test_weight_1_fragments_equal_plain_prompt(self):
        weighted = self.compel.build_conditioning("a (b)1.0 c")
        plain = self.compel.build_conditioning("a b c")
        self.assertEqual(weighted.token_ids_per_branch, plain.token_ids_per_branch)
        np.testing.assert_array_equal(weighted.inputs_embeds, plain.inputs_embeds)

    def test_token_ids_never_change_with_fragment_weights(self):
        conditioning = self.compel.build_conditioning("a (b)0.5 (c)2.0 gone")
        self.assertEqual(list(conditioning.token_ids_per_branch[0]), plain_ids(self.backend, "a b c gone"))

    def test_blend_weight_1_0_equals_branch_zero(self):
        blended = self.compel.build_conditioning('("a b c", "a b d").blend(1.0, 0.0)')
        single = self.compel.build_conditioning("a b c")
        np.testing.assert_array_equal(blended.inputs_embeds, single.inputs_embeds)

    def test_blend_weight_0_1_equals_branch_one(self):
        blended = self.compel.build_conditioning('("a b c", "a b d").blend(0.0, 1.0)')
        single = self.compel.build_conditioning("a b d")
        np.testing.assert_array_equal(blended.inputs_embeds, single.inputs_embeds)


class TestFragmentWeighting(unittest.TestCase):
    def setUp(self):
        self.backend = DummyLLMBackend()
        self.neutral = self.backend.embed_tokens([self.backend.space_token_id])[0]

    def row(self, compel, text, index):
        conditioning = compel.build_conditioning(text)
        return conditioning.inputs_embeds[index]

    def test_interpolate_neutral(self):
        compel = CompelForLLM(self.backend)
        base = self.row(CompelForLLM(self.backend, add_bos_token=False), "a b c", 0)  # row for 'a'
        for w in (0.0, 0.5, 1.5):
            with self.subTest(w=w):
                expected = (1.0 - w) * self.neutral + w * base
                np.testing.assert_allclose(self.row(compel, f"(a){w} b c", 1), expected, rtol=1e-5, atol=1e-6)

    def test_interpolate_w_zero_is_exactly_neutral(self):
        compel = CompelForLLM(self.backend)
        conditioning = compel.build_conditioning("b (a)0.0 c")
        rows = conditioning.inputs_embeds
        np.testing.assert_array_equal(rows[3], self.neutral)  # the 'a' token itself
        np.testing.assert_array_equal(rows[2], self.neutral)  # separator space belongs to the zero-weighted fragment

    def test_plus_minus_shorthands(self):
        compel = CompelForLLM(self.backend)
        plain = CompelForLLM(self.backend)
        for text, w in (("a+ b c", 1.1), ("a- b c", 0.9)):
            with self.subTest(text=text):
                base = plain.build_conditioning("a b c").inputs_embeds[1]
                expected = (1.0 - w) * self.neutral + w * base
                np.testing.assert_allclose(self.row(compel, text, 1), expected, rtol=1e-5, atol=1e-6)

    def test_scale_mode(self):
        compel = CompelForLLM(self.backend, fragment_weighting_mode=FragmentWeightingMode.SCALE)
        base = self.backend.embed_tokens(self.backend.tokenize("a b c"))[0]
        np.testing.assert_allclose(self.row(compel, "(a)0.5 b c", 1), 0.5 * base, rtol=1e-6)
        np.testing.assert_array_equal(self.row(compel, "(a)0.0 b c", 1), np.zeros_like(base))
        # BOS (index 0) is never scaled/interpolated
        np.testing.assert_array_equal(self.row(compel, "(a)0.0 b c", 0), self.backend.embed_tokens([self.backend.bos_token_id])[0])


class TestAlignment(unittest.TestCase):
    """Alignment for '("a b c", "a home").blend(1.0, 0.0)' style unequal blends.

    branch0 ids: [bos, a, ' ', b, ' ', c]      (len 6)
    branch1 ids: [bos, a, ' ', home]           (len 4)
    shared prefix [bos, a, ' '] (len 3), shared suffix none.
    """

    def setUp(self):
        self.backend = DummyLLMBackend()
        self.neutral = self.backend.embed_tokens([self.backend.space_token_id])[0]
        self.prompt0 = plain_ids(self.backend, "a b c")
        self.prompt1 = plain_ids(self.backend, "a home")
        self.embeds0 = self.backend.embed_tokens(self.prompt0)
        self.embeds1 = self.backend.embed_tokens(self.prompt1)

    def blended_branch1_aligned(self, strategy):
        compel = CompelForLLM(self.backend, alignment_strategy=strategy)
        conditioning = compel.build_conditioning('("a b c", "a home").blend(0.0, 1.0)')
        return conditioning.inputs_embeds

    def assert_padded(self, aligned, content_rows, pad_positions):
        np.testing.assert_array_equal(aligned, content_rows)
        for position in pad_positions:
            np.testing.assert_allclose(aligned[position], self.neutral)

    def test_shared_affix_left_right_aligns_final_tokens(self):
        aligned = self.blended_branch1_aligned(AlignmentStrategy.SHARED_AFFIX_LEFT)
        self.assertEqual(aligned.shape, (6, self.backend.hidden_size))
        expected = np.concatenate([
            self.embeds1[:3], np.tile(self.neutral, (2, 1)), self.embeds1[3:4]], axis=0)
        np.testing.assert_array_equal(aligned, expected)

    def test_shared_affix_right_left_aligns_middle(self):
        aligned = self.blended_branch1_aligned(AlignmentStrategy.SHARED_AFFIX_RIGHT)
        expected = np.concatenate([
            self.embeds1[:3], self.embeds1[3:4], np.tile(self.neutral, (2, 1))], axis=0)
        np.testing.assert_array_equal(aligned, expected)

    def test_longest_branch_w_1_is_bit_exact(self):
        compel = CompelForLLM(self.backend)
        # branch0 is the longest: with weights (1,0) its unpadded rows survive bit-for-bit
        conditioning = compel.build_conditioning('("a b c", "a home").blend(1.0, 0.0)')
        np.testing.assert_array_equal(conditioning.inputs_embeds, self.embeds0)

    def test_left_pad(self):
        aligned = self.blended_branch1_aligned(AlignmentStrategy.LEFT_PAD)
        expected = np.concatenate([np.tile(self.neutral, (2, 1)), self.embeds1], axis=0)
        np.testing.assert_array_equal(aligned, expected)

    def test_right_pad(self):
        aligned = self.blended_branch1_aligned(AlignmentStrategy.RIGHT_PAD)
        expected = np.concatenate([self.embeds1, np.tile(self.neutral, (2, 1))], axis=0)
        np.testing.assert_array_equal(aligned, expected)

    def test_disjoint_prompts_degrade_to_middle_padding(self):
        # disjoint middles ("a b c" vs "c d"): SHARED_AFFIX_* keeps only the
        # common BOS prefix, then pads the divergent span
        compel = CompelForLLM(self.backend, alignment_strategy=AlignmentStrategy.SHARED_AFFIX_LEFT)
        conditioning = compel.build_conditioning('("a b c", "c d").blend(0.0, 1.0)')
        expected = np.concatenate(
            [self.backend.embed_tokens([self.backend.bos_token_id]),
             np.tile(self.neutral, (2, 1)),
             self.backend.embed_tokens(self.backend.tokenize("c d"))], axis=0)
        np.testing.assert_array_equal(conditioning.inputs_embeds, expected)

        compel = CompelForLLM(self.backend, alignment_strategy=AlignmentStrategy.LEFT_PAD)
        conditioning = compel.build_conditioning('("a b c", "c d").blend(0.0, 1.0)')
        expected = np.concatenate([np.tile(self.neutral, (2, 1)),
                                   self.backend.embed_tokens(plain_ids(self.backend, "c d"))], axis=0)
        np.testing.assert_array_equal(conditioning.inputs_embeds, expected)

    def test_repetitive_prompts_suffix_never_overlaps_prefix(self):
        # "a a" vs "a a a": the common prefix consumes the shorter branch
        # entirely, so the clamped suffix length is 0 and alignment is well-defined
        compel = CompelForLLM(self.backend)
        conditioning = compel.build_conditioning('("a a", "a a a").blend(0.0, 1.0)')
        long = self.backend.embed_tokens(plain_ids(self.backend, "a a a"))
        self.assertEqual(conditioning.inputs_embeds.shape, long.shape)
        np.testing.assert_array_equal(conditioning.inputs_embeds, long)


class TestPadFillModes(unittest.TestCase):
    def setUp(self):
        self.backend = DummyLLMBackend()
        self.unequal = '("a b c", "a home").blend(0.0, 1.0)'

    def pad_rows(self, mode):
        compel = CompelForLLM(self.backend, pad_fill_mode=mode, alignment_strategy=AlignmentStrategy.LEFT_PAD)
        conditioning = compel.build_conditioning(self.unequal)
        return conditioning.inputs_embeds[:2]  # the two padded rows

    def test_space_default(self):
        expected = self.backend.embed_tokens([self.backend.space_token_id])[0]
        for row in self.pad_rows(PadFillMode.SPACE):
            np.testing.assert_array_equal(row, expected)

    def test_mean_embedding(self):
        for row in self.pad_rows(PadFillMode.MEAN_EMBEDDING):
            np.testing.assert_allclose(row, self.backend.get_mean_embedding(), rtol=1e-6)

    def test_pad_token(self):
        expected = self.backend.embed_tokens([self.backend.pad_token_id])[0]
        for row in self.pad_rows(PadFillMode.PAD_TOKEN):
            np.testing.assert_array_equal(row, expected)

    def test_zero(self):
        for row in self.pad_rows(PadFillMode.ZERO):
            np.testing.assert_array_equal(row, np.zeros(self.backend.hidden_size, dtype=np.float32))


class TestBlending(unittest.TestCase):
    def setUp(self):
        self.backend = DummyLLMBackend()
        self.compel = CompelForLLM(self.backend)
        self.embeds0 = self.backend.embed_tokens(plain_ids(self.backend, "a b c"))
        self.embeds1 = self.backend.embed_tokens(plain_ids(self.backend, "c b a"))

    def test_equal_length_weight_sweep(self):
        for w1 in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            w2 = 1.0 - w1
            with self.subTest(weights=(w1, w2)):
                conditioning = self.compel.build_conditioning(
                    f'("a b c", "c b a").blend({w1}, {w2})')
                expected = w1 * self.embeds0 + w2 * self.embeds1
                np.testing.assert_allclose(conditioning.inputs_embeds, expected, rtol=1e-5, atol=1e-6)
                self.assertEqual(conditioning.inputs_embeds.dtype, np.float32)
                self.assertEqual(len(conditioning.token_ids_per_branch), 2)

    def test_no_normalize_keeps_raw_weights(self):
        conditioning = self.compel.build_conditioning(
            '("a b c", "c b a").blend(2.0, 0.1, no_normalize)')
        expected = 2.0 * self.embeds0 + 0.1 * self.embeds1
        np.testing.assert_allclose(conditioning.inputs_embeds, expected, rtol=1e-5, atol=1e-6)

    def test_zero_sum_weights_raises(self):
        with self.assertRaises(ValueError):
            self.compel.build_conditioning('("a b c", "c b a").blend(0.0, 0.0)')

    def test_weighted_fragments_survive_inside_blend(self):
        # a weighted branch inside a blend behaves exactly as standalone
        blended = self.compel.build_conditioning('("a (b)0.5 c", "c b a").blend(1.0, 0.0)')
        single = self.compel.build_conditioning("a (b)0.5 c")
        np.testing.assert_array_equal(blended.inputs_embeds, single.inputs_embeds)


class TestChatTemplateMode(unittest.TestCase):
    def setUp(self):
        self.backend = DummyLLMBackend()
        self.compel = CompelForLLM(self.backend)
        from compel.llm.compel_for_llm import USER_PROMPT_SENTINEL
        self.sentinel = USER_PROMPT_SENTINEL

    def shell_ids(self, chat_config=None, add_generation_prompt=True):
        """Independently render the conversation shell and tokenize its halves."""
        chat_config = chat_config or ChatTemplateConfig()
        messages = []
        if chat_config.system_prompt is not None:
            messages.append({"role": "system", "content": chat_config.system_prompt})
        messages.extend(chat_config.history)
        messages.append({"role": "user", "content": self.sentinel})
        rendered = self.backend.render_chat_template(messages, add_generation_prompt=chat_config.add_generation_prompt and add_generation_prompt)
        prefix_str, suffix_str = rendered.split(self.sentinel, 1)
        return (self.backend.tokenize(prefix_str, add_special_tokens=False),
                self.backend.tokenize(suffix_str, add_special_tokens=False))

    def test_control_tokens_bit_exact_across_blend_sweep(self):
        prefix_ids, suffix_ids = self.shell_ids()
        for w1 in (0.1, 0.5, 0.9):
            with self.subTest(w1=w1):
                conditioning = self.compel.build_chat_conditioning(
                    f'("a b c", "a home").blend({w1}, {1.0 - w1})')
                np.testing.assert_array_equal(
                    conditioning.inputs_embeds[:len(prefix_ids)], self.backend.embed_tokens(prefix_ids))
                np.testing.assert_array_equal(
                    conditioning.inputs_embeds[-len(suffix_ids):], self.backend.embed_tokens(suffix_ids))

    def test_control_tokens_bit_exact_with_weighted_fragments(self):
        prefix_ids, suffix_ids = self.shell_ids()
        for prompt in ("a (b)0.0 c", "a+ (home)1.7", "b c"):
            with self.subTest(prompt=prompt):
                conditioning = self.compel.build_chat_conditioning(prompt)
                np.testing.assert_array_equal(
                    conditioning.inputs_embeds[:len(prefix_ids)], self.backend.embed_tokens(prefix_ids))
                np.testing.assert_array_equal(
                    conditioning.inputs_embeds[-len(suffix_ids):], self.backend.embed_tokens(suffix_ids))

    def test_system_prompt_and_history_verbatim(self):
        chat_config = ChatTemplateConfig(
            system_prompt="gone home",
            history=({"role": "user", "content": "a b"}, {"role": "assistant", "content": "c"}),
        )
        prefix_ids, suffix_ids = self.shell_ids(chat_config)
        conditioning = self.compel.build_chat_conditioning("a c", chat_config)
        self.assertEqual(conditioning.token_ids_per_branch[0],
                         tuple(prefix_ids) + tuple(self.backend.tokenize("a c")) + tuple(suffix_ids))
        # system/history words are present in the prefix ids
        self.assertIn(self.backend.tokens.index("gone</w>"), prefix_ids)
        self.assertIn(self.backend.tokens.index("home</w>"), prefix_ids)
        np.testing.assert_array_equal(
            conditioning.inputs_embeds[:len(prefix_ids)], self.backend.embed_tokens(prefix_ids))

    def test_no_double_bos_when_template_emits_bos(self):
        template = "<|bos|>" + CHATML_TEMPLATE
        backend = DummyLLMBackend(chat_template=template)
        compel = CompelForLLM(backend)
        conditioning = compel.build_chat_conditioning("a b")
        ids = list(conditioning.token_ids_per_branch[0])
        self.assertEqual(ids.count(backend.bos_token_id), 1)
        self.assertEqual(ids[0], backend.bos_token_id)

    def test_missing_chat_template_clear_error(self):
        backend = DummyLLMBackend(chat_template=None)
        compel = CompelForLLM(backend)
        with self.assertRaises(ValueError) as ctx:
            compel.build_chat_conditioning("a b")
        self.assertIn("raw completion mode", str(ctx.exception))

    def test_default_chat_template_delegates_build_conditioning(self):
        chat_config = ChatTemplateConfig(system_prompt="b")
        compel = CompelForLLM(self.backend, chat_template=chat_config)
        delegated = compel.build_conditioning("a c")
        explicit = CompelForLLM(self.backend).build_chat_conditioning("a c", chat_config)
        self.assertEqual(delegated.token_ids_per_branch, explicit.token_ids_per_branch)
        np.testing.assert_array_equal(delegated.inputs_embeds, explicit.inputs_embeds)

    def test_chat_generation_prompt_can_be_disabled(self):
        prefix_ids, suffix_ids = self.shell_ids(add_generation_prompt=False)
        self.assertEqual(suffix_ids[0], self.backend.tokens.index("<|im_end|>"))  # turn ends immediately, no generation prompt
        conditioning = self.compel.build_chat_conditioning(
            "a b", ChatTemplateConfig(add_generation_prompt=False))
        self.assertEqual(conditioning.token_ids_per_branch[0],
                         tuple(prefix_ids) + tuple(self.backend.tokenize("a b")) + tuple(suffix_ids))



class TestUnsupportedSyntax(unittest.TestCase):
    def setUp(self):
        self.backend = DummyLLMBackend()
        self.compel = CompelForLLM(self.backend)

    def test_and_conjunction_rejected(self):
        with self.assertRaises(NotImplementedError) as ctx:
            self.compel.build_conditioning('("a b", "c d").and()')
        self.assertIn(".and()", str(ctx.exception))

    def test_swap_rejected(self):
        with self.assertRaises(NotImplementedError) as ctx:
            self.compel.build_conditioning('a cat.swap(dog) b')
        self.assertIn(".swap()", str(ctx.exception))

    def test_lora_rejected(self):
        with self.assertRaises(NotImplementedError) as ctx:
            self.compel.build_conditioning('a b withLora(hairy, 0.5)')
        self.assertIn("LoRA", str(ctx.exception))


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.backend = DummyLLMBackend()
        self.compel = CompelForLLM(self.backend)

    def test_generate_from_blended_conditioning(self):
        conditioning = self.compel.build_conditioning('("a b c", "a home").blend(0.3, 0.7)')
        text = self.backend.generate(conditioning, GenerationConfig(max_new_tokens=6))
        self.assertIsInstance(text, str)

    def test_generate_from_weighted_prompt(self):
        conditioning = self.compel.build_conditioning("a (home)0.5")
        activations = self.backend.extract_activations([conditioning.prompt], [0, 2], "all")
        seq_len = len(self.backend.tokenize(conditioning.prompt))  # extract_activations tokenizes raw, no BOS
        self.assertEqual(activations[0][0].shape, (seq_len, self.backend.hidden_size))

    def test_default_neutral_is_space_embedding(self):
        compel = CompelForLLM(self.backend)
        np.testing.assert_array_equal(
            compel.get_neutral_embedding(),
            self.backend.embed_tokens([self.backend.space_token_id])[0],
        )


if __name__ == "__main__":
    unittest.main()
