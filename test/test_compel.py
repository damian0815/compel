import unittest
from unittest.mock import MagicMock
from typing import List, Optional

import torch

from compel import ReturnedEmbeddingsType, CompelForSD, CompelForSDXL, CompelForFlux, CompelForSana
from compel.conditioning_scheduler import StaticConditioningScheduler, ConditioningScheduler
try:
    from prompting_test_utils import DummyTokenizer, DummyTransformer, KNOWN_WORDS, KNOWN_WORDS_TOKEN_IDS
except ModuleNotFoundError:
    from test.prompting_test_utils import DummyTokenizer, DummyTransformer, KNOWN_WORDS, KNOWN_WORDS_TOKEN_IDS

from compel.compel import Compel


def make_dummy_compel():
    tokenizer = DummyTokenizer()
    text_encoder = DummyTransformer()
    return Compel(tokenizer=tokenizer, text_encoder=text_encoder)


def make_test_conditioning(text_encoder: DummyTransformer,
                           tokenizer: DummyTokenizer,
                           token_ids: List[int],
                           truncate: bool=True,
                           pad_mask_value: int=1,
                           use_penultimate_clip_layer: bool=False
                           ) -> torch.Tensor:
    remaining_tokens = token_ids.copy()
    conditioning = None
    chunk_length = tokenizer.model_max_length-2
    while True:
        pre_padding = [tokenizer.bos_token_id]
        chunk_token_ids = remaining_tokens[0:chunk_length]
        remaining_tokens = remaining_tokens[chunk_length:]
        pad_length = (tokenizer.model_max_length - len(chunk_token_ids) - 2)
        post_padding = [tokenizer.eos_token_id] + \
                       [tokenizer.pad_token_id] * pad_length
        chunk_mask_tensor = torch.tensor([1] + [1] * len(chunk_token_ids) + [1] + [pad_mask_value] * pad_length, device=text_encoder.device)
        chunk_token_ids_tensor = torch.tensor(pre_padding + chunk_token_ids + post_padding, device=text_encoder.device)

        assert chunk_token_ids_tensor.shape[0] == tokenizer.model_max_length
        text_encoder_output = text_encoder(input_ids=chunk_token_ids_tensor.unsqueeze(0),
                                         attention_mask=chunk_mask_tensor.unsqueeze(0)
                                         )
        if use_penultimate_clip_layer:
            penultimate_hidden_state = text_encoder_output.hidden_states[-2]
            this_conditioning = text_encoder.text_model.final_layer_norm(penultimate_hidden_state)
        else:
            this_conditioning = text_encoder_output.last_hidden_state
        # handle batch input
        conditioning = (
            this_conditioning
            if conditioning is None
            else torch.cat([conditioning, this_conditioning], dim=1)
        )
        if truncate or len(remaining_tokens) == 0:
            break

    return conditioning


class CompelTestCase(unittest.TestCase):


    def test_basic_prompt(self):
        tokenizer = DummyTokenizer()
        text_encoder = DummyTransformer()
        compel = Compel(tokenizer=tokenizer, text_encoder=text_encoder)

        # test "a b c" makes it to the Conditioning intact for t=0, t=0.5, t=1
        prompt = " ".join(KNOWN_WORDS[:3])
        conditioning = compel(prompt)
        expected_conditioning = make_test_conditioning(text_encoder, tokenizer, KNOWN_WORDS_TOKEN_IDS[:3])
        self.assertTrue(torch.allclose(expected_conditioning,
                                       conditioning,
                                       atol=1e-6))

    def test_basic_prompt_multi_text_encoder(self):
        tokenizer_1 = DummyTokenizer()
        text_encoder_1 = DummyTransformer()

        tokenizer_2 = DummyTokenizer()
        text_encoder_2 = DummyTransformer()

        compel = Compel(tokenizer=[tokenizer_1, tokenizer_2], text_encoder=[text_encoder_1, text_encoder_2],
                        returned_embeddings_type = ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
                        requires_pooled=[False, True])

        prompt = " ".join(KNOWN_WORDS[:3])
        output, pooled = compel(prompt)

        assert output.shape == (1, 77, 2 * 768)
        assert pooled.shape == (1, 768)


    def test_basic_negative_prompt(self):
        tokenizer = DummyTokenizer()
        text_encoder = DummyTransformer()
        compel = Compel(tokenizer=tokenizer, text_encoder=text_encoder)

        # positive "a b c" negative "c b a" makes it to the Conditioning intact for t=0, t=0.5, t=1
        positive_prompt = " ".join(KNOWN_WORDS[:3])
        negative_prompt = " ".join(reversed(KNOWN_WORDS[:3]))
        conditioning_scheduler = compel.make_conditioning_scheduler(positive_prompt, negative_prompt)
        expected_positive_conditioning = make_test_conditioning(text_encoder, tokenizer, KNOWN_WORDS_TOKEN_IDS[:3])
        expected_negative_conditioning = make_test_conditioning(text_encoder, tokenizer, list(reversed(KNOWN_WORDS_TOKEN_IDS[:3]))
        )
        self.assert_constant_scheduling_matches_expected(conditioning_scheduler,
                                                         expected_positive_conditioning,
                                                         expected_negative_conditioning)

    def test_use_penultimate_layer(self):
        tokenizer = DummyTokenizer()
        text_encoder = DummyTransformer()
        compel = Compel(tokenizer=tokenizer, text_encoder=text_encoder,
                        returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NORMALIZED)

        # test "a b c" makes it to the Conditioning intact for t=0, t=0.5, t=1
        prompt = " ".join(KNOWN_WORDS[:3])
        conditioning = compel(prompt)
        expected_conditioning = make_test_conditioning(text_encoder, tokenizer,
                                                       KNOWN_WORDS_TOKEN_IDS[:3],
                                                       use_penultimate_clip_layer=True)
        self.assertTrue(torch.allclose(expected_conditioning,
                                       conditioning,
                                       atol=1e-6))
        expected_conditioning_no_penultimate = make_test_conditioning(text_encoder, tokenizer,
                                                       KNOWN_WORDS_TOKEN_IDS[:3],
                                                       use_penultimate_clip_layer=False)
        self.assertFalse(torch.allclose(expected_conditioning_no_penultimate,
                                       conditioning,
                                       atol=1e-6))

    def test_too_long_prompt_truncate(self):
        tokenizer = DummyTokenizer()
        text_encoder = DummyTransformer()
        compel = Compel(tokenizer=tokenizer, text_encoder=text_encoder)

        positive_prompt = " ".join(KNOWN_WORDS[:3] * 40)
        conditioning_scheduler = compel.make_conditioning_scheduler(positive_prompt)
        expected_positive_conditioning = make_test_conditioning(text_encoder, tokenizer, KNOWN_WORDS_TOKEN_IDS[:3] * 40)
        expected_negative_conditioning = make_test_conditioning(text_encoder, tokenizer, [])
        self.assert_constant_scheduling_matches_expected(conditioning_scheduler,
                                                         expected_positive_conditioning,
                                                         expected_negative_conditioning)


    def test_too_long_prompt_notruncate(self):
        tokenizer = DummyTokenizer(model_max_length=10)
        text_encoder = DummyTransformer(text_model_max_length=10)
        compel = Compel(tokenizer=tokenizer, text_encoder=text_encoder, truncate_long_prompts=False)

        positive_prompt = " ".join(KNOWN_WORDS[:3] * 4)
        conditioning_scheduler = compel.make_conditioning_scheduler(positive_prompt)
        expected_positive_conditioning = make_test_conditioning(text_encoder,
                                                                tokenizer,
                                                                KNOWN_WORDS_TOKEN_IDS[:3] * 4,
                                                                truncate=False)
        expected_negative_conditioning = make_test_conditioning(text_encoder,
                                                                tokenizer, [],
                                                                truncate=False)
        [expected_positive_conditioning, expected_negative_conditioning] = compel.pad_conditioning_tensors_to_same_length(
            [expected_positive_conditioning, expected_negative_conditioning])

        self.assert_constant_scheduling_matches_expected(conditioning_scheduler,
                                                         expected_positive_conditioning,
                                                         expected_negative_conditioning)


    def test_pad_conditioning_tensors_to_same_length(self):
        tokenizer = DummyTokenizer(model_max_length=5)
        text_encoder = DummyTransformer(text_model_max_length=5, embedding_length=7)
        compel = Compel(tokenizer=tokenizer, text_encoder=text_encoder, truncate_long_prompts=False)

        embeds_a = torch.randn([1, tokenizer.model_max_length*2, text_encoder.embedding_length])
        embeds_b = torch.randn([1, tokenizer.model_max_length, text_encoder.embedding_length])
        [padded_embeds_a, padded_embeds_b] = compel.pad_conditioning_tensors_to_same_length([embeds_a, embeds_b])
        self.assertEqual(padded_embeds_a.shape, padded_embeds_b.shape)

        embeds_a = torch.randn([1, tokenizer.model_max_length, text_encoder.embedding_length])
        embeds_b = torch.randn([1, tokenizer.model_max_length*2, text_encoder.embedding_length])
        [padded_embeds_a, padded_embeds_b] = compel.pad_conditioning_tensors_to_same_length([embeds_a, embeds_b])
        self.assertEqual(padded_embeds_a.shape, padded_embeds_b.shape)

        embeds_a = torch.randn([tokenizer.model_max_length, text_encoder.embedding_length])
        embeds_b = torch.randn([tokenizer.model_max_length*2, text_encoder.embedding_length])
        [padded_embeds_a, padded_embeds_b] = compel.pad_conditioning_tensors_to_same_length([embeds_a, embeds_b])
        self.assertEqual(padded_embeds_a.shape, padded_embeds_b.shape)

        embeds_a = torch.randn([1, tokenizer.model_max_length, text_encoder.embedding_length])
        embeds_b = torch.randn([2, tokenizer.model_max_length+1, text_encoder.embedding_length])
        with self.assertRaises(ValueError):
            _ = compel.pad_conditioning_tensors_to_same_length([embeds_a, embeds_b])

        # test shape mismatch
        embeds_a = torch.randn([1, tokenizer.model_max_length, text_encoder.embedding_length+1])
        embeds_b = torch.randn([1, tokenizer.model_max_length+1, text_encoder.embedding_length])
        with self.assertRaises(ValueError):
            _ = compel.pad_conditioning_tensors_to_same_length([embeds_a, embeds_b])

        embeds_a = torch.randn([1, tokenizer.model_max_length, text_encoder.embedding_length])
        embeds_b = torch.randn([tokenizer.model_max_length+1, text_encoder.embedding_length])
        with self.assertRaises(ValueError):
            _ = compel.pad_conditioning_tensors_to_same_length([embeds_a, embeds_b])

        embeds_a = torch.randn([1, tokenizer.model_max_length, text_encoder.embedding_length])
        embeds_b = torch.randn([tokenizer.model_max_length, text_encoder.embedding_length+1])
        with self.assertRaises(ValueError):
            _ = compel.pad_conditioning_tensors_to_same_length([embeds_a, embeds_b])

        embeds_a = torch.randn([1, tokenizer.model_max_length, text_encoder.embedding_length])
        embeds_b = torch.randn([text_encoder.embedding_length])
        with self.assertRaises(ValueError):
            _ = compel.pad_conditioning_tensors_to_same_length([embeds_a, embeds_b])

        embeds_a = torch.randn([1, tokenizer.model_max_length, text_encoder.embedding_length])
        embeds_b = torch.randn([1, tokenizer.model_max_length, text_encoder.embedding_length, 1, 1])
        with self.assertRaises(ValueError):
            _ = compel.pad_conditioning_tensors_to_same_length([embeds_a, embeds_b])


    def test_device(self):
        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = DummyTokenizer()
        text_encoder = DummyTransformer(device=device)
        compel = Compel(tokenizer=tokenizer, text_encoder=text_encoder)

        # test "a b c" makes it to the Conditioning intact for t=0, t=0.5, t=1
        prompt = " ".join(KNOWN_WORDS[:3])
        conditioning_scheduler = compel.make_conditioning_scheduler(prompt)
        expected_positive_conditioning = make_test_conditioning(text_encoder, tokenizer, KNOWN_WORDS_TOKEN_IDS[:3])
        expected_negative_conditioning = make_test_conditioning(text_encoder, tokenizer, [])
        self.assert_constant_scheduling_matches_expected(conditioning_scheduler,
                                                         expected_positive_conditioning,
                                                         expected_negative_conditioning)


    def assert_constant_scheduling_matches_expected(self,
                                                    conditioning_scheduler: ConditioningScheduler,
                                                    expected_positive_conditioning: torch.Tensor,
                                                    expected_negative_conditioning: torch.Tensor):
        self.assertIs(StaticConditioningScheduler, type(conditioning_scheduler))

        conditioning_at_start = conditioning_scheduler.get_conditioning_for_step_pct(0)
        self.assertTrue(torch.allclose(expected_positive_conditioning,
                                       conditioning_at_start.positive_conditioning,
                                       atol=1e-6))
        self.assertTrue(torch.allclose(expected_negative_conditioning,
                                       conditioning_at_start.negative_conditioning,
                                       atol=1e-6))

        conditioning_at_mid = conditioning_scheduler.get_conditioning_for_step_pct(0.5)
        self.assertTrue(torch.allclose(expected_positive_conditioning,
                                       conditioning_at_mid.positive_conditioning,
                                       atol=1e-6))
        self.assertTrue(torch.allclose(expected_negative_conditioning,
                                       conditioning_at_mid.negative_conditioning,
                                       atol=1e-6))

        conditioning_at_end = conditioning_scheduler.get_conditioning_for_step_pct(1.0)
        self.assertTrue(torch.allclose(expected_positive_conditioning,
                                       conditioning_at_end.positive_conditioning,
                                       atol=1e-6))
        self.assertTrue(torch.allclose(expected_negative_conditioning,
                                       conditioning_at_end.negative_conditioning,
                                       atol=1e-6))

    def test_long_and_short_call(self):
        max_length = 5
        tokenizer = DummyTokenizer(model_max_length=max_length)
        text_encoder = DummyTransformer(text_model_max_length=max_length)
        compel = Compel(tokenizer=tokenizer, text_encoder=text_encoder, truncate_long_prompts=False)

        prompts = ["a b c", "a b c a b c a b"]
        embeds = compel(prompts)
        # 3*max_length is caused by the need to have eos/bos markers at start and end of each encoded part
        self.assertTrue(embeds.shape == (2, 3*max_length, 768))

    def test_concat_for_and(self):
        max_length = 5
        tokenizer = DummyTokenizer(model_max_length=max_length)
        text_encoder = DummyTransformer(text_model_max_length=max_length)
        compel = Compel(tokenizer=tokenizer, text_encoder=text_encoder, truncate_long_prompts=False)

        embeds_separate = compel(['a b c', 'b a'])
        embeds_concat = compel('("a b c", "b a").and()')
        self.assertTrue(torch.allclose(embeds_concat, torch.reshape(embeds_separate, [1, 10, 768])))

        embeds_separate = torch.concat([compel('a b c a b c a b c'), compel('b a')], dim=1)
        embeds_concat = compel('("a b c a b c a b c", "b a").and()')
        self.assertTrue(torch.allclose(embeds_concat, embeds_separate))


        compel = Compel(tokenizer=tokenizer, text_encoder=text_encoder, truncate_long_prompts=True)

        embeds_separate = compel(['a b c', 'b a'])
        embeds_concat = compel('("a b c", "b a").and()')
        self.assertTrue(torch.allclose(embeds_concat, torch.reshape(embeds_separate, [1, 10, 768])))

        embeds_separate = torch.concat([compel('a b c a b c a b c'), compel('b a')], dim=1)
        embeds_concat = compel('("a b c a b c a b c", "b a").and()')
        self.assertTrue(torch.allclose(embeds_concat, embeds_separate))

    def test_blend_prompt(self):
        tokenizer = DummyTokenizer()
        text_encoder = DummyTransformer()
        compel = Compel(tokenizer=tokenizer, text_encoder=text_encoder)

        prompt = '("a b", "b c").blend(0.5, 0.5)'
        conditioning = compel(prompt)
        self.assertEqual(conditioning.shape, (1, tokenizer.model_max_length, text_encoder.embedding_length))

    def test_cross_attention_control_swap_prompt(self):
        tokenizer = DummyTokenizer()
        text_encoder = DummyTransformer()
        compel = Compel(tokenizer=tokenizer, text_encoder=text_encoder)

        prompt = "a b.swap(c)"
        conjunction = compel.parse_prompt_string(prompt)
        flattened_prompt = conjunction.prompts[0]
        self.assertTrue(flattened_prompt.wants_cross_attention_control)

        cac_args = compel._get_conditioning_for_cross_attention_control(flattened_prompt)
        self.assertEqual(cac_args.original_conditioning.shape,
                         (1, tokenizer.model_max_length, text_encoder.embedding_length))
        self.assertEqual(cac_args.edited_conditioning.shape,
                         (1, tokenizer.model_max_length, text_encoder.embedding_length))

        conditioning = compel(prompt)
        self.assertEqual(conditioning.shape, (1, tokenizer.model_max_length, text_encoder.embedding_length))

    def test_end_to_end_split(self):

        max_length = 5
        tokenizer = DummyTokenizer(model_max_length=max_length)
        text_encoder = DummyTransformer(text_model_max_length=max_length)
        compel = Compel(tokenizer=tokenizer, text_encoder=text_encoder, truncate_long_prompts=False)
        text = "a b gone</w> a b .</w> gone</w> home</w> a .</w>"
        # should not raise any exceptions
        _ = compel(text)

    def test_sdxl_wrapper(self):
        from compel.convenience_wrappers import CompelForSDXL
        max_length = 5
        pipeline = MagicMock()
        pipeline.tokenizer = DummyTokenizer(model_max_length=max_length)
        pipeline.tokenizer_2 = DummyTokenizer(model_max_length=max_length)
        pipeline.text_encoder = DummyTransformer(text_model_max_length=max_length, embedding_length=1280)
        pipeline.text_encoder_2 = DummyTransformer(text_model_max_length=max_length, embedding_length=768)
        compel = CompelForSDXL(pipeline)

        prompt_short = "a b c"
        prompt_long = "a b c a b c a b"
        conditioning = compel(prompt_short, style_prompt=prompt_long)
        self.assertIsNotNone(conditioning.embeds)
        self.assertIsNotNone(conditioning.pooled_embeds)
        self.assertIsNone(conditioning.negative_embeds)
        self.assertIsNone(conditioning.negative_pooled_embeds)
        self.assertEqual(conditioning.embeds.shape[0], conditioning.pooled_embeds.shape[0])
        self.assertEqual(conditioning.embeds.shape, (1, 15, 2048))
        self.assertEqual(conditioning.pooled_embeds.shape, (1, 768))

        conditioning = compel(prompt_long, style_prompt=prompt_short)
        self.assertIsNotNone(conditioning.embeds)
        self.assertIsNotNone(conditioning.pooled_embeds)
        self.assertIsNone(conditioning.negative_embeds)
        self.assertIsNone(conditioning.negative_pooled_embeds)
        self.assertEqual(conditioning.embeds.shape[0], conditioning.pooled_embeds.shape[0])
        self.assertEqual(conditioning.embeds.shape, (1, 15, 2048))
        self.assertEqual(conditioning.pooled_embeds.shape, (1, 768))

        conditioning = compel(prompt_long, style_prompt=prompt_short, negative_prompt=prompt_short, negative_style_prompt=prompt_long)
        self.assertIsNotNone(conditioning.embeds)
        self.assertIsNotNone(conditioning.pooled_embeds)
        self.assertIsNotNone(conditioning.negative_embeds)
        self.assertIsNotNone(conditioning.negative_pooled_embeds)
        self.assertEqual(conditioning.embeds.shape[0], conditioning.pooled_embeds.shape[0])
        self.assertEqual(conditioning.embeds.shape, (1, 15, 2048))
        self.assertEqual(conditioning.pooled_embeds.shape, (1, 768))
        self.assertEqual((1, 15, 2048), conditioning.negative_embeds.shape, )
        self.assertEqual((1, 768), conditioning.negative_pooled_embeds.shape, )

        conditioning = compel(prompt_short, style_prompt=prompt_short, negative_prompt=prompt_long, negative_style_prompt=prompt_long)
        self.assertIsNotNone(conditioning.embeds)
        self.assertIsNotNone(conditioning.pooled_embeds)
        self.assertIsNotNone(conditioning.negative_embeds)
        self.assertIsNotNone(conditioning.negative_pooled_embeds)
        self.assertEqual(conditioning.embeds.shape[0], conditioning.pooled_embeds.shape[0])
        self.assertEqual(conditioning.embeds.shape, (1, 15, 2048))
        self.assertEqual(conditioning.pooled_embeds.shape, (1, 768))
        self.assertEqual(conditioning.negative_embeds.shape, (1, 15, 2048))
        self.assertEqual(conditioning.negative_pooled_embeds.shape, (1, 768))

        conditioning = compel(prompt_short, style_prompt=prompt_short, negative_prompt=prompt_short, negative_style_prompt=prompt_long)
        self.assertIsNotNone(conditioning.embeds)
        self.assertIsNotNone(conditioning.pooled_embeds)
        self.assertIsNotNone(conditioning.negative_embeds)
        self.assertIsNotNone(conditioning.negative_pooled_embeds)
        self.assertEqual(conditioning.embeds.shape[0], conditioning.pooled_embeds.shape[0])
        self.assertEqual(conditioning.embeds.shape, (1, 15, 2048))
        self.assertEqual(conditioning.pooled_embeds.shape, (1, 768))
        self.assertEqual(conditioning.negative_embeds.shape, (1, 15, 2048))
        self.assertEqual(conditioning.negative_pooled_embeds.shape, (1, 768))

        conditioning = compel([prompt_short, prompt_long],
                              style_prompt=[prompt_short, prompt_long],
                              negative_prompt=prompt_short, negative_style_prompt=prompt_long)
        self.assertIsNotNone(conditioning.embeds)
        self.assertIsNotNone(conditioning.pooled_embeds)
        self.assertIsNotNone(conditioning.negative_embeds)
        self.assertIsNotNone(conditioning.negative_pooled_embeds)
        self.assertEqual(conditioning.embeds.shape[0], conditioning.pooled_embeds.shape[0])
        self.assertEqual(conditioning.embeds.shape, (2, 15, 2048))
        self.assertEqual(conditioning.pooled_embeds.shape, (2, 768))
        self.assertEqual(conditioning.negative_embeds.shape, (2, 15, 2048))
        self.assertEqual(conditioning.negative_pooled_embeds.shape, (2, 768))

    def test_tokenization_sd(self):
        max_length = 5
        tokenizer = DummyTokenizer(model_max_length=max_length)
        text_encoder = DummyTransformer(text_model_max_length=max_length)
        pipeline = MagicMock()
        pipeline.tokenizer = tokenizer
        pipeline.text_encoder = text_encoder
        compel = CompelForSD(pipeline)

        prompt = "a b c"
        conditioning = compel(prompt)
        self.assertEqual(1, len(conditioning.tokenization_info))
        self.assertTrue('main_positive' in conditioning.tokenization_info)
        self.assertTrue('main_negative' not in conditioning.tokenization_info)
        self.assertEqual(1, len(conditioning.tokenization_info['main_positive']))
        self.assertEqual(conditioning.tokenization_info['main_positive'][0].shape, (1, 5))

        negative_prompt = "a"
        conditioning = compel(prompt, negative_prompt=negative_prompt)
        self.assertEqual(2, len(conditioning.tokenization_info))
        self.assertTrue('main_positive' in conditioning.tokenization_info)
        self.assertTrue('main_negative' in conditioning.tokenization_info)
        self.assertEqual(1, len(conditioning.tokenization_info['main_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['main_negative']))
        self.assertEqual(conditioning.tokenization_info['main_positive'][0].shape, (1, 5))
        self.assertEqual(conditioning.tokenization_info['main_negative'][0].shape, (1, 5)) # automatically padded to full length + same length as positive

        prompt = "a b c a b c a"
        conditioning = compel(prompt, negative_prompt=negative_prompt)
        self.assertEqual(2, len(conditioning.tokenization_info))
        self.assertTrue('main_positive' in conditioning.tokenization_info)
        self.assertTrue('main_negative' in conditioning.tokenization_info)
        self.assertEqual(1, len(conditioning.tokenization_info['main_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['main_negative']))
        self.assertEqual((1, 15), conditioning.tokenization_info['main_positive'][0].shape)
        self.assertEqual((1, 5), conditioning.tokenization_info['main_negative'][0].shape)

    def test_tokenization_sdxl(self):
        max_length = 5
        tokenizer = DummyTokenizer(model_max_length=max_length)
        text_encoder = DummyTransformer(text_model_max_length=max_length)
        pipeline = MagicMock()
        pipeline.tokenizer = tokenizer
        pipeline.tokenizer_2 = tokenizer
        pipeline.text_encoder = text_encoder
        pipeline.text_encoder_2 = text_encoder
        compel = CompelForSDXL(pipeline)

        prompt = "a b c"
        conditioning = compel(prompt)
        self.assertEqual(2, len(conditioning.tokenization_info))
        self.assertTrue('main_positive' in conditioning.tokenization_info)
        self.assertTrue('style_positive' in conditioning.tokenization_info)
        self.assertTrue('main_negative' not in conditioning.tokenization_info)
        self.assertTrue('style_negative' not in conditioning.tokenization_info)
        self.assertEqual(1, len(conditioning.tokenization_info['main_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['style_positive']))
        self.assertEqual(conditioning.tokenization_info['main_positive'][0].shape, (1, 5))
        self.assertEqual(conditioning.tokenization_info['style_positive'][0].shape, (1, 5))

        negative_prompt = "a"
        conditioning = compel(prompt, negative_prompt=negative_prompt)
        self.assertEqual(4, len(conditioning.tokenization_info))
        self.assertTrue('main_positive' in conditioning.tokenization_info)
        self.assertTrue('style_positive' in conditioning.tokenization_info)
        self.assertTrue('main_negative' in conditioning.tokenization_info)
        self.assertTrue('style_negative' in conditioning.tokenization_info)
        self.assertEqual(1, len(conditioning.tokenization_info['main_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['style_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['main_negative']))
        self.assertEqual(1, len(conditioning.tokenization_info['style_negative']))
        self.assertEqual(conditioning.tokenization_info['main_positive'][0].shape, (1, 5))
        self.assertEqual(conditioning.tokenization_info['main_negative'][0].shape, (1, 5))
        self.assertEqual(conditioning.tokenization_info['style_positive'][0].shape, (1, 5))
        self.assertEqual(conditioning.tokenization_info['style_negative'][0].shape, (1, 5))

        style_prompt = "c"
        conditioning = compel(prompt, negative_prompt=negative_prompt, style_prompt=style_prompt)
        self.assertEqual(4, len(conditioning.tokenization_info))
        self.assertTrue('main_positive' in conditioning.tokenization_info)
        self.assertTrue('style_positive' in conditioning.tokenization_info)
        self.assertTrue('main_negative' in conditioning.tokenization_info)
        self.assertTrue('style_negative' in conditioning.tokenization_info)
        self.assertEqual(1, len(conditioning.tokenization_info['main_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['style_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['main_negative']))
        self.assertEqual(1, len(conditioning.tokenization_info['style_negative']))
        self.assertEqual(conditioning.tokenization_info['main_positive'][0].shape, (1, 5))
        self.assertEqual(conditioning.tokenization_info['main_negative'][0].shape, (1, 5))
        self.assertEqual(conditioning.tokenization_info['style_positive'][0].shape, (1, 5))
        self.assertEqual(conditioning.tokenization_info['style_negative'][0].shape, (1, 5))

        prompt = "a b c a b c a"
        #negative_style_prompt = "c b a c"
        style_prompt = "c"
        conditioning = compel(prompt, negative_prompt=negative_prompt, style_prompt=style_prompt)
        self.assertEqual(4, len(conditioning.tokenization_info))
        self.assertTrue('main_positive' in conditioning.tokenization_info)
        self.assertTrue('style_positive' in conditioning.tokenization_info)
        self.assertTrue('main_negative' in conditioning.tokenization_info)
        self.assertTrue('style_negative' in conditioning.tokenization_info)
        self.assertEqual(1, len(conditioning.tokenization_info['main_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['style_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['main_negative']))
        self.assertEqual(1, len(conditioning.tokenization_info['style_negative']))
        self.assertEqual((1, 15), conditioning.tokenization_info['main_positive'][0].shape)
        self.assertEqual((1, 5), conditioning.tokenization_info['main_negative'][0].shape)
        self.assertEqual((1, 5), conditioning.tokenization_info['style_positive'][0].shape)
        self.assertEqual((1, 5), conditioning.tokenization_info['style_negative'][0].shape)

        prompt = "a b c a b c a"
        negative_style_prompt = "c b a c"
        style_prompt = "c"
        conditioning = compel(prompt, negative_prompt=negative_prompt, style_prompt=style_prompt)
        self.assertEqual(4, len(conditioning.tokenization_info))
        self.assertTrue('main_positive' in conditioning.tokenization_info)
        self.assertTrue('style_positive' in conditioning.tokenization_info)
        self.assertTrue('main_negative' in conditioning.tokenization_info)
        self.assertTrue('style_negative' in conditioning.tokenization_info)
        self.assertEqual(1, len(conditioning.tokenization_info['main_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['style_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['main_negative']))
        self.assertEqual(1, len(conditioning.tokenization_info['style_negative']))
        self.assertEqual((1, 15), conditioning.tokenization_info['main_positive'][0].shape)
        self.assertEqual((1, 5), conditioning.tokenization_info['main_negative'][0].shape)
        self.assertEqual((1, 5), conditioning.tokenization_info['style_positive'][0].shape)
        self.assertEqual((1, 5), conditioning.tokenization_info['style_negative'][0].shape)

    def test_tokenization_flux(self):
        max_length = 5
        tokenizer = DummyTokenizer(model_max_length=max_length)
        text_encoder = DummyTransformer(text_model_max_length=max_length)
        pipeline = MagicMock()
        pipeline.tokenizer = tokenizer
        pipeline.tokenizer_2 = tokenizer
        pipeline.text_encoder = text_encoder
        pipeline.text_encoder_2 = text_encoder
        compel = CompelForFlux(pipeline)

        prompt = "a b c"
        conditioning = compel(prompt)
        self.assertEqual(2, len(conditioning.tokenization_info))
        self.assertTrue('main_positive' in conditioning.tokenization_info)
        self.assertTrue('style_positive' in conditioning.tokenization_info)
        self.assertTrue('main_negative' not in conditioning.tokenization_info)
        self.assertTrue('style_negative' not in conditioning.tokenization_info)
        self.assertEqual(1, len(conditioning.tokenization_info['main_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['style_positive']))
        self.assertEqual((1, 5), conditioning.tokenization_info['main_positive'][0].shape)
        self.assertEqual((1, 5), conditioning.tokenization_info['style_positive'][0].shape)

        negative_prompt = "a"
        conditioning = compel(prompt, negative_prompt=negative_prompt)
        self.assertEqual(4, len(conditioning.tokenization_info))
        self.assertTrue('main_positive' in conditioning.tokenization_info)
        self.assertTrue('style_positive' in conditioning.tokenization_info)
        self.assertTrue('main_negative' in conditioning.tokenization_info)
        self.assertTrue('style_negative' in conditioning.tokenization_info)
        self.assertEqual(1, len(conditioning.tokenization_info['main_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['style_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['main_negative']))
        self.assertEqual(1, len(conditioning.tokenization_info['style_negative']))
        self.assertEqual((1, 5), conditioning.tokenization_info['main_positive'][0].shape)
        self.assertEqual((1, 5), conditioning.tokenization_info['main_negative'][0].shape)
        self.assertEqual((1, 5), conditioning.tokenization_info['style_positive'][0].shape)
        self.assertEqual((1, 5), conditioning.tokenization_info['style_negative'][0].shape)

        style_prompt = "c"
        conditioning = compel(prompt, negative_prompt=negative_prompt, style_prompt=style_prompt)
        self.assertEqual(4, len(conditioning.tokenization_info))
        self.assertTrue('main_positive' in conditioning.tokenization_info)
        self.assertTrue('style_positive' in conditioning.tokenization_info)
        self.assertTrue('main_negative' in conditioning.tokenization_info)
        self.assertTrue('style_negative' in conditioning.tokenization_info)
        self.assertEqual(1, len(conditioning.tokenization_info['main_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['style_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['main_negative']))
        self.assertEqual(1, len(conditioning.tokenization_info['style_negative']))
        self.assertEqual((1, 5), conditioning.tokenization_info['main_positive'][0].shape)
        self.assertEqual((1, 5), conditioning.tokenization_info['main_negative'][0].shape)
        self.assertEqual((1, 5), conditioning.tokenization_info['style_positive'][0].shape)
        self.assertEqual((1, 5), conditioning.tokenization_info['style_negative'][0].shape)

        prompt = "a b c a b c a"
        negative_style_prompt = "c b a c"
        style_prompt = "c"
        conditioning = compel(prompt, negative_prompt=negative_prompt, style_prompt=style_prompt, negative_style_prompt=negative_style_prompt)
        self.assertEqual(4, len(conditioning.tokenization_info))
        self.assertTrue('main_positive' in conditioning.tokenization_info)
        self.assertTrue('style_positive' in conditioning.tokenization_info)
        self.assertTrue('main_negative' in conditioning.tokenization_info)
        self.assertTrue('style_negative' in conditioning.tokenization_info)
        self.assertEqual(1, len(conditioning.tokenization_info['main_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['style_positive']))
        self.assertEqual(1, len(conditioning.tokenization_info['main_negative']))
        self.assertEqual(1, len(conditioning.tokenization_info['style_negative']))
        self.assertEqual((1, 5), conditioning.tokenization_info['main_positive'][0].shape)
        self.assertEqual((1, 5), conditioning.tokenization_info['main_negative'][0].shape)
        self.assertEqual((1, 5), conditioning.tokenization_info['style_positive'][0].shape)
        self.assertEqual((1, 5), conditioning.tokenization_info['style_negative'][0].shape)


    def test_convenience_blend(self):
        max_length = 5
        tokenizer = DummyTokenizer(model_max_length=max_length)
        text_encoder = DummyTransformer(text_model_max_length=max_length)
        pipeline = MagicMock()
        pipeline.tokenizer = tokenizer
        pipeline.text_encoder = text_encoder
        compel = CompelForSana(pipeline, max_sequence_length=max_length)

        pos_prompt = '("a b c", "b c d").blend()'
        neg_prompt = ''
        conditioning = compel([pos_prompt, neg_prompt])
        assert conditioning

    def test_downweight_whitespace_only_fragment_end_to_end(self):
        """Regression test for issue #105 / PR #136: whitespace-only downweighted fragments produce empty token ranges."""
        class WhitespaceStrippingDummyTokenizer(DummyTokenizer):
            def __call__(self, fragments, **kwargs):
                return super().__call__([f.strip() for f in fragments], **kwargs)

        with torch.random.fork_rng():
            torch.manual_seed(0)
            tokenizer = WhitespaceStrippingDummyTokenizer(model_max_length=8)
            text_encoder = DummyTransformer(text_model_max_length=8, embedding_length=4)
            for truncate in (True, False):
                compel = Compel(tokenizer=tokenizer, text_encoder=text_encoder, truncate_long_prompts=truncate)
                expected = compel("(a)1.25 (b)0.5 c")
                for prompt in ('(" ")0.5 (a)1.25 (b)0.5 c', '(a)1.25 (" ")0.0 (b)0.5 c', '(a)1.25 (b)0.5 c (" ")0.25'):
                    with self.subTest(truncate=truncate, prompt=prompt):
                        actual = compel(prompt)
                        torch.testing.assert_close(actual, expected)



if __name__ == '__main__':
    unittest.main()
