from dataclasses import dataclass
from typing import Union, List, Optional, Any, Callable, Tuple

import torch
from diffusers import FluxPipeline, Lumina2Pipeline, SanaPipeline, StableDiffusionXLPipeline, StableDiffusionPipeline, \
    ZImagePipeline
from transformers import Qwen2Tokenizer, Qwen2TokenizerFast

import compel.embeddings_provider
from compel import Compel, ReturnedEmbeddingsType, BaseTextualInversionManager
from compel.prompt_parser import Blend, Conjunction, FlattenedPrompt, Fragment


@dataclass(frozen=True)
class LabelledConditioning:
    embeds: Union[torch.Tensor, List[torch.Tensor]]
    pooled_embeds: Union[torch.Tensor, None] = None
    negative_embeds: Union[torch.Tensor, List[torch.Tensor], None] = None
    negative_pooled_embeds: Union[torch.Tensor, None] = None
    attention_mask: Union[torch.Tensor, None] = None
    negative_attention_mask: Union[torch.Tensor, None] = None
    tokenization_info: dict[str, Any] = None


class CompelForSD:
    def __init__(self, pipe: StableDiffusionPipeline, textual_inversion_manager: Optional[BaseTextualInversionManager]=None, device: Optional[str]=None):
        self.compel = Compel(tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder,
                             textual_inversion_manager=textual_inversion_manager,
                             truncate_long_prompts=False, device=device)

    def disable_no_weights_bypass(self):
        self.compel.disable_no_weights_bypass()

    def __call__(self, prompt: Union[str, List[str]], negative_prompt: Union[None, str, List[str]] = None):
        if type(prompt) is str:
            prompt = [prompt]
        if type(negative_prompt) is str:
            negative_prompt = [negative_prompt]
        input, negative_start_index = _make_compel_input_with_optional_negative(prompt, negative_prompt)
        embeds, tokens = self.compel(input, return_tokenization=True)
        embeds, negative_embeds = _split_embeds_and_pad_negative(embeds, negative_start_index)
        tokenization_info = _build_tokenization_info(tokens, negative_start_index, prefix='main_')
        return LabelledConditioning(embeds=embeds,
                                    pooled_embeds=None,
                                    negative_embeds=negative_embeds,
                                    negative_pooled_embeds=None,
                                    tokenization_info=tokenization_info
                                    )


class CompelForFlux:
    def __init__(self, pipe: FluxPipeline, textual_inversion_manager: Optional[BaseTextualInversionManager]=None, device: Optional[str]=None):
        self.compel_1 = Compel(tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder,
                               returned_embeddings_type=ReturnedEmbeddingsType.POOLED,
                               textual_inversion_manager=textual_inversion_manager,
                               truncate_long_prompts=True, device=device)
        self.compel_2 = Compel(tokenizer=pipe.tokenizer_2, text_encoder=pipe.text_encoder_2,
                               truncate_long_prompts=True, device=device)

    def disable_no_weights_bypass(self):
        self.compel_1.disable_no_weights_bypass()
        self.compel_2.disable_no_weights_bypass()

    def __call__(self,
                 main_prompt: Union[str, List[str]], style_prompt: Union[None, str, List[str]] = None,
                 negative_prompt: Union[None, str, List[str]] = None, negative_style_prompt: Union[None, str, List[str]] = None):
        if type(main_prompt) is str:
            main_prompt = [main_prompt]
        if type(negative_prompt) is str:
            negative_prompt = [negative_prompt]
        if style_prompt is None:
            style_prompt = main_prompt
        elif type(style_prompt) is str:
            style_prompt = [style_prompt]
        if negative_style_prompt is None:
            negative_style_prompt = negative_prompt
        elif type(negative_style_prompt) is str:
            negative_style_prompt = [negative_style_prompt]
        main_input, negative_main_start_index = _make_compel_input_with_optional_negative(main_prompt, negative_prompt)
        style_input, negative_style_start_index = _make_compel_input_with_optional_negative(style_prompt, negative_style_prompt)
        pooled_embeds, style_tokens = self.compel_1(style_input, return_tokenization=True)
        embeds, main_tokens = self.compel_2(main_input, return_tokenization=True)

        embeds, negative_embeds = _split_embeds_and_pad_negative(embeds, negative_main_start_index)
        pooled_embeds, negative_pooled_embeds = _split_embeds_and_pad_negative(pooled_embeds, negative_style_start_index)

        tokenization_info = _build_tokenization_info(main_tokens, negative_main_start_index, prefix='main_')
        tokenization_info.update(_build_tokenization_info(style_tokens, negative_style_start_index, prefix='style_'))

        return LabelledConditioning(embeds=embeds,
                                    pooled_embeds=pooled_embeds,
                                    negative_embeds=negative_embeds,
                                    negative_pooled_embeds=negative_pooled_embeds,
                                    tokenization_info=tokenization_info,
                                    )


class CompelForSDXL:
    def __init__(self, pipe: StableDiffusionXLPipeline, textual_inversion_manager: Optional[BaseTextualInversionManager]=None, device: Optional[str]=None):
        self.compel_1 = Compel(tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder,
                               returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
                               textual_inversion_manager=textual_inversion_manager,
                               truncate_long_prompts=False, device=device,
                               )
        self.compel_2 = Compel(tokenizer=pipe.tokenizer_2, text_encoder=pipe.text_encoder_2,
                               returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
                               textual_inversion_manager=textual_inversion_manager,
                               truncate_long_prompts=False,
                               requires_pooled=True, device=device,
                               )

    def disable_no_weights_bypass(self):
        self.compel_1.disable_no_weights_bypass()
        self.compel_2.disable_no_weights_bypass()

    def __call__(self,
                 main_prompt: Union[str, List[str]], style_prompt: Union[None, str, List[str]] = None,
                 negative_prompt: Union[None, str, List[str]] = None, negative_style_prompt: Union[None, str, List[str]] = None):
        if type(main_prompt) is str:
            main_prompt = [main_prompt]
        if type(negative_prompt) is str:
            negative_prompt = [negative_prompt]
        if type(style_prompt) is str:
            style_prompt = [style_prompt]
        if type(negative_style_prompt) is str:
            negative_style_prompt = [negative_style_prompt]

        if style_prompt is None:
            style_prompt = main_prompt
        if negative_style_prompt is None:
            negative_style_prompt = negative_prompt

        if len(style_prompt) != len(main_prompt):
            if len(style_prompt) == 1:
                style_prompt = style_prompt * len(main_prompt)
            else:
                raise ValueError("when using style prompts, you must pass either 1 or the same number of style prompts as main prompts")

        main_input, negative_main_start_index = _make_compel_input_with_optional_negative(main_prompt, negative_prompt)
        style_input, negative_style_start_index = _make_compel_input_with_optional_negative(style_prompt, negative_style_prompt)

        embeds_left, main_tokens = self.compel_1(main_input, return_tokenization=True)
        embeds_right, style_tokens, pooled_embeds = self.compel_2(style_input, return_tokenization=True)

        # cat together along the embedding dimension

        # 1. pad to the same length on dim 1 (tokens) to compensate for potentially different tokenization length in cases where the
        # style prompt is longer/shorter than the base prompt
        if embeds_left.shape[1] > embeds_right.shape[1]:
            padding, _ = self.compel_2([""])
            num_repeats = (embeds_left.shape[1]-embeds_right.shape[1]) // padding.shape[1]
            padding = padding.repeat(embeds_right.shape[0], num_repeats, 1)
            embeds_right = torch.cat([embeds_right, padding], dim=1)
        elif embeds_right.shape[1] > embeds_left.shape[1]:
            padding = self.compel_1([""])
            num_repeats = (embeds_right.shape[1]-embeds_left.shape[1]) // padding.shape[1]
            padding = padding.repeat(embeds_left.shape[0], num_repeats, 1)
            embeds_left = torch.cat([embeds_left, padding], dim=1)

        # 2. now cat along the embedding dimension
        embeds = torch.cat([embeds_left, embeds_right], dim=-1)

        # 3. duplicate negatives if needed to match the number of positives
        embeds, negative_embeds = _split_embeds_and_pad_negative(embeds, negative_main_start_index)
        pooled_embeds, negative_pooled_embeds = _split_embeds_and_pad_negative(pooled_embeds, negative_style_start_index)

        tokenization_info = _build_tokenization_info(main_tokens, negative_main_start_index, prefix='main_')
        tokenization_info.update(_build_tokenization_info(style_tokens, negative_style_start_index, prefix='style_'))

        return LabelledConditioning(embeds=embeds,
                                    pooled_embeds=pooled_embeds,
                                    negative_embeds=negative_embeds,
                                    negative_pooled_embeds=negative_pooled_embeds,
                                    tokenization_info=tokenization_info,
                                    )


class CompelForSana:
    def __init__(self, pipe: SanaPipeline, textual_inversion_manager: Optional[BaseTextualInversionManager]=None, device: Optional[str]=None,
                 max_sequence_length=300):
        self.compel = Compel(tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder,
                             returned_embeddings_type=ReturnedEmbeddingsType.LAST_HIDDEN_STATES_NORMALIZED,
                             textual_inversion_manager=textual_inversion_manager,
                             truncate_long_prompts=True,
                             padding_attention_mask_value=0,
                             model_max_length=max_sequence_length,
                             device=device,
                             suppress_eos=True
                             )

    def disable_no_weights_bypass(self):
        self.compel.disable_no_weights_bypass()

    def __call__(self, prompt: Union[str, List[str]], negative_prompt: Union[None, str, List[str]] = None):
        if type(prompt) is str:
            prompt = [prompt]
        if type(negative_prompt) is str:
            negative_prompt = [negative_prompt]
        prompt = [p.lower().strip() for p in prompt]
        if negative_prompt is not None:
            negative_prompt = [p.lower().strip() for p in negative_prompt]
        input, negative_start_index = _make_compel_input_with_optional_negative(prompt, negative_prompt)
        embeds, tokenizations = self.compel(input, return_tokenization=True)
        provider = self.compel.conditioning_provider
        attention_masks = _build_attention_masks(tokenizations, embeds.shape[1],
                                                 provider.tokenizer.pad_token_id, provider.max_token_count)
        embeds, negative_embeds = _split_embeds_and_pad_negative(embeds, negative_start_index)
        attention_masks, negative_attention_masks = _split_embeds_and_pad_negative(attention_masks, negative_start_index)
        tokenization_info = _build_tokenization_info(tokenizations, negative_start_index, prefix='main_')
        return LabelledConditioning(embeds=embeds, attention_mask=attention_masks,
                                    negative_embeds=negative_embeds,
                                    negative_attention_mask=negative_attention_masks,
                                    tokenization_info=tokenization_info)


DEFAULT_LUMINA2_SYSTEM_PROMPT = "You are an assistant designed to generate superior images with the superior degree of image-text alignment based on textual prompts or user prompts."


class CompelForLumina2:
    def __init__(self, pipe: Lumina2Pipeline, textual_inversion_manager: Optional[BaseTextualInversionManager]=None, device: Optional[str]=None,
                 system_prompt: Optional[str]=None, max_sequence_length=256):
        self.system_prompt = (system_prompt if system_prompt is not None
                              else DEFAULT_LUMINA2_SYSTEM_PROMPT)
        self.compel = Compel(tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder,
                             returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
                             textual_inversion_manager=textual_inversion_manager,
                             truncate_long_prompts=True,
                             padding_attention_mask_value=0,
                             model_max_length=max_sequence_length,
                             device=device,
                             )

    def disable_no_weights_bypass(self):
        self.compel.disable_no_weights_bypass()

    def __call__(self, prompt: Union[str, List[str]], negative_prompt: Union[None, str, List[str]] = None):
        if type(prompt) is str:
            prompt = [prompt]
        if type(negative_prompt) is str:
            negative_prompt = [negative_prompt]
        prompt = [self.system_prompt + " <Prompt Start> " + p for p in prompt]
        if negative_prompt is not None:
            negative_prompt = [self.system_prompt + " <Prompt Start> " + p for p in negative_prompt]
        input, negative_start_index = _make_compel_input_with_optional_negative(prompt, negative_prompt)
        embeds, tokenizations = self.compel(input, return_tokenization=True)
        provider = self.compel.conditioning_provider
        attention_masks = _build_attention_masks(tokenizations, embeds.shape[1],
                                                 provider.tokenizer.pad_token_id, provider.max_token_count)
        embeds, negative_embeds = _split_embeds_and_pad_negative(embeds, negative_start_index)
        attention_masks, negative_attention_masks = _split_embeds_and_pad_negative(attention_masks, negative_start_index)
        tokenization_info = _build_tokenization_info(tokenizations, negative_start_index, prefix='main_')
        return LabelledConditioning(embeds=embeds, attention_mask=attention_masks,
                                    negative_embeds=negative_embeds,
                                    negative_attention_mask=negative_attention_masks,
                                    tokenization_info=tokenization_info)


_CHAT_TEMPLATE_SENTINEL = "__COMPEL_USER_PROMPT_SENTINEL__"


class CompelForZImage:
    def __init__(self, pipe: ZImagePipeline, textual_inversion_manager: Optional[BaseTextualInversionManager] = None,
                 device: Optional[str] = None, max_sequence_length: int = 512, enable_thinking: bool = True):
        self.enable_thinking = enable_thinking
        self.compel = Compel(tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder,
                             returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
                             textual_inversion_manager=textual_inversion_manager,
                             truncate_long_prompts=True,
                             padding_attention_mask_value=0,
                             model_max_length=max_sequence_length,
                             device=device,
                             suppress_eos=True,
                             )

    def disable_no_weights_bypass(self):
        self.compel.disable_no_weights_bypass()

    @torch.no_grad()
    def __call__(self, prompt: Union[str, List[str]], negative_prompt: Union[None, str, List[str]] = None):
        if type(prompt) is str:
            prompt = [prompt]
        if type(negative_prompt) is str:
            negative_prompt = [negative_prompt]
        all_prompts, negative_start_index = _make_compel_input_with_optional_negative(prompt, negative_prompt)

        provider = self.compel.conditioning_provider
        prefix, suffix = _split_zimage_chat_template(provider.tokenizer, self.enable_thinking)
        prepend_space = isinstance(provider.tokenizer, (Qwen2Tokenizer, Qwen2TokenizerFast))
        pad_token_id = provider.tokenizer.pad_token_id

        trimmed_embeds: List[torch.Tensor] = []
        tokenizations = []
        for p in all_prompts:
            conjunction = self.compel.parse_prompt_string(p)
            conjunction = _wrap_conjunction_with_affixes(conjunction, prefix, suffix, prepend_space)
            cond, tokens, _ = self.compel.build_conditioning_tensor_for_conjunction(conjunction, return_tokenization=True)
            if pad_token_id is not None:
                mask = (tokens[0] != pad_token_id).to(cond.device)
                trimmed_embeds.append(cond[0][mask])
            else:
                trimmed_embeds.append(cond[0])
            tokenizations.append(tokens)

        embeds, negative_embeds = _split_embed_list_and_pad_negative(trimmed_embeds, negative_start_index)
        tokenization_info = _build_tokenization_info(tokenizations, negative_start_index, prefix='main_')
        return LabelledConditioning(embeds=embeds,
                                    negative_embeds=negative_embeds,
                                    tokenization_info=tokenization_info)


def _split_zimage_chat_template(tokenizer, enable_thinking: bool) -> Tuple[str, str]:
    if not (hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None)):
        return "", ""
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": _CHAT_TEMPLATE_SENTINEL}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    if rendered.count(_CHAT_TEMPLATE_SENTINEL) != 1:
        raise ValueError(
            f"chat template must preserve the user prompt sentinel exactly once; "
            f"found {rendered.count(_CHAT_TEMPLATE_SENTINEL)} occurrences"
        )
    prefix, suffix = rendered.split(_CHAT_TEMPLATE_SENTINEL, 1)
    return prefix, suffix


def _wrap_flattened_prompt_with_affixes(prompt: FlattenedPrompt, prefix: str, suffix: str,
                                        prepend_space_on_continuation: bool) -> FlattenedPrompt:
    children = []
    if prefix:
        children.append(Fragment(prefix, 1.0))
    for idx, child in enumerate(prompt.children):
        if (prepend_space_on_continuation and idx > 0 and isinstance(child, Fragment)
                and child.text and child.text[0] not in " \t\n.,;:!?)]}"):
            children.append(Fragment(" " + child.text, child.weight))
        else:
            children.append(child)
    if suffix:
        children.append(Fragment(suffix, 1.0))
    return FlattenedPrompt(children)


def _wrap_conjunction_with_affixes(conjunction: Conjunction, prefix: str, suffix: str,
                                   prepend_space_on_continuation: bool) -> Conjunction:
    wrapped_prompts = []
    for p in conjunction.prompts:
        if isinstance(p, FlattenedPrompt):
            wrapped_prompts.append(
                _wrap_flattened_prompt_with_affixes(p, prefix, suffix, prepend_space_on_continuation)
            )
        elif isinstance(p, Blend):
            wrapped_branches = [
                _wrap_flattened_prompt_with_affixes(branch, prefix, suffix, prepend_space_on_continuation)
                for branch in p.prompts
            ]
            wrapped_prompts.append(Blend(wrapped_branches, p.weights, normalize_weights=p.normalize_weights))
        else:
            wrapped_prompts.append(p)
    wrapped = Conjunction(wrapped_prompts, weights=conjunction.weights, lora_weights=conjunction.lora_weights)
    wrapped.type = conjunction.type
    return wrapped


def _split_embed_list_and_pad_negative(
        embeds_list: List[torch.Tensor], negative_start_index: Optional[int]
) -> Tuple[List[torch.Tensor], Optional[List[torch.Tensor]]]:
    if negative_start_index is None:
        return embeds_list, None
    positive_embeds = embeds_list[:negative_start_index]
    negative_embeds = embeds_list[negative_start_index:]
    if len(negative_embeds) == 1 and len(positive_embeds) > 1:
        negative_embeds = negative_embeds * len(positive_embeds)
    elif len(negative_embeds) != len(positive_embeds):
        raise RuntimeError("something went wrong, unexpected number of negative embeddings")
    return positive_embeds, negative_embeds


def _build_attention_masks(tokenizations, embeds_seq_len, pad_token_id, max_token_count):
    masks = []
    for tokens_batch in tokenizations:
        mask = (tokens_batch != pad_token_id).long()
        # pad with 0s in max_token_count-sized blocks to mirror
        # Compel._pad_conditioning_tensors_to_same_length (only ever triggered
        # for non-truncated prompts / .blend() / .and() conjunctions)
        while mask.shape[1] < embeds_seq_len:
            zeros = torch.zeros(1, max_token_count, device=mask.device, dtype=mask.dtype)
            mask = torch.cat([mask, zeros], dim=1)
        masks.append(mask)
    return torch.cat(masks, dim=0)


def _make_compel_input_with_optional_negative(positive_prompt: list[str], negative_prompt: Union[None, list[str]]):
    if negative_prompt is None:
        return positive_prompt, None

    if len(negative_prompt) != 1 and len(negative_prompt) != len(positive_prompt):
        raise ValueError("when using negative prompts, you must pass either 1 or the same number of negative prompts as positive prompts")

    main_input = positive_prompt + negative_prompt
    negative_main_start_index = len(positive_prompt)
    return main_input, negative_main_start_index

def _build_tokenization_info(tokens: torch.Tensor, negative_start_index: Optional[int], prefix: str=''):
    tokenization_info = {}
    tokenization_info[f'{prefix}positive'] = tokens[0:negative_start_index]
    if negative_start_index is not None:
        tokenization_info[f'{prefix}negative'] = tokens[negative_start_index:]
    return tokenization_info

def _split_embeds_and_pad_negative(combined_embeds: torch.Tensor, negative_start_index: Optional[int]):
    """
    split combined embeddings into positive and negative parts, duplicating negatives if needed.
    """
    def _duplicate_negative_conditioning_if_required(embeds: torch.Tensor, negative_start_index: Optional[int]):
        if negative_start_index is None:
            return embeds
        elif embeds.shape[0] - negative_start_index == 1:
            # need to repeat negatives
            num_dim0_repeats = negative_start_index
            num_repeats = [num_dim0_repeats] + [1] * (len(embeds.shape) - 1)
            embeds = torch.cat([embeds[0:negative_start_index], embeds[negative_start_index:].repeat(num_repeats)])
            return embeds
        elif embeds.shape[0] != negative_start_index * 2:
            raise RuntimeError("something went wrong, unexpected number of negative embeddings")
        return embeds

    combined_embeds = _duplicate_negative_conditioning_if_required(combined_embeds, negative_start_index)
    if negative_start_index is None:
        embeds = combined_embeds
        negative_embeds = None
    else:
        embeds = combined_embeds[0:negative_start_index]
        negative_embeds = combined_embeds[negative_start_index:]
    return embeds, negative_embeds
