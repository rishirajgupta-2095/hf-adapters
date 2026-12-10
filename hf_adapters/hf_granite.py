# Copyright 2025 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
HuggingFace Transformers adapter for Granite 3.3 models on Spyre.

Usage::

    from hf_adapters import AutoSpyreModelForCausalLM
    from transformers import AutoTokenizer

    model = AutoSpyreModelForCausalLM.from_pretrained(
        "/path/to/granite-3.3-8b-instruct")
    tokenizer = AutoTokenizer.from_pretrained("/path/to/granite-3.3-8b-instruct")
    encoded = tokenizer(["Hello!"], return_tensors="pt")
    outputs = model.generate(**encoded, max_new_tokens=32)
"""

import os
import types

import torch

from hf_adapters.fp8_kv import fp8_qk_attention, prefill_chunk_size
from hf_adapters.fp8_linear import swap_linears_to_fp8
from hf_adapters.hf_common import (
    _SDPA_MAX_SEQUENCE_TILE_SIZE,
    embed_text_tokens,
    get_backbone,
    prepare_lm_head_for_spyre,
    prepare_rope_and_heads,
    prepare_standard_gqa_blocks,
    run_lm_head,
    text_config,
)


def _run_backbone_forward(
    model,
    input_ids,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
):
    """Granite 3.3 backbone: embedding * multiplier, blocks, norm."""
    h = embed_text_tokens(model, input_ids)

    selected_freqs = model._spyre_rope(h, position_ids)

    for i, compiled_block in enumerate(model._spyre_compiled_blocks):
        h, key_caches[i], value_caches[i] = compiled_block(
            h,
            selected_freqs,
            attn_mask,
            key_caches[i],
            value_caches[i],
            cache_index,
        )

    h = model._spyre_compiled_norm(h)
    return h


def _run_forward(
    model,
    input_ids,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
):
    """Granite 3.3 causal-LM forward: backbone + head / scaling."""
    h = _run_backbone_forward(
        model,
        input_ids,
        position_ids,
        attn_mask,
        key_caches,
        value_caches,
        cache_index,
    )
    return run_lm_head(model, h)


def _fp16_rmsnorm_forward(self, h):
    """RMSNorm with the variance reduction kept in fp16 on Spyre."""
    if h.device.type != "spyre":
        return type(self).forward(self, h)
    variance = (h * h).mean(-1, keepdim=True)
    return self.weight * (h * torch.rsqrt(variance + self.variance_epsilon))


def prepare_for_spyre(model):
    """Apply Spyre adaptations to Granite 3.3 model in-place."""
    backbone = get_backbone(model)
    # FP8 checkpoints only; runs before the blocks are built so they close over
    # FP8Linear.
    n_fp8, n_excluded = swap_linears_to_fp8(model)
    if n_fp8 or n_excluded:
        print(f"FP8: {n_fp8} module(s) -> FP8Linear, {n_excluded} -> fp16 nn.Linear")
    if n_fp8:
        # TODO: stock RMSNorm's fp32->fp16 cast leaves torch-spyre no feasible
        # layout for the FP8 scaled_mm that consumes it; keep the norms feeding
        # FP8Linear in fp16 until that is fixed.
        for layer in backbone.layers:
            for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                norm.forward = types.MethodType(_fp16_rmsnorm_forward, norm)
        # Opt-in: E4M3 KV cache with Q·Kᵀ on the FP8 engine (hf_adapters.fp8_kv).
        # Needs torch.ops.spyre.scaled_bmm (torch-spyre#5158), and replaces the
        # fused SDPA with explicit attention.
        if os.environ.get("FP8_KV_CACHE") == "1":
            model._spyre_fp8_kv_cache = True
            print("FP8: E4M3 KV cache, Q·Kᵀ in FP8 (FP8_KV_CACHE=1)")
    prepare_rope_and_heads(model)
    logits_scaling = text_config(model.config).logits_scaling
    prepare_lm_head_for_spyre(
        model, logits_processor=lambda logits: logits / logits_scaling
    )
    model._spyre_compiled_blocks = prepare_standard_gqa_blocks(backbone.layers, True)
    model._spyre_compiled_norm = torch.compile(backbone.norm, dynamic=False)
    if os.environ.get("FP8_QK_ATTN") == "1" and not getattr(
        model, "_spyre_fp8_kv_cache", False
    ):
        # Opt-in: Q·Kᵀ in FP8 on the ordinary fp16 KV cache; nothing stored in
        # FP8. FP8_KV_CACHE=1 takes precedence (it has its own FP8 attention).
        for layer in backbone.layers:
            layer.self_attn._fp8_attention = fp8_qk_attention
        print("FP8: Q·Kᵀ in FP8 on the fp16 KV cache (FP8_QK_ATTN=1)")
    # Chunked prefill for every path. The FP8 KV cache has no [B, n_kv, :L, Dh]
    # slice, so its allocator asks generate() for whole caches instead
    # (``_spyre_prefill_full_cache``); its static scales keep chunks consistent.
    chunk = _SDPA_MAX_SEQUENCE_TILE_SIZE
    if getattr(model, "_spyre_fp8_kv_cache", False):
        # $FP8_KV_PREFILL_CHUNK overrides it. One sequence needs no smaller
        # chunk for long prompts (prefill works on groups of K blocks); see
        # fp8_kv.prefill_chunk_size for when it still does.
        chunk = prefill_chunk_size(chunk)
        print(f"FP8: prefill chunk {chunk} with the FP8 KV cache")
    model._spyre_prefill_chunk_size = chunk
