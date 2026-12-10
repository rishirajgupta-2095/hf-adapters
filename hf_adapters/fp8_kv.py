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

"""FP8 (E4M3) KV cache with ``Q · Kᵀ`` on the FP8 engine and ``A · V`` in DL16.

Scheme (all scales static, see "Scales" below)::

    Q   x / q_scale, clamp(+-448), spyre.qfp8ch                         -> QFP8CH
    K   quantize_weight_fp8_with_scale(x, k_scale), stored E4M3          -> QFP8WT
    V   quantize_fp8_with_scale(x, v_scale), stored E4M3                 -> QFP8CH
    Q · Kᵀ   spyre.scaled_bmm, 4D, reads the K cache as is  (torch-spyre#5158)
    A · V    dequantize V, then an fp16 matmul

Q and K take the matmul roles ``FP8Linear`` gives its activation and weight:
Q is ``mat1`` (QFP8CH), K is ``mat2`` (QFP8WT).

Cache layouts (not paged: every sequence owns ``NB = max_cache_len / 64``
consecutive blocks)::

    K   [B*NB, n_kv, Dh, 64]   Kᵀ blocks, QFP8WT; block ``b*NB + j`` holds
                               positions ``64j .. 64j+63`` of sequence ``b``
    V   [B*M, n_kv, Dh]        one row per position, QFP8CH; row ``b*M + p``

A QFP8WT stick spans 2 rows of ``Dh`` x 64 positions, so a single position
cannot be written on its own: the scatter would restickify, which torch-spyre
cannot emit for FP8. K is therefore only ever written as whole blocks, with
``index_copy_`` on dim 0. Decode keeps the current block's K in an fp16
staging buffer ``[64, B, n_kv, Dh]`` per layer, adds the new token to it, and
re-quantizes and rewrites the whole block each step; with the scale frozen,
the bytes of earlier positions come out the same. Prefill always ends on a
block boundary (it is padded to 64), so decode starts each block at slot 0.
Slots past the current token keep stale K from the previous block; they are
finite and masked, so they never contribute.

The K cache is allocated by quantizing zeros on device, so the tensor itself
carries the QFP8WT layout and a later graph reads it correctly. A host
allocation copied to the device gets the STANDARD layout, which reads back
wrong in the next graph.

Scales: static, one per layer for each of Q, K and V, as in vLLM and
spyre-inference. They come from the checkpoint (``q_scale`` / ``k_scale`` /
``v_scale`` on the attention module) when it ships them, else 1.0; the FP8
Granite checkpoints ship none (``kv_cache_scheme: null``), so all three are 1.0
there. The clamp to +-448 is explicit (built into the quantize ops for K and V,
written out for Q). A static scale is what makes chunked prefill and the decode
block rewrite exact: every chunk and every rewrite quantizes with the same
scale, so positions written earlier keep their bytes. Q is quantized with
one-input ops only (a multiply by a constant, clamp, ``qfp8ch``): a two-input op
on RoPE's output fails layout propagation at L == 1 (see ``_quantize_q``).

GQA: ``scaled_bmm`` needs matching batch dims, and Granite has 32 query heads
against 8 KV heads. Instead of repeating K and V four times over (FMS's
``repeat_interleave``), the 4 query heads that share a KV head are folded into
the row dim: ``[B, 32, L, Dh] -> [B, 8, 4L, Dh]``. Exact, because those heads
all multiply the same K, and a single reshape since the heads are KV-major. The
folded Q is then repeated over the ``NB`` blocks so one ``scaled_bmm`` scores
every block, and softmax runs over all ``M`` positions at once. With one
sequence (B == 1), decode, and prefill once a chunk's scores outgrow one group,
instead take Q·Kᵀ, the softmax and A·V a group of blocks at a time, reading
the caches through slices, and combine the groups with an online softmax
(``_decode_in_groups``, ``_prefill_in_groups``).

Nothing here is imported by ``hf_common`` at module load: ``hf_common`` must
not import from its own package. ``attach_fp8_kv`` hands these functions to the
attention modules instead.
"""

from __future__ import annotations

import functools
import logging
import os

import torch

from .fp8_linear import FP8_DTYPE, FP8_MAX

logger = logging.getLogger(__name__)

KV_BLOCK = 64  # positions per K block: the N extent of one QFP8WT stick
DEFAULT_SCALE = 1.0  # static Q/K/V scale when the checkpoint ships none
PREFILL_CHUNK_ENV = "FP8_KV_PREFILL_CHUNK"
DECODE_GROUP_ENV = "FP8_KV_DECODE_GROUP"
PREFILL_GROUP_ENV = "FP8_KV_PREFILL_GROUP"
# Debugging: which caches split decode reads per group (see _sliced_reads).
DECODE_SLICE_ENV = "FP8_KV_DECODE_SLICE"
# Override for the measured K slice offset factor (see k_slice_factor).
K_SLICE_FACTOR_ENV = "FP8_KV_K_SLICE_FACTOR"
# Decode works on groups of K blocks whose score tensor stays this size or
# smaller (see decode_group_blocks): 1 MiB, under the 1,625,344 B per-core LX
# budget torch-spyre plans against.
DECODE_GROUP_SCORE_BYTES = 1 << 20
# Prefill works on groups of K blocks whose score tensor stays this size or
# smaller (see prefill_group_blocks): half of the 256 MiB per-core span
# torch-spyre allows one tensor.
PREFILL_GROUP_SCORE_BYTES = 128 << 20
SCALE_DTYPE = torch.float16  # dequantize_fp8_with_scale requires an fp16 scale
STAGING_DTYPE = torch.float16  # FP8Linear outputs fp16

# Finite stand-in for ``-inf`` in the additive mask. Explicit softmax cannot
# consume an all-``-inf`` row, which block-padded prefill produces for
# left-padding queries (``F.scaled_dot_product_attention`` handled that
# internally). exp() of this underflows to exactly 0 in fp16, so real rows are
# unaffected; a fully masked row gets uniform weights and a finite output that
# is never read.
MASK_FLOOR = -1.0e4


def prefill_chunk_size(default: int) -> int:
    """Prefill chunk size with the FP8 KV cache: ``$FP8_KV_PREFILL_CHUNK`` or ``default``.

    With one sequence (B == 1), prefill attention works on groups of K blocks
    (``_prefill_in_groups``), so the chunk does not depend on the cache length.

    Otherwise (B > 1, or a torch-spyre that cannot slice the K cache; see
    ``k_slice_factor``) each chunk scores its queries against every K block in
    one ``scaled_bmm``, and the score tensor ``[NB, n_kv, g * chunk, 64]`` grows
    with cache length times chunk size. Spyre caps one tensor's per-core span at
    256 MB, which Granite 3.3 8B (n_kv 8, g 4, fp16 scores) exceeds at chunk 512
    from an 8K prompt on (136 blocks: 272 MB). There a smaller chunk keeps it
    under the limit:

        prompt   K blocks   largest chunk that fits
        4K        72        512
        8K       136        256
        16K      264        128
        32K      520         64

    Decode is not affected: its scores are [NB, n_kv, g, 64]. The chunk must be
    a positive multiple of the 64-position K block.
    """
    raw = os.environ.get(PREFILL_CHUNK_ENV)
    if raw is None or raw.strip() == "":
        return default
    try:
        chunk = int(raw)
    except ValueError:
        raise ValueError(f"{PREFILL_CHUNK_ENV}={raw!r} is not an integer") from None
    if chunk <= 0 or chunk % KV_BLOCK:
        raise ValueError(
            f"{PREFILL_CHUNK_ENV}={chunk} must be a positive multiple of {KV_BLOCK}"
        )
    return chunk


def decode_group_blocks(n_kv: int, g: int) -> int:
    """K blocks per decode group: ``$FP8_KV_DECODE_GROUP``, else what keeps one
    group's scores ``[G, n_kv, g, 64]`` (fp16) within ``DECODE_GROUP_SCORE_BYTES``.

    Decode scores every K block of the cache. Held as one ``[NB, n_kv, g, 64]``
    tensor, they fit a core's LX scratchpad only up to a size: for Granite 3.3
    8B (n_kv 8, g 4) that is 396 blocks (1,622,016 B against a 1,625,344 B
    budget); at 397 the fused decode kernel takes another plan and runs 5.6x
    slower (measured: 1.80 -> 10.0 ms per layer). Working on groups of blocks
    and combining them with an online softmax keeps every group's scores small
    at any cache length. Granite: 256 blocks per group (1 MiB).
    """
    group = _positive_int_env(DECODE_GROUP_ENV)
    if group is not None:
        return group
    return max(1, DECODE_GROUP_SCORE_BYTES // (n_kv * g * KV_BLOCK * 2))


def prefill_group_blocks(n_kv: int, g: int, length: int) -> int:
    """K blocks per prefill group for a chunk of ``length`` queries:
    ``$FP8_KV_PREFILL_GROUP``, else what keeps one group's scores
    ``[G, n_kv, g * length, 64]`` (fp16) within ``PREFILL_GROUP_SCORE_BYTES``.

    Granite 3.3 8B (n_kv 8, g 4) at chunk 512: 64 blocks (4096 positions) per
    group, 128 MiB of scores.
    """
    group = _positive_int_env(PREFILL_GROUP_ENV)
    if group is not None:
        return group
    return max(1, PREFILL_GROUP_SCORE_BYTES // (n_kv * g * length * KV_BLOCK * 2))


def _positive_int_env(name: str) -> int | None:
    """``$name`` as a positive int, or None when unset or empty."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not an integer") from None
    if value <= 0:
        raise ValueError(f"{name}={value} must be positive")
    return value


# ---------------------------------------------------------------------------
# Allocation
# ---------------------------------------------------------------------------


def _qfp8wt_zeros(z, s):
    return torch.ops.spyre.quantize_weight_fp8_with_scale(z, s)


_qfp8wt_zeros_compiled = None


def _fp8_zeros(shape, device):
    # Byte 0x00 is +0.0 in E4M3; CPU has no FP8 fill.
    return torch.zeros(shape, dtype=torch.uint8).view(FP8_DTYPE).to(device)


def _allocate_k_cache(n_blocks, n_kv, head_dim, device):
    """Zeroed ``[n_blocks, n_kv, head_dim, KV_BLOCK]`` K cache carrying QFP8WT."""
    shape = (n_blocks, n_kv, head_dim, KV_BLOCK)
    if torch.device(device).type != "spyre":
        return _fp8_zeros(shape, device)
    global _qfp8wt_zeros_compiled
    if _qfp8wt_zeros_compiled is None:
        _qfp8wt_zeros_compiled = torch.compile(_qfp8wt_zeros, dynamic=False)
    z = torch.zeros(shape, dtype=torch.float16, device=device)
    s = torch.ones((1, 1, 1, 1), dtype=SCALE_DTYPE, device=device)
    return _qfp8wt_zeros_compiled(z, s)


def _allocate_v_cache(n_rows, n_kv, head_dim, device):
    """Zeroed ``[n_rows, n_kv, head_dim]`` V cache with the row dim outermost on device.

    V rows are written by ``index_copy_`` along dim 0, and an indirect scatter
    needs the indexed dim at device position 0: otherwise torch-spyre writes the
    wrong rows, silently (torch-spyre#3705; see ``hf_common.kv_cache_update``).
    The default layout of a ``[128, 8, 128]`` FP8 tensor puts the heads first
    (device_size ``[8, 1, 128, 128]``, measured), so the layout is pinned here,
    as ``hf_common._cache_position_first_stl`` does for the fp16 caches.
    """
    shape = (n_rows, n_kv, head_dim)
    if torch.device(device).type != "spyre":
        return _fp8_zeros(shape, device)
    # Start the runtime first: allocating with device_layout= needs a live
    # RuntimeContext (as in hf_common._cache_position_first_stl).
    torch.empty(1, device=device)
    from torch_spyre._C import (  # type: ignore[import-not-found]
        SpyreTensorLayout,
        get_device_dtype,
    )

    eps = SpyreTensorLayout(list(shape), FP8_DTYPE).elems_per_stick()
    sticks = (head_dim + eps - 1) // eps
    stl = SpyreTensorLayout(
        device_size=[n_rows, n_kv, sticks, eps],
        stride_map=[n_kv * head_dim, head_dim, eps, 1],
        device_dtype=get_device_dtype(FP8_DTYPE),
        valid_elements={(0,): n_rows, (1,): n_kv, (2, 3): head_dim},
    )
    cache: torch.Tensor = torch.empty(  # type: ignore[call-overload]
        shape, device=torch.device(device), device_layout=stl, dtype=FP8_DTYPE
    )
    # The device has no FP8 fill; a copy from the host keeps the pinned layout.
    cache.copy_(torch.zeros(shape, dtype=torch.uint8).view(FP8_DTYPE))
    return cache


# ---------------------------------------------------------------------------
# K cache slice offset (workaround)
# ---------------------------------------------------------------------------

_K_SLICE_CHECK_BLOCKS = 8
_K_SLICE_CHECK_START = 2
_k_slice_factors: dict[tuple, int | None] = {}


def k_slice_factor(n_kv: int, g: int, head_dim: int, device) -> int | None:
    """Where a slice ``kc[b0:b1]`` of the K cache really starts: block
    ``factor * b0``. 1 is correct; None means neither 1 nor 2.

    On Spyre (torch-spyre ``fp8-kv-5178-on-loop-tile``, 2026-11), a slice of a
    QFP8WT tensor along its block dim starts at twice its offset: ``kc[16:32]``
    reads blocks 32..47, for 64- and 128-position blocks alike, whether
    ``scaled_bmm`` or a copy reads it (``scripts/probe_fp8_decode_slices.py
    --scores --k-read``). The QFP8WT stick is 2D, ``[2, 64]``; an offset counted
    in its inner 64 rather than all 128 elements would be doubled. V
    (ordinary QFP8CH rows) slices correctly.

    Measured once per process and shape on a small K cache, so decode slices
    at ``b0 // factor`` today and at ``b0`` once torch-spyre is fixed. CPU: 1.
    ``$FP8_KV_K_SLICE_FACTOR`` (``1`` or ``2``) skips the measurement.

    If the measurement itself fails (a torch-spyre that refuses to compile a
    block-offset slice of a QFP8WT tensor, as main does since #6212), the
    result is None and decode reads K whole: slower, never wrong.
    """
    raw = os.environ.get(K_SLICE_FACTOR_ENV, "").strip().lower()
    if raw not in ("", "auto"):
        if raw not in ("1", "2"):
            raise ValueError(f"{K_SLICE_FACTOR_ENV}={raw!r}: use auto, 1 or 2")
        return int(raw)
    if torch.device(device).type != "spyre":
        return 1
    return _cached_k_slice_factor(n_kv, g, head_dim, device)


def _cached_k_slice_factor(n_kv, g, head_dim, device) -> int | None:
    """``_measure_k_slice_factor`` once per shape; None if it raises."""
    key = (n_kv, g, head_dim, str(device))
    if key not in _k_slice_factors:
        try:
            factor = _measure_k_slice_factor(n_kv, g, head_dim, device)
        # Any failure (compile refusal, runtime error) falls back to reading K whole.
        except Exception as e:  # noqa: BLE001
            msg = str(e).splitlines()
            logger.warning(
                "FP8 KV cache: could not measure the K cache slice offset "
                "(%s: %s); decode reads K whole",
                type(e).__name__,
                msg[0] if msg else "",
            )
            factor = None
        _k_slice_factors[key] = factor
    return _k_slice_factors[key]


def _k_slice_check(q, kc):
    """Raw Q·Kᵀ over the whole K cache, and over the slice ``kc[b0:b0 + 2]``."""
    nb = kc.shape[0]
    _, n_kv, g, dh = q.shape
    b0 = _K_SLICE_CHECK_START
    q_fp8 = _quantize_q(q, 1.0)
    whole = _scaled_bmm(q_fp8.expand(nb, n_kv, g, dh), kc, out_dtype=torch.float16)
    part = _scaled_bmm(
        q_fp8.expand(2, n_kv, g, dh), kc[b0 : b0 + 2], out_dtype=torch.float16
    )
    return whole, part


def _measure_k_slice_factor(n_kv, g, head_dim, device) -> int | None:
    """Fill block ``b`` of a small K cache with ``(b + 1) / 4`` (exact in E4M3),
    score it with a Q of ones, and see which blocks the slice
    ``kc[2:4]`` returned."""
    nb, b0 = _K_SLICE_CHECK_BLOCKS, _K_SLICE_CHECK_START
    vals = (torch.arange(nb, dtype=torch.float16) + 1) / 4
    fill = vals.view(nb, 1, 1, 1).expand(nb, n_kv, head_dim, KV_BLOCK).contiguous()
    global _qfp8wt_zeros_compiled
    if _qfp8wt_zeros_compiled is None:
        _qfp8wt_zeros_compiled = torch.compile(_qfp8wt_zeros, dynamic=False)
    scale = torch.ones((1, 1, 1, 1), dtype=SCALE_DTYPE).to(device)
    kc = _qfp8wt_zeros_compiled(fill.to(device), scale)
    q = torch.ones((1, n_kv, g, head_dim), dtype=torch.float16).to(device)
    whole, part = torch.compile(_k_slice_check, dynamic=False)(q, kc)
    w = whole.cpu().float().mean(dim=(1, 2, 3))
    got = part.cpu().float().mean(dim=(1, 2, 3))
    for factor in (1, 2):
        start = factor * b0
        if torch.allclose(got, w[start : start + 2], rtol=1e-3, atol=1e-3):
            if factor != 1:
                logger.warning(
                    "FP8 KV cache: K cache slices start at %dx their offset on "
                    "this torch-spyre; decode slices K at b0 // %d",
                    factor,
                    factor,
                )
            return factor
    logger.warning(
        "FP8 KV cache: a K cache slice read neither its blocks nor twice its "
        "offset (block means %s, slice %s); decode reads K whole",
        w.tolist(),
        got.tolist(),
    )
    return None


def allocate_fp8_kv_caches(model, shapes, batch_size, max_cache_len, device):
    """E4M3 key (QFP8WT blocks) and value (QFP8CH rows) caches, plus scales.

    Called from ``hf_common.allocate_kv_caches`` once per request. Also resets
    each layer's K/V scales and K staging buffer, and installs the cache-index
    builder the generate loop uses for these layouts.
    """
    if max_cache_len % KV_BLOCK:
        raise ValueError(
            f"FP8 KV cache: max_cache_len {max_cache_len} is not a multiple of "
            f"{KV_BLOCK}"
        )
    n_blocks = max_cache_len // KV_BLOCK
    key_caches = [
        _allocate_k_cache(batch_size * n_blocks, n_kv, hd, device)
        for (n_kv, hd, _vhd) in shapes
    ]
    value_caches = [
        _allocate_v_cache(batch_size * max_cache_len, n_kv, vhd, device)
        for (n_kv, _hd, vhd) in shapes
    ]

    n = attach_fp8_kv(model, shapes, batch_size, device, n_blocks=n_blocks)
    if n != len(shapes):
        raise RuntimeError(
            f"FP8 KV cache: wired {n} attention module(s) but allocated "
            f"{len(shapes)} cache(s) — the blocks must expose `self_attn` with "
            "`pre_attn`"
        )
    model._spyre_cache_index_fn = functools.partial(
        fp8_cache_index, batch_size, max_cache_len
    )
    # The K cache's block layout has no position slice, so prefill (chunked or
    # not) is handed the whole caches and a mask over every cache position.
    model._spyre_prefill_full_cache = True
    if batch_size == 1:
        model._spyre_decode_mask_fn = block_decode_mask
    return key_caches, value_caches


def _static_scale(attn, name) -> float:
    """The layer's static ``name`` scale from the checkpoint, else 1.0.

    ``StandardGQAAttention`` keeps any ``q_scale`` / ``k_scale`` / ``v_scale``
    the checkpoint put on the attention module in ``_checkpoint_scales``.
    """
    scale = getattr(attn, "_checkpoint_scales", {}).get(name)
    if scale is None:
        return DEFAULT_SCALE
    if scale.numel() != 1:
        # TODO: per-KV-head static scales broadcast as [1, n_kv, 1, 1] on K and
        # the scores and [1, n_kv, 1] on V; Q would need a two-input quantize.
        raise NotImplementedError(
            f"FP8 KV cache: per-KV-head {name} {tuple(scale.shape)} is not "
            "supported yet; only one static scale per layer"
        )
    value = float(scale.detach().to("cpu").reshape(()))
    if not value > 0.0:
        raise ValueError(f"FP8 KV cache: {name} must be positive, got {value}")
    return value


def attach_fp8_kv(model, shapes, batch_size, device, n_blocks=None) -> int:
    """Turn the FP8 KV path on in every attention module, with fresh state.

    Sets the layer's static scales (``_fp8_scales`` as floats for Q and the
    score rescale; ``_k_scale`` / ``_v_scale`` as fp16 tensors for the K/V
    quantize and the V dequantize), a zeroed K staging block, and what decides
    whether attention works on groups of K blocks:

    * ``_fp8_split_decode``: True when decode (B == 1) needs more than one group
      of K blocks; decode then reads the caches per group.
    * ``_fp8_kv_dims``: ``(n_kv, g, NB)`` with one sequence, else None; prefill
      works on groups when the chunk's scores would exceed one group
      (``_prefill_group``).
    * ``_fp8_splits_graph``: ``splits_graph``, which the block asks at trace time
      whether to end its graph between the store and attention.

    Returns the number of modules wired up.
    """
    attns = [
        attn
        for module in model.modules()
        if (attn := getattr(module, "self_attn", None)) is not None
        and hasattr(attn, "pre_attn")
    ]
    for attn, (n_kv, hd, _vhd) in zip(attns, shapes):
        q_s, k_s, v_s = (
            _static_scale(attn, n) for n in ("q_scale", "k_scale", "v_scale")
        )
        attn._fp8_scales = (q_s, k_s, v_s)
        # Built on the host, then moved: a contiguous H2D copy.
        attn._k_scale = torch.full((1, 1, 1, 1), k_s, dtype=SCALE_DTYPE).to(device)
        attn._v_scale = torch.full((1, 1, 1), v_s, dtype=SCALE_DTYPE).to(device)
        attn._k_staging = torch.zeros(
            (KV_BLOCK, batch_size, n_kv, hd), dtype=STAGING_DTYPE, device=device
        )
        g = attn.q_proj.out_features // attn.head_dim // n_kv
        # Grouped attention needs one sequence (B == 1).
        seq_blocks = n_blocks if batch_size == 1 else None
        attn._fp8_kv_dims = None if seq_blocks is None else (n_kv, g, seq_blocks)
        attn._fp8_split_decode = False
        splits_prefill = False
        if seq_blocks is not None:
            attn._fp8_split_decode = seq_blocks > decode_group_blocks(n_kv, g)
            # Groups are smallest for the longest chunk; unchunked, the prompt
            # can be as long as the cache.
            cache_len = seq_blocks * KV_BLOCK
            chunk = getattr(model, "_spyre_prefill_chunk_size", None)
            longest = min(chunk or cache_len, cache_len)
            splits_prefill = seq_blocks > prefill_group_blocks(n_kv, g, longest)
        # Only grouped attention slices K; see k_slice_factor. Unmeasured, the
        # factor is unknown (None): a prefill chunk longer than expected then
        # reads K whole rather than trust an unchecked slice.
        attn._k_slice_factor = (
            k_slice_factor(n_kv, g, hd, device)
            if attn._fp8_split_decode or splits_prefill
            else None
        )
        attn._fp8_splits_graph = splits_graph
        attn._fp8_store = store_fp8_kv
        attn._fp8_attention = fp8_attention
    return len(attns)


def block_decode_mask(mask):
    """Host-side decode mask ``[1, 1 or n_q, 1, M]`` -> ``[NB, 1, 1, 64]``.

    The B == 1 decode path (``_decode_in_groups``) adds the mask, a group of
    blocks at a time, to scores shaped ``[G, n_kv, g, 64]``. Splitting ``M`` into ``NB x 64`` would reshape
    the stick dim, which a view on device may not do, so it is done here, on
    the CPU mask, before it is moved. Every head shares the decode mask, so
    head 0's row is enough.
    """
    return mask[:, :1].reshape(-1, 1, 1, KV_BLOCK).contiguous()


def fp8_cache_index(batch_size, max_cache_len, start, length, device=None):
    """Destination indices for positions ``[start, start + length)``.

    Replaces ``hf_common.make_cache_index`` while the FP8 KV cache is on.
    Returns ``(k_blocks, k_slot, v_rows)``:

      * ``k_blocks`` — K blocks to rewrite: every block in the range at
        prefill, the block holding ``start`` at decode
      * ``k_slot``   — decode only: the staging slot of ``start``
      * ``v_rows``   — one V row per sequence and position
    """
    n_blocks = max_cache_len // KV_BLOCK
    if length == 1:
        block, slot = divmod(start, KV_BLOCK)
        blocks = [block]
    else:
        if start % KV_BLOCK or length % KV_BLOCK:
            raise ValueError(
                f"FP8 KV cache: prefill range [{start}, {start + length}) is not "
                f"aligned to {KV_BLOCK}"
            )
        blocks = list(range(start // KV_BLOCK, (start + length) // KV_BLOCK))
        slot = 0
    k_blocks = torch.tensor(
        [b * n_blocks + j for b in range(batch_size) for j in blocks], dtype=torch.long
    )
    k_slot = torch.tensor([slot], dtype=torch.long)
    v_rows = torch.tensor(
        [
            b * max_cache_len + p
            for b in range(batch_size)
            for p in range(start, start + length)
        ],
        dtype=torch.long,
    )
    if device is not None:
        k_blocks, k_slot, v_rows = (t.to(device) for t in (k_blocks, k_slot, v_rows))
    return k_blocks, k_slot, v_rows


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


def _quantize(x, scale, kernel: bool):
    """E4M3 quantize: QFP8WT when ``kernel`` (a matmul mat2), else QFP8CH.

    Both device ops run reciprocal -> mul -> clamp(+-448) -> convert, so the
    clamp is built in. The CPU path clamps explicitly: float8_e4m3fn has no
    infinity, and an out-of-range cast becomes NaN rather than saturating.
    """
    if x.device.type == "spyre":
        if kernel:
            return torch.ops.spyre.quantize_weight_fp8_with_scale(x, scale)
        return torch.ops.spyre.quantize_fp8_with_scale(x, scale)
    return (x.float() / scale.float()).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)


def _index_copy(cache, index, x):
    """``index_copy_`` along dim 0; CPU has no FP8 kernel, so use bytes."""
    if cache.device.type == "spyre":
        cache.index_copy_(0, index, x)
    else:
        cache.view(torch.uint8).index_copy_(0, index, x.view(torch.uint8))


def _k_blocks(blocks, scale):
    """fp16 ``[n, 64, n_kv, Dh]`` (position-major) -> QFP8WT ``[n, n_kv, Dh, 64]``."""
    return _quantize(blocks.permute(0, 2, 3, 1).contiguous(), scale, kernel=True)


def store_fp8_kv(attn, k, v, key_cache, value_cache, cache_index):
    """Quantize ``k`` and ``v`` with the layer's static scales and scatter them in.

    ``k``/``v`` are fp16 ``[B, n_kv, L, Dh]``; ``cache_index`` comes from
    ``fp8_cache_index``. Prefill (``L > 1``, the whole prompt or one chunk of
    it) writes whole K blocks straight from ``k``; decode (``L == 1``) adds the
    token to the staging block and rewrites that block.

    Writes in place and returns ``(key_cache, value_cache)``, like
    ``kv_cache_update``.
    """
    B, n_kv, L, Dh = k.shape
    k_blocks, k_slot, v_rows = cache_index

    if L == 1:
        staging = attn._k_staging  # [64, B, n_kv, Dh]
        staging.index_copy_(0, k_slot, k.permute(2, 0, 1, 3).contiguous())
        blocks = staging.permute(1, 0, 2, 3)  # [B, 64, n_kv, Dh]
    else:
        blocks = (
            k.reshape(B, n_kv, L // KV_BLOCK, KV_BLOCK, Dh)
            .permute(0, 2, 3, 1, 4)
            .reshape(-1, KV_BLOCK, n_kv, Dh)
        )
    _index_copy(key_cache, k_blocks, _k_blocks(blocks, attn._k_scale))

    v_new = v.permute(0, 2, 1, 3).reshape(B * L, n_kv, -1).contiguous()
    _index_copy(value_cache, v_rows, _quantize(v_new, attn._v_scale, kernel=False))
    return key_cache, value_cache


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


def _scaled_bmm(q_fp8, k_fp8, out_dtype):
    """Raw ``q_fp8 @ k_fp8`` — torch-spyre#5158's op on device, scales applied by
    the caller. The raw product exceeds fp16's range; the device result is DL16,
    which holds it."""
    if q_fp8.device.type == "spyre":
        if not hasattr(torch.ops.spyre, "scaled_bmm"):
            raise RuntimeError(
                "FP8 KV cache needs torch.ops.spyre.scaled_bmm (torch-spyre#5158)"
            )
        return torch.ops.spyre.scaled_bmm(q_fp8, k_fp8, out_dtype=out_dtype)
    return q_fp8.float() @ k_fp8.float()  # FP32, standing in for DL16


def _dequantize(x_fp8, scale):
    if x_fp8.device.type == "spyre":
        return torch.ops.spyre.dequantize_fp8_with_scale(x_fp8, scale)
    return (x_fp8.float() * scale.float()).to(scale.dtype)


def _quantize_q(q_f, scale: float):
    """Q -> E4M3 QFP8CH with a static scale: ``q / scale``, clamp, convert.

    One-input ops only (a multiply by a constant, clamp, ``qfp8ch``). At
    L == 1, Q (RoPE's output seen through flatten(3)/transpose(1, 2), plus the
    GQA fold) composes into a 6D view, and any two-input pointwise op on it --
    such as quantize_fp8_with_scale's ``q * (1/scale)`` with a scale tensor --
    fails layout propagation (_project_pointwise_dim_order adds one leading
    axis too many when the output order ends in the sparse-stick marker;
    AssertionError in _is_supported_pointwise_layout).

    E4M3 keeps 3 mantissa bits for any |q / scale| in [2^-6, 448], so only
    values outside that range lose precision (clamped above, subnormal below).
    """
    if scale != 1.0:
        q_f = q_f * (1.0 / scale)
    if q_f.device.type == "spyre":
        return torch.ops.spyre.qfp8ch(q_f.clamp(-FP8_MAX, FP8_MAX))
    return q_f.float().clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)


def fp8_attention(attn, q, key_cache, value_cache, attn_mask):
    """``softmax(Q · Kᵀ · scale + mask) · V`` with ``Q · Kᵀ`` in FP8.

    ``q`` fp16 ``[B, n_q, L, Dh]``; caches as in the module docstring;
    ``attn_mask`` ``[B, 1 or n_q, L, M]``. Returns fp16 ``[B, n_q, L, Dh]``, the
    shape ``F.scaled_dot_product_attention`` returned, so the o_proj tail is
    unchanged.
    """
    B, n_q, L, Dh = q.shape
    n_kv = key_cache.shape[1]
    n_blocks = key_cache.shape[0] // B
    M = n_blocks * KV_BLOCK
    gL = n_q // n_kv * L

    q_s, k_s, _v_s = attn._fp8_scales

    # GQA fold: [B, n_kv, g*L, Dh].
    q_f = q.reshape(B, n_kv, gL, Dh)
    # Quantize the folded Q once, then repeat the FP8 rows over the blocks:
    # quantize may not read a repeated (broadcast) view on device (dbo-opt).
    q_fp8 = _quantize_q(q_f, q_s)  # QFP8CH, mat1

    if B == 1 and L == 1:
        return _decode_in_groups(attn, q_fp8, key_cache, value_cache, attn_mask, n_q)
    if B == 1:
        group = _prefill_group(attn, n_kv, n_q // n_kv, L, n_blocks)
        if group is not None:
            return _prefill_in_groups(
                attn, q_fp8, key_cache, value_cache, attn_mask, n_q, L, group
            )

    # One copy per K block: [B*NB, n_kv, g*L, Dh].
    if B == 1:
        # A plain 4D broadcast of the size-1 batch dim, without the general
        # form's 5D unsqueeze -> expand -> reshape view.
        q_fp8 = q_fp8.expand(n_blocks, n_kv, gL, Dh)
    else:
        # TODO: B > 1 repeats through a 5D view; untested on device.
        q_fp8 = (
            q_fp8.unsqueeze(1)
            .expand(B, n_blocks, n_kv, gL, Dh)
            .reshape(B * n_blocks, n_kv, gL, Dh)
        )

    raw = _scaled_bmm(q_fp8, key_cache, out_dtype=q.dtype)  # [B*NB, n_kv, g*L, 64]
    # Static scales: one constant rescale, in the block domain.
    scores = (raw * (q_s * k_s * attn.scaling)).to(q.dtype)
    v = _dequantize(value_cache, attn._v_scale)  # fp16 [B*M, n_kv, Dh]

    # Blocks back into positions; heads are KV-major, so (kv, g) -> q head.
    scores = scores.reshape(B, n_blocks, n_kv, gL, KV_BLOCK).permute(0, 2, 3, 1, 4)
    scores = scores.reshape(B, n_q, L, M)
    if attn_mask is not None:
        scores = scores + attn_mask.clamp(min=MASK_FLOOR)
    probs = torch.softmax(scores, dim=-1)

    v = v.reshape(B, M, n_kv, -1).permute(0, 2, 1, 3)  # [B, n_kv, M, Dh]
    out = torch.matmul(probs.reshape(B, n_kv, gL, M), v)  # DL16
    return out.reshape(B, n_q, L, -1)


def _prefill_group(attn, n_kv: int, g: int, length: int, n_blocks: int) -> int | None:
    """K blocks per group for a prefill chunk of ``length`` queries, or None
    to score every block in one tensor (``fp8_attention``).

    Groups need one sequence (``_fp8_kv_dims`` set), a cache longer than one
    group, and K slices whose start is known (``_k_slice_factor``, which must
    divide the group). Decided from plain attributes and static shapes, so at
    trace time; ``splits_graph`` asks the same question to end the graph.
    """
    dims = getattr(attn, "_fp8_kv_dims", None)
    if dims is None or length <= 1:
        return None
    group = prefill_group_blocks(n_kv, g, length)
    k_factor = getattr(attn, "_k_slice_factor", None)
    if n_blocks <= group or k_factor is None or group % k_factor:
        return None
    return group


def splits_graph(attn, length: int) -> bool:
    """True if attention on ``length`` queries reads the caches in groups, so
    the block must end its graph between the store and attention
    (``hf_common._fp8_kv_graph_break``): in the graph that writes the caches,
    slices of them read the pre-store contents on Spyre."""
    if length == 1:
        return bool(getattr(attn, "_fp8_split_decode", False))
    dims = getattr(attn, "_fp8_kv_dims", None)
    if dims is None:
        return False
    n_kv, g, n_blocks = dims
    return _prefill_group(attn, n_kv, g, length, n_blocks) is not None


def _combine_parts(parts):
    """Online softmax: combine per-group ``(max, sum, output)`` into
    ``sum o_g * exp(m_g - m) / sum l_g * exp(m_g - m)`` with ``m = max m_g``."""
    m_all = parts[0][0]
    for m_g, _, _ in parts[1:]:
        m_all = torch.maximum(m_all, m_g)
    l_all = o_all = None
    for m_g, l_g, o_g in parts:
        w = torch.exp(m_g - m_all)  # 1 for a group holding the overall max
        l_all = l_g * w if l_all is None else l_all + l_g * w
        o_all = o_g * w if o_all is None else o_all + o_g * w
    return o_all / l_all


def _prefill_in_groups(attn, q_fp8, kc, vc, attn_mask, n_q, length, group):
    """Prefill (B == 1) attention a group of K blocks at a time, online softmax.

    ``q_fp8`` ``[1, n_kv, g*L, Dh]`` (QFP8CH, folded); caches as in the module
    docstring, read through slices ``x[b0:b1]`` (the block ended its graph
    after the store: ``splits_graph``); ``attn_mask`` ``[1, 1 or n_q, L, M]``.
    Returns ``[1, n_q, L, Dh]``.

    The same math as the one-tensor path in ``fp8_attention``, on ``group``
    blocks at a time: each group's scores are put back into positions
    ``[1, n_q, L, nb*64]``, masked, and reduced to ``(max, sum, A·V)``; the
    groups are combined as in decode (``_combine_parts``). No tensor spans the
    cache, so the chunk size no longer depends on the cache length. Groups past
    the chunk are fully masked: their weight comes out exactly 0.
    """
    _, n_kv, gL, Dh = q_fp8.shape
    n_blocks = kc.shape[0]
    q_s, k_s, _v_s = attn._fp8_scales
    scale = q_s * k_s * attn.scaling
    k_factor = attn._k_slice_factor
    parts = []
    for b0 in range(0, n_blocks, group):
        b1 = min(b0 + group, n_blocks)
        nb, c0, c1 = b1 - b0, b0 * KV_BLOCK, b1 * KV_BLOCK
        k0 = b0 // k_factor
        raw = _scaled_bmm(  # [nb, n_kv, g*L, 64]
            q_fp8.expand(nb, n_kv, gL, Dh), kc[k0 : k0 + nb], out_dtype=torch.float16
        )
        s = (raw * scale).to(torch.float16)
        # Blocks back into positions; heads are KV-major, so (kv, g) -> q head.
        s = s.reshape(1, nb, n_kv, gL, KV_BLOCK).permute(0, 2, 3, 1, 4)
        s = s.reshape(1, n_q, length, nb * KV_BLOCK)
        if attn_mask is not None:
            s = s + attn_mask[..., c0:c1].clamp(min=MASK_FLOOR)
        s = s.reshape(1, n_kv, gL, nb * KV_BLOCK)
        m = s.amax(dim=-1, keepdim=True)  # [1, n_kv, g*L, 1]
        e = torch.exp(s - m)
        l_sum = e.sum(dim=-1, keepdim=True)
        v = _dequantize(vc[c0:c1], attn._v_scale)  # fp16 [nb*64, n_kv, Dh]
        v = v.reshape(1, nb * KV_BLOCK, n_kv, -1).permute(0, 2, 1, 3)
        parts.append((m, l_sum, torch.matmul(e, v)))  # o: [1, n_kv, g*L, Dh]
    return _combine_parts(parts).reshape(1, n_q, length, -1)


def _group_part(s, v_rows, nb, n_kv):
    """One group's ``(max, sum, output)`` from its scaled, masked scores ``s``
    ``[nb, n_kv, g, 64]`` and its fp16 V rows ``[nb*64, n_kv, Dh]``."""
    m = s.amax(dim=-1, keepdim=True).amax(dim=0, keepdim=True)  # [1, n_kv, g, 1]
    e = torch.exp(s - m)
    l_sum = e.sum(dim=-1, keepdim=True).sum(dim=0, keepdim=True)  # [1, n_kv, g, 1]
    # V viewed as blocks after slicing its rows: a slice of the permuted
    # [NB, n_kv, 64, Dh] view stops dbo-opt ("unhandled operation").
    v_blk = v_rows.reshape(nb, KV_BLOCK, n_kv, -1).permute(0, 2, 1, 3)
    o = torch.matmul(e, v_blk).sum(dim=0, keepdim=True)  # [1, n_kv, g, Dh]
    return m, l_sum, o


def _group_parts(q_fp8, kc, vc, mask, v_scale, scale, group, sliced, k_factor=1):
    """Each group's ``(max, sum, output)``. ``sliced`` holds any of ``"k"``,
    ``"v"``, ``"m"``: those of the K cache, the V cache and the mask that are
    read per group through slices ``x[b0:b1]``. The rest are read whole (one
    Q·Kᵀ over every block, one V dequantize, one mask clamp) and only the
    computed tensors are split per group.

    Reading the caches whole is correct in the graph that also writes them;
    slicing them needs the caches written in an earlier graph
    (``_fp8_split_decode``) and keeps every tensor within one group.

    ``k_factor`` (``k_slice_factor``): K group ``[b0, b1)`` is sliced at
    ``b0 // k_factor``, where the device actually finds block ``b0``.
    """
    _, n_kv, g, Dh = q_fp8.shape
    n_blocks = kc.shape[0]
    if "k" not in sliced:
        scores_all = (
            _scaled_bmm(  # [NB, n_kv, g, 64]
                q_fp8.expand(n_blocks, n_kv, g, Dh), kc, out_dtype=torch.float16
            )
            * scale
        ).to(torch.float16)
    if mask is not None and "m" not in sliced:
        mask_all = mask.clamp(min=MASK_FLOOR)
    if "v" not in sliced:
        v_all = _dequantize(vc, v_scale)  # fp16 [M, n_kv, Dh]
    parts = []
    for b0 in range(0, n_blocks, group):
        b1 = min(b0 + group, n_blocks)
        nb = b1 - b0
        if "k" in sliced:
            k0 = b0 // k_factor
            raw = _scaled_bmm(  # [nb, n_kv, g, 64]
                q_fp8.expand(nb, n_kv, g, Dh), kc[k0 : k0 + nb], out_dtype=torch.float16
            )
            s = (raw * scale).to(torch.float16)
        else:
            s = scores_all[b0:b1]
        if mask is not None:
            s = s + (
                mask[b0:b1].clamp(min=MASK_FLOOR) if "m" in sliced else mask_all[b0:b1]
            )
        if "v" in sliced:
            v_rows = _dequantize(vc[b0 * KV_BLOCK : b1 * KV_BLOCK], v_scale)
        else:
            v_rows = v_all[b0 * KV_BLOCK : b1 * KV_BLOCK]
        parts.append(_group_part(s, v_rows, nb, n_kv))
    return parts


def _sliced_reads(split: bool) -> str:
    """Which of K, V and the mask (``"kvm"``) decode reads per group.

    All three when the graph is split (``split``), none otherwise.
    ``FP8_KV_DECODE_SLICE`` narrows it for debugging: ``0`` slices nothing,
    or any of ``k``, ``v``, ``m`` (e.g. ``km``); it only applies when split.
    """
    if not split:
        return ""
    env = os.environ.get(DECODE_SLICE_ENV, "kvm").strip().lower()
    if env in ("", "1"):
        return "kvm"
    if env == "0":
        return ""
    if set(env) - set("kvm"):
        raise ValueError(f"{DECODE_SLICE_ENV}={env!r}: use 0, 1 or any of k, v, m")
    return env


def _decode_in_groups(attn, q_fp8, key_cache, value_cache, attn_mask, n_q):
    """Decode (B == 1, L == 1) softmax and A·V over groups of K blocks, online softmax.

    ``q_fp8`` ``[1, n_kv, g, Dh]`` (QFP8CH, folded); caches as in the module
    docstring; ``attn_mask`` ``[NB, 1, 1, 64]``, already in blocks
    (``block_decode_mask``). Returns ``[1, n_q, 1, Dh]``.

    Exactly ``softmax`` over all ``M = NB*64`` positions followed by ``A·V``.
    The K blocks are taken ``decode_group_blocks`` at a time; each group gives
    a running ``(max, sum, output)`` and the groups are combined as
    ``m = max m_g``, ``l = sum l_g * exp(m_g - m)``,
    ``out = sum o_g * exp(m_g - m) / l``, so the reductions that hold the
    scores together never span more than one group.

    How a group reads the caches depends on ``attn._fp8_split_decode``:

    * True (more than one group): the block ended its graph after the store
      (``hf_common._fp8_kv_graph_break``), so the caches are inputs this
      graph does not write, and every step, Q·Kᵀ and the V dequantize
      included, runs on per-group slices of them. No tensor spans the cache.
    * False: the store wrote the caches earlier in this same graph, where a
      slice of them reads the pre-store contents on Spyre (and
      ``index_select`` on them does not compile). Q·Kᵀ and the V dequantize
      read the caches whole; only the computed scores and V are split.

    Everything stays in the block domain: the scores are never permuted back to
    ``[1, n_q, 1, M]``, which at L == 1 is a view (6D) with no device layout.
    """
    _, n_kv, g, Dh = q_fp8.shape
    q_s, k_s, _v_s = attn._fp8_scales
    group = decode_group_blocks(n_kv, g)

    scale = q_s * k_s * attn.scaling
    sliced = _sliced_reads(getattr(attn, "_fp8_split_decode", False))
    # K slices start at k_factor x their offset on device (k_slice_factor):
    # compensated when every group start divides by it, else K is read whole.
    k_factor = getattr(attn, "_k_slice_factor", 1)
    if "k" in sliced and (k_factor is None or group % k_factor):
        sliced = sliced.replace("k", "")
    parts = _group_parts(
        q_fp8,
        key_cache,
        value_cache,
        attn_mask,
        attn._v_scale,
        scale,
        group,
        sliced,
        k_factor or 1,
    )

    return _combine_parts(parts).reshape(1, n_q, 1, -1)


# ---------------------------------------------------------------------------
# Q·Kᵀ in FP8 on the fp16 KV cache (FP8_QK_ATTN=1)
# ---------------------------------------------------------------------------


def _quantize_k_unit(kt):
    """fp16 Kᵀ ``[B, n_kv, Dh, M]`` -> E4M3 QFP8WT with a unit scale.

    Clamp then convert: one-input ops only. K after RoPE stays well inside
    E4M3's +-448, and E4M3 keeps 3 mantissa bits anywhere in [2^-6, 448].
    """
    if kt.device.type == "spyre":
        return torch.ops.spyre.qfp8wt(kt.clamp(-FP8_MAX, FP8_MAX))
    return kt.float().clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)


def fp8_qk_attention(attn, q, key_cache, value_cache, attn_mask):
    """``softmax(Q · Kᵀ · scale + mask) · V`` with only ``Q · Kᵀ`` in FP8.

    For the ordinary fp16 KV cache (``[B, n_kv, M, Dh]``, written by
    ``kv_cache_update``): nothing is stored in FP8. Each call quantizes Q and
    the whole K cache, transposed, with unit scales, then runs one
    ``scaled_bmm`` over all positions; softmax and ``A · V`` stay fp16 on the
    V cache as is. Batch dims match, so there is no per-tile repeat.
    Returns fp16 ``[B, n_q, L, Dh]``, like SDPA.
    """
    B, n_q, L, Dh = q.shape
    n_kv, M = key_cache.shape[1], key_cache.shape[2]
    gL = n_q // n_kv * L

    q_f = q.reshape(B, n_kv, gL, Dh)  # GQA fold
    q_fp8 = _quantize_q(q_f, DEFAULT_SCALE)  # QFP8CH, mat1

    k_fp8 = _quantize_k_unit(key_cache.transpose(-2, -1).contiguous())  # mat2
    raw = _scaled_bmm(q_fp8, k_fp8, out_dtype=q.dtype)  # [B, n_kv, g*L, M]
    scores = raw * attn.scaling
    scores = scores.to(q.dtype).reshape(B, n_q, L, M)  # (kv, g) -> q head
    if attn_mask is not None:
        scores = scores + attn_mask.clamp(min=MASK_FLOOR)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs.reshape(B, n_kv, gL, M), value_cache)
    return out.reshape(B, n_q, L, Dh)
