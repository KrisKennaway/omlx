# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 sliding prefill on the M1 Ultra, matching MLX FP16."""

import logging
import threading
import weakref
from functools import cache

import mlx.core as mx

from ..utils.hardware import is_m1_ultra

logger = logging.getLogger(__name__)
_state = threading.local()

# MLX precise softmax reduces four values per lane, then 128-key groups.
# Place partial sums at their original indices, not at the cropped origin.
_SOURCE = r"""
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint w = args[0], r = args[1], lo = args[2], end = args[3] + row % r;
    uint col = thread_index_in_threadgroup * 4;
    uint base = row * w + col;
    threadgroup float z[32];
    float a[4], hi = -INFINITY;
    for (uint j = 0; j < 4; ++j) {
        uint k = lo + col + j;
        a[j] = col+j >= w ? -INFINITY : ((k <= end && k+1024 > end)
            ? float(scores[base+j]) : -65504.f);
        hi = max(hi, a[j]);
    }
    if (sg == 0) z[lane] = -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hi = simd_max(hi);
    if (!lane) z[sg + lo/128] = hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hi = simd_max(z[lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) z[lane] = 0.f;
    float sum = 0.f;
    for (uint j = 0; j < 4; ++j) {
        a[j] = fast::exp(a[j]-hi);
        sum += a[j];
    }
    sum = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) z[sg + lo/128] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = 1.f / simd_sum(z[lane]);
    for (uint j = 0; j < 4; ++j)
        if (col+j < w) probs[base+j] = half(a[j]*inv);
"""


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="gemma_window_ordered",
        input_names=["scores", "args"],
        output_names=["probs"],
        source=_SOURCE,
    )


def _window(q, k, v):
    m, s = q.shape[2], k.shape[2]
    parts = []
    i = 0
    while i < m:
        j = min(i + 256, m)
        # A one-row final block would dispatch GEMV, changing FP16 bits.
        # Move the boundary by one whole softmax group instead.
        if 0 < m - j < 64:
            j -= 128
        lo = max(0, (s - m + i - 1023) // 128 * 128)
        hi = min(s, (s - m + j + 127) // 128 * 128)
        rows, width = j - i, hi - lo
        a = q[:, :, i:j].reshape(1, 16, 2, rows, 256)
        scores = a @ k[:, :, None, lo:hi].swapaxes(-1, -2)
        threads = 32 * ((width + 127) // 128)
        probs = _kernel()(
            inputs=[scores, mx.array([width, rows, lo, s - m + i], mx.uint32)],
            grid=(threads * rows * 32, 1, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[scores.shape],
            output_dtypes=[mx.float16],
        )[0]
        parts.append((probs @ v[:, :, None, lo:hi]).reshape(1, 32, rows, 256))
        i = j
    return mx.concatenate(parts, axis=2)


def _matches(mask, m, s):
    if not isinstance(mask, mx.array) or mask.dtype != mx.bool_ or mask.shape != (m, s):
        return False
    delta = mx.arange(s - m, s)[:, None] - mx.arange(s)[None, :]
    return mx.array_equal(mask, (delta >= 0) & (delta < 1024)).item()


@cache
def _ready():
    """Compile and evaluate the largest threadgroup before touching any KV."""
    try:
        out = _kernel()(
            inputs=[mx.zeros((1, 1280), mx.float16), mx.array([1280, 1, 0, 1023], mx.uint32)],
            grid=(320, 1, 1),
            threadgroup=(320, 1, 1),
            output_shapes=[(1, 1280)],
            output_dtypes=[mx.float16],
        )[0]
        expected = (mx.arange(1280) < 1024).astype(mx.float16) / 1024
        return mx.array_equal(out[0], expected).item()
    except (RuntimeError, ValueError):
        logger.debug("Gemma window preflight failed", exc_info=True)
        return False


def _bounded(model):
    # With 256-wide RMS-normalized heads, Cauchy-Schwarz bounds finite
    # scores by 256 * max|q_norm| * max|k_norm| (allow ample RoPE slack).
    # Exclude models where omitted -65504 mask entries could affect softmax.
    if len(model.layers) != 60 or model.window_size != 1024:
        return False
    bounds = []
    for layer in model.layers:
        a = layer.self_attn
        if a.is_sliding:
            if a.head_dim != 256 or a.is_kv_shared_layer:
                return False
            bounds.append(mx.max(mx.abs(a.q_norm.weight)) * mx.max(mx.abs(a.k_norm.weight)))
    return len(bounds) == 50 and mx.all(mx.stack(bounds) < 64).item()


def _global(q, k, v):
    if k.shape[2] > 49152:
        from .qwen35_fa256_attention import _m1_chunked_sdpa

        # Bound each score buffer to 16 query heads and 64 rows. Keep
        # complete GQA groups and the full softmax width for every query.
        # A single KV head can dispatch split-K and change FP16 results.
        return mx.concatenate(
            [
                _m1_chunked_sdpa(
                    q[:, i * 8 : i * 8 + 16], k[:, i : i + 2], v[:, i : i + 2], 1.0, 64
                )
                for i in (0, 2)
            ],
            axis=1,
        )
    # MLX 0.32.5 has native blocked D512. Avoid the older oMLX full-width
    # masked fallback and its per-block host waits on measured prefixes.
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask="causal")


def _compact(cache, keys, values, output):
    """Keep the chronological suffix that the next cache update would retain."""
    from mlx_vlm.models.cache import RotatingKVCache

    if not (
        type(cache) is RotatingKVCache
        and cache.keep == 0
        and cache.max_size == 1024
        and cache.keys is keys
        and cache.values is values
        and cache._idx == keys.shape[2] > cache.max_size
    ):
        return output
    k = mx.contiguous(keys[:, :, -cache.max_size :])
    v = mx.contiguous(values[:, :, -cache.max_size :])
    # The caller still attends to the full interval. Schedule the copies before
    # the next layer so that each larger backing allocation can be released.
    result = mx.depends(output, [k, v])
    cache.keys, cache.values = k, v
    cache._idx = cache.max_size
    return result


def apply_gemma4_window_prefill(model):
    if not is_m1_ultra() or mx.__version__ not in ("0.32.5", "0.33.0"):
        return
    from mlx_vlm.models.gemma4 import language

    backbone = model.language_model.model
    if type(backbone) is not language.Gemma4TextModel or not _bounded(backbone) or not _ready():
        return
    backbone._omlx_window_ready = True
    original = language.scaled_dot_product_attention
    if getattr(original, "_omlx_window", False):
        return
    make_masks = language.Gemma4TextModel._make_masks

    def masks(self, h, cache, mm_token_type_ids=None):
        result = make_masks(self, h, cache, mm_token_type_ids)
        _state.mask = None
        # Validate once per fresh internal mask shared by the sliding layers.
        if (
            mm_token_type_ids is None
            and getattr(self, "_omlx_window_ready", False)
            and getattr(language.scaled_dot_product_attention, "_omlx_window", False)
            and h.ndim == 3
            and h.shape[0] == 1
            and 768 <= h.shape[1] <= 2048
            and h.shape[2] == 5376
            and h.dtype == mx.float16
            and is_m1_ultra()
            and result
            and isinstance(result[0], mx.array)
            and result[0].ndim == 2
        ):
            m, s = result[0].shape
            if m == h.shape[1] and s > 1024 and s - m in (0, 1023) and _matches(result[0], m, s):
                _state.mask = weakref.ref(result[0])
        return result

    def attention(queries, keys, values, cache, scale, mask, sinks=None):
        ref = getattr(_state, "mask", None)
        if (
            ref is not None
            and ref() is not None
            and isinstance(mask, str)
            and mask == "causal"
            and sinks is None
            and scale == 1.0
            and queries.shape in ((1, 32, 2048, 512), (1, 32, 2047, 512))
            and isinstance(keys, mx.array)
            and isinstance(values, mx.array)
            and keys.ndim == 4
            and 32768 <= keys.shape[2] <= 260096
            and (keys.shape[2] - queries.shape[2]) % 2048 == 0
            and keys.shape == values.shape == (1, 4, keys.shape[2], 512)
            and queries.dtype == keys.dtype == values.dtype == mx.float16
            and is_m1_ultra()
        ):
            return _global(queries, keys, values)
        if (
            ref is not None
            and mask is not None
            and ref() is mask
            and sinks is None
            and scale == 1.0
            and queries.shape == (1, 32, mask.shape[0], 256)
            and isinstance(keys, mx.array)
            and isinstance(values, mx.array)
            and keys.shape == values.shape == (1, 16, mask.shape[1], 256)
            and queries.dtype == keys.dtype == values.dtype == mx.float16
            and is_m1_ultra()
        ):
            try:
                return _compact(cache, keys, values, _window(queries, keys, values))
            except (RuntimeError, ValueError):
                _state.mask = None
                logger.debug("Window kernel unavailable; using MLX SDPA", exc_info=True)
        return attention._omlx_fallback(
            queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks
        )

    attention._omlx_fallback = original
    attention._omlx_window = True
    masks._omlx_window = True
    if not getattr(make_masks, "_omlx_window", False):
        language.Gemma4TextModel._make_masks = masks
    language.scaled_dot_product_attention = attention
