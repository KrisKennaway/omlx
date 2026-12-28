# SPDX-License-Identifier: Apache-2.0
"""Chronological FP32 top-512 for long Qwen4 index rows on M1 Ultra."""

import logging
from functools import cache

import mlx.core as mx

from omlx.utils.hardware import is_m1_ultra

_proven = False
_failed = False

_HEADER = r"""
inline uint ordered_score(float score) {
    uint bits = as_type<uint>(score);
    if ((bits & 0x7fffffffu) == 0) bits = 0;
    return bits >> 31 ? ~bits : bits ^ 0x80000000u;
}
"""

_SOURCE = r"""
    uint tid = thread_index_in_threadgroup;
    uint row = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint n = scores_shape[2];
    const device float* src = scores + size_t(row) * n;
    threadgroup atomic_uint hist[256];
    threadgroup uint sums[8], ties[8];
    threadgroup uint prefix, greater, equal;
    if (tid == 0) {
        prefix = 0;
        greater = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint p = prefix, skip = greater;
        uint mask = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
        for (uint i = tid; i < n; i += 256) {
            uint key = ordered_score(src[i]);
            if ((key & mask) == p) {
                atomic_fetch_add_explicit(
                    &hist[(key >> shift) & 255], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint count = atomic_load_explicit(&hist[255 - tid], memory_order_relaxed);
        uint start = simd_prefix_exclusive_sum(count);
        if (lane == 31) sums[sg] = start + count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < sg; i++) start += sums[i];
        start += skip;
        if (start < 512 && start + count >= 512) {
            prefix = p | ((255 - tid) << shift);
            greater = start;
            equal = count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // MLX keeps the highest indices at the cutoff, but QSA consumes
    // the surviving indices in ascending order.
    uint discard = greater + equal - 512;
    uint span = ((n + 255) / 256) * 32;
    uint begin = span * sg, end = min(n, begin + span);
    uint ng = 0, ne = 0;
    for (uint i = begin + lane; i < end; i += 32) {
        uint key = ordered_score(src[i]);
        ng += uint(key > prefix);
        ne += uint(key == prefix);
    }
    uint g = simd_sum(ng), e = simd_sum(ne);
    if (lane == 0) {
        sums[sg] = g;
        ties[sg] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    g = 0;
    e = 0;
    for (uint i = 0; i < sg; i++) {
        g += sums[i];
        e += ties[i];
    }
    for (uint base = begin; base < end; base += 32) {
        uint i = base + lane;
        uint key = i < n ? ordered_score(src[i]) : 0;
        uint gt = uint(key > prefix), eq = uint(key == prefix);
        uint rank_g = g + simd_prefix_exclusive_sum(gt);
        uint rank_e = e + simd_prefix_exclusive_sum(eq);
        if (i < n && (gt || (eq && rank_e >= discard))) {
            out[row * 512 + rank_g + max(rank_e, discard) - discard] = i;
        }
        g += simd_sum(gt);
        e += simd_sum(eq);
    }
"""


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="m1_qsa_top512",
        input_names=["scores"],
        output_names=["out"],
        header=_HEADER,
        source=_SOURCE,
    )


def select(scores: mx.array) -> mx.array | None:
    """Select from validated batch-one QSA scores with a 512-block budget."""
    global _proven, _failed
    _, rows, blocks = scores.shape
    if _failed or rows < 256 or not 8192 < blocks <= 65536 or not is_m1_ultra():
        return None
    try:
        indices = _kernel()(
            inputs=[scores],
            grid=(256, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, rows, 512)],
            output_dtypes=[mx.int32],
        )[0]
        if not _proven:
            mx.eval(indices)
            _proven = True
        return indices
    except RuntimeError as error:
        _failed = True
        logging.getLogger(__name__).warning("M1 Ultra QSA top-k failed: %s", error)
        return None
