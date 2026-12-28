# SPDX-License-Identifier: Apache-2.0
"""Expand 64x64 affine tiles directly into the transposed FP16 GEMM layout."""

from functools import cache

import mlx.core as mx


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="gemma_affine_transpose",
        input_names=["weight", "scales", "biases"],
        output_names=["out"],
        source=r"""
            threadgroup half4 tile[64 * 17];
            uint tid = thread_position_in_threadgroup.x;
            uint n0 = threadgroup_position_in_grid.y * 64;
            uint k0 = threadgroup_position_in_grid.x * 64;
            uint r = tid / 8, c = (tid % 8) * 8;
            uint idx = (n0 + r) * K + k0 + c;
            half s = scales[idx / 64], b = biases[idx / 64];
            uint q[2];
            if (BITS == 6) {
                const device ushort* p = (const device ushort*)weight + (idx / 8) * 3;
                q[0] = uint(p[0]) | (uint(p[1]) << 16);
                q[1] = (uint(p[1]) >> 8) | (uint(p[2]) << 8);
            } else {
                q[0] = weight[idx / 4];
                q[1] = weight[idx / 4 + 1];
            }
            for (uint i = 0; i < 2; ++i) {
                uint4 codes = (uint4(q[i]) >> uint4(0, BITS, 2*BITS, 3*BITS))
                              & ((1u << BITS) - 1);
                tile[r * 17 + c / 4 + i] = half4(codes) * s + b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint row = tid % 64;
            for (uint i = 0; i < 2; ++i) {
                uint pack = tid / 64 + i * 8;
                half4 value = tile[row * 17 + pack];
                device half* dst = out + (k0 + pack * 4) * N + n0 + row;
                dst[0] = value.x;
                dst[N] = value.y;
                dst[2*N] = value.z;
                dst[3*N] = value.w;
            }
        """,
    )


def expand(weight, scales, biases, bits):
    n, groups = scales.shape
    k = groups * 64
    if not (
        bits in (6, 8)
        and n % 64 == 0
        and 0 < n * k < 2**32
        and weight.dtype == mx.uint32
        and scales.dtype == biases.dtype == mx.float16
        and weight.shape == (n, k * bits // 32)
        and scales.shape == biases.shape
    ):
        raise ValueError("Expected tiled affine FP16 weights")
    return _kernel()(
        inputs=[weight, scales, biases],
        template=[("BITS", bits), ("N", n), ("K", k)],
        grid=(512 * groups, n // 64, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(k, n)],
        output_dtypes=[mx.float16],
    )[0]


@cache
def ready():
    try:
        for bits in (6, 8):
            x = mx.sin(mx.arange(4096).reshape(64, 64).astype(mx.float32)).astype(mx.float16)
            w, s, b = mx.quantize(x, group_size=64, bits=bits)
            ref = mx.dequantize(w, s, b, group_size=64, bits=bits).T
            got = expand(w, s, b, bits)
            if not mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item():
                return False
    except (RuntimeError, ValueError):
        return False
    return True
