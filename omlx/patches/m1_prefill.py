# SPDX-License-Identifier: Apache-2.0
"""Dense Q8 prefill for measured M1 Ultra FP16 projections."""

import mlx.core as mx

from omlx.utils.hardware import is_m1_ultra

MIN_ROWS = 1535
_SHAPES = {(2048, 8192), (2048, 4096), (4096, 2048), (256, 8192)}


def project(linear, x):
    """Return None for other shapes, including short tails and decode."""
    if not (
        x.ndim == 3
        and x.shape[0] == 1
        and MIN_ROWS <= x.shape[1] <= 4096
        and x.dtype == mx.float16
        and linear.bits == 8
        and linear.group_size == 64
        and linear.mode == "affine"
        and "bias" not in linear
        and linear.weight.ndim == 2
        and (x.shape[-1], linear.weight.shape[0]) in _SHAPES
        and linear.weight.shape[1] * 4 == x.shape[-1]
        and linear.scales.dtype == mx.float16
        and linear.get("biases") is not None
        and linear.biases.dtype == mx.float16
        and is_m1_ultra()
    ):
        return None
    # Reuse the unpacked weights across all rows of this chunk only.
    weight = mx.dequantize(
        linear.weight, linear.scales, linear.biases, bits=8, group_size=64
    )
    return x @ weight.T
