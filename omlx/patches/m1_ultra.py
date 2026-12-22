# SPDX-License-Identifier: Apache-2.0
"""Device selection for M1 Ultra Metal kernels."""

from functools import cache

import mlx.core as mx


@cache
def is_m1_ultra() -> bool:
    """Return whether MLX is using the M1 Ultra GPU architecture."""
    return mx.metal.is_available() and mx.device_info().get("architecture") == "applegpu_g13d"
