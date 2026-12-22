# SPDX-License-Identifier: Apache-2.0
"""Device selection for M1 Ultra Metal kernels."""

from functools import cache

import mlx.core as mx


@cache
def _gpu_is_m1_ultra() -> bool:
    return (
        mx.metal.is_available()
        and mx.device_info(mx.gpu)["architecture"] == "applegpu_g13d"
    )


def is_m1_ultra() -> bool:
    """Return whether the current MLX device is an M1 Ultra GPU."""
    return mx.default_device() == mx.gpu and _gpu_is_m1_ultra()
