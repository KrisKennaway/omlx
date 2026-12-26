# SPDX-License-Identifier: Apache-2.0
"""M1 Ultra FP16 prefill for Gemma 4's 31B dense language layers."""

import mlx.core as mx
import mlx.nn as nn

from ..utils.hardware import is_m1_ultra


def _supported(p, inputs, outputs):
    return (
        type(p) is nn.QuantizedLinear
        and p.bits in (6, 8)
        and p.mode == "affine"
        and p.group_size == 64
        and "bias" not in p
        and p.weight.dtype == mx.uint32
        and p.weight.shape == (outputs, inputs * p.bits // 32)
        and p.scales.dtype == mx.float16
        and p.get("biases") is not None
        and p.biases.dtype == mx.float16
        and p.scales.shape == p.biases.shape == (outputs, inputs // 64)
    )


def _expand(p):
    return mx.dequantize(
        p.weight, p.scales, p.biases, group_size=p.group_size, bits=p.bits, mode=p.mode
    )


def _project_up(p, x):
    # Put the wide dimension on the left for the two expanding projections.
    return mx.contiguous((_expand(p) @ x[0].T).T)[None]


class _AttentionLinear(nn.QuantizedLinear):
    def __call__(self, x):
        if not (
            x.ndim == 3
            and x.shape[0] == 1
            and x.shape[1] in (2047, 2048)
            and x.dtype == mx.float16
            and self.scales.dtype == self.biases.dtype == mx.float16
            and is_m1_ultra()
        ):
            return super().__call__(x)
        outputs = self.weight.shape[0]
        if outputs == 5376:
            return x @ mx.contiguous(_expand(self).T)
        if outputs in (8192, 16384):
            return _project_up(self, x)
        return x @ _expand(self).T


def apply_gemma4_attention_prefill(model):
    if not is_m1_ultra():
        return
    backbone = getattr(getattr(model, "language_model", None), "model", None)
    layers = getattr(backbone, "layers", ())
    if len(layers) != 60:
        return
    for layer in layers:
        attn = layer.self_attn
        for name, sizes in (
            ("q_proj", ((5376, 8192), (5376, 16384))),
            ("k_proj", ((5376, 4096), (5376, 2048))),
            ("v_proj", ((5376, 4096),)),
            ("o_proj", ((8192, 5376), (16384, 5376))),
        ):
            p = getattr(attn, name, None)
            if any(_supported(p, inputs, outputs) for inputs, outputs in sizes):
                p.__class__ = _AttentionLinear


def apply_gemma4_dense_prefill_patch():
    if not is_m1_ultra():
        return
    from mlx_vlm.models.gemma4 import language

    original = language.MLP.__call__
    if getattr(original, "_omlx_dense_prefill", False):
        return

    def forward(self, x):
        if not (
            x.shape in ((1, 2047, 5376), (1, 2048, 5376))
            and x.dtype == mx.float16
            and is_m1_ultra()
            and _supported(self.gate_proj, 5376, 21504)
            and _supported(self.up_proj, 5376, 21504)
            and _supported(self.down_proj, 21504, 5376)
        ):
            return original(self, x)
        # Expand only for this chunk. A contiguous transposed right operand
        # is faster for the contracting projection than the up layout.
        h = language.geglu(_project_up(self.gate_proj, x), _project_up(self.up_proj, x))
        return h @ mx.contiguous(_expand(self.down_proj).T)

    forward._omlx_dense_prefill = True
    language.MLP.__call__ = forward
