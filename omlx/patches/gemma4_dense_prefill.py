# SPDX-License-Identifier: Apache-2.0
"""M1 Ultra FP16 prefill for Gemma 4's 31B dense language layers."""

import mlx.core as mx
import mlx.nn as nn

from ..utils.hardware import is_m1_ultra
from . import gemma4_affine_transpose as affine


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
            and 1023 <= x.shape[1] <= 2048
            and x.dtype == mx.float16
            and self.scales.dtype == self.biases.dtype == mx.float16
            and is_m1_ultra()
        ):
            return super().__call__(x)
        outputs = self.weight.shape[0]
        if outputs == 5376:
            if affine.ready():
                return x @ affine.expand(self.weight, self.scales, self.biases, self.bits)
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


def _project_down(p, h):
    # Split output channels, not the reduction axis. Keep the row guard:
    # smaller GEMMs can trigger split-K and change the result.
    if h.shape[1] <= 1024 and affine.ready():
        return h @ affine.expand(p.weight, p.scales, p.biases, p.bits)
    halves = zip(*(mx.split(t, 2, axis=0) for t in (p.weight, p.scales, p.biases)))
    outputs = []
    for weight, scales, biases in halves:
        if affine.ready():
            rhs = affine.expand(weight, scales, biases, p.bits)
        else:
            rhs = mx.contiguous(mx.dequantize(
                weight, scales, biases, group_size=p.group_size, bits=p.bits, mode=p.mode
            ).T)
        outputs.append(h @ rhs)
    return mx.concatenate(outputs, axis=-1)


def _up_halves(p, t):
    for w, s, b in zip(*(mx.split(a, 2, axis=0) for a in (p.weight, p.scales, p.biases))):
        yield mx.dequantize(w, s, b, group_size=64, bits=p.bits) @ t


def apply_gemma4_dense_prefill_patch():
    if not is_m1_ultra():
        return
    from mlx_vlm.models.gemma4 import language

    affine.ready()
    original = language.MLP.__call__
    if getattr(original, "_omlx_dense_prefill", False):
        return

    def forward(self, x):
        if not (
            x.ndim == 3
            and x.shape[0] == 1
            and 448 <= x.shape[1] <= 2048
            and x.shape[2] == 5376
            and x.dtype == mx.float16
            and is_m1_ultra()
            and (x.shape[1] >= 768 or affine.ready())
            and _supported(self.gate_proj, 5376, 21504)
            and _supported(self.up_proj, 5376, 21504)
            and _supported(self.down_proj, 21504, 5376)
        ):
            return original(self, x)
        # Run pointwise GeGLU before transposing, so only one copy is needed.
        t = x[0].T
        if x.shape[1] < 768:
            # At short lengths the full expansion buffers dominate peak memory.
            halves = zip(_up_halves(self.gate_proj, t), _up_halves(self.up_proj, t))
            h = mx.concatenate([language.geglu(g, u) for g, u in halves])
        else:
            h = language.geglu(_expand(self.gate_proj) @ t, _expand(self.up_proj) @ t)
        return _project_down(self.down_proj, mx.contiguous(h.T)[None])

    forward._omlx_dense_prefill = True
    language.MLP.__call__ = forward
