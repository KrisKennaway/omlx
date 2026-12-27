import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches import gemma4_dense_prefill as patch


@pytest.mark.parametrize("bits", [6, 8])
def test_dense_projection_guards(bits):
    p = nn.QuantizedLinear(128, 256, bias=False, bits=bits, group_size=64)
    p.set_dtype(mx.float16)
    assert patch._supported(p, 128, 256)
    assert not patch._supported(p, 256, 128)
    p.set_dtype(mx.bfloat16)
    assert not patch._supported(p, 128, 256)


def test_fallback_and_idempotence(monkeypatch):
    from mlx_vlm.models.gemma4 import language

    marker = object()
    monkeypatch.setattr(language.MLP, "__call__", lambda self, x: marker)
    monkeypatch.setattr(patch, "is_m1_ultra", lambda: True)
    patch.apply_gemma4_dense_prefill_patch()
    patched = language.MLP.__call__
    patch.apply_gemma4_dense_prefill_patch()
    assert language.MLP.__call__ is patched
    for shape, dtype in (
        ((1, 1, 5376), mx.float16),
        ((1, 447, 5376), mx.float16),
        ((1, 2049, 5376), mx.float16),
        ((2, 2048, 5376), mx.float16),
        ((1, 2048, 5376), mx.bfloat16),
    ):
        assert patched(None, mx.zeros(shape, dtype)) is marker
    monkeypatch.setattr(patch, "is_m1_ultra", lambda: False)
    assert patched(None, mx.zeros((1, 2048, 5376), mx.float16)) is marker


@pytest.mark.parametrize("bits,rows", [(6, 2048), (8, 2047)])
def test_dense_projection_bits(bits, rows):
    if not patch.is_m1_ultra():
        pytest.skip("M1 Ultra only")
    for inputs, outputs in ((5376, 21504), (21504, 5376)):
        p = nn.QuantizedLinear(inputs, outputs, bias=False, bits=bits, group_size=64)
        p.set_dtype(mx.float16)
        x = mx.random.normal((1, rows, inputs), key=mx.random.key(45)).astype(mx.float16)
        expected = p(x)
        if inputs == 5376:
            actual = patch._project_up(p, x)
        else:
            actual = patch._project_down(p, x)
        assert mx.array_equal(expected.view(mx.uint16), actual.view(mx.uint16)).item()


def test_attention_linear_matches_prefill_and_decode():
    if not patch.is_m1_ultra():
        pytest.skip("M1 Ultra only")
    for inputs, outputs in ((5376, 8192), (5376, 2048), (8192, 5376)):
        p = nn.QuantizedLinear(inputs, outputs, bias=False, bits=6, group_size=64)
        p.set_dtype(mx.float16)
        x = mx.random.normal((1, 2048, inputs), key=mx.random.key(87)).astype(mx.float16)
        expected, decode = p(x), p(x[:, :1])
        p.__class__ = patch._AttentionLinear
        assert mx.array_equal(expected.view(mx.uint16), p(x).view(mx.uint16)).item()
        assert mx.array_equal(decode.view(mx.uint16), p(x[:, :1]).view(mx.uint16)).item()


@pytest.mark.parametrize("bits,rows", [(6, 448), (8, 767), (6, 768), (8, 1535)])
def test_real_mlp_tail_matches_stock(monkeypatch, bits, rows):
    from mlx_vlm.models.gemma4 import language

    if not patch.is_m1_ultra():
        pytest.skip("M1 Ultra only")
    monkeypatch.setattr(language.MLP, "__call__", language.MLP.__call__)
    patch.apply_gemma4_dense_prefill_patch()
    m = language.MLP.__new__(language.MLP)
    nn.Module.__init__(m)
    for name, inputs, outputs in (
        ("gate_proj", 5376, 21504),
        ("up_proj", 5376, 21504),
        ("down_proj", 21504, 5376),
    ):
        setattr(m, name, nn.QuantizedLinear(inputs, outputs, bias=False, bits=bits, group_size=64))
    m.set_dtype(mx.float16)
    x = mx.random.normal((1, rows, 5376), key=mx.random.key(63)).astype(mx.float16)
    ref = m.down_proj(language.geglu(m.gate_proj(x), m.up_proj(x)))
    calls = []
    down = patch._project_down

    def observe(p, h):
        calls.append(h.shape)
        return down(p, h)

    monkeypatch.setattr(patch, "_project_down", observe)
    assert mx.array_equal(m(x).view(mx.uint16), ref.view(mx.uint16)).item()
    assert calls == [(1, rows, 21504)]


@pytest.mark.parametrize("bits", [6, 8])
def test_transposed_affine_expansion(bits):
    if not patch.is_m1_ultra():
        pytest.skip("M1 Ultra only")
    assert patch.affine.ready()
    x = mx.random.normal((128, 192), key=mx.random.key(17)).astype(mx.float16)
    w, s, b = mx.quantize(x, group_size=64, bits=bits)
    ref = mx.dequantize(w, s, b, group_size=64, bits=bits).T
    got = patch.affine.expand(w, s, b, bits)
    assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item()
