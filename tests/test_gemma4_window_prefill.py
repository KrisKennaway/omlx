import mlx.core as mx
import pytest
from types import SimpleNamespace

from omlx.patches import gemma4_window_prefill as window


@pytest.mark.parametrize(
    "m,s",
    [(768, 1791), (1025, 1025), (1281, 2304), (1537, 1537), (1793, 2816),
     (2047, 2047), (2048, 2048), (2047, 3070), (2048, 3071)],
)
def test_window_bits(m, s):
    if not window.is_m1_ultra() or mx.__version__ not in ("0.32.5", "0.33.0"):
        pytest.skip("M1 Ultra with a supported MLX version only")
    q = mx.random.normal((1, 32, m, 256), key=mx.random.key(1)).astype(mx.float16)
    k = mx.random.normal((1, 16, s, 256), key=mx.random.key(2)).astype(mx.float16)
    v = mx.random.normal((1, 16, s, 256), key=mx.random.key(3)).astype(mx.float16)
    delta = mx.arange(s - m, s)[:, None] - mx.arange(s)[None, :]
    mask = (delta >= 0) & (delta < 1024)
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=mask)
    got = window._window(q, k, v)
    assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item()


def test_mask_excludes_padding_and_overlays():
    delta = mx.arange(1023, 3071)[:, None] - mx.arange(3071)[None, :]
    mask = (delta >= 0) & (delta < 1024)
    assert window._matches(mask, 2048, 3071)
    assert not window._matches(mask & (delta != 1023), 2048, 3071)
    assert not window._matches(mask | (delta == -1), 2048, 3071)
    assert not window._matches("causal", 2048, 3071)


@pytest.mark.parametrize("rows", [127, 128])
def test_global_head_pairs_preserve_attention_bits(rows):
    if not window.is_m1_ultra() or mx.__version__ not in ("0.32.5", "0.33.0"):
        pytest.skip("M1 Ultra with a supported MLX version only")
    from omlx.patches.qwen35_fa256_attention import _m1_chunked_sdpa

    q = mx.random.normal((1, 32, rows, 512), key=mx.random.key(13)).astype(mx.float16)
    k = mx.random.normal((1, 4, 51200, 512), key=mx.random.key(14)).astype(mx.float16)
    v = mx.random.normal((1, 4, 51200, 512), key=mx.random.key(15)).astype(mx.float16)
    ref = _m1_chunked_sdpa(q, k, v, 1.0, 64)
    actual = window._global(q, k, v)
    assert mx.array_equal(ref.view(mx.uint16), actual.view(mx.uint16)).item()


@pytest.mark.parametrize("next_rows", [1, 7, 2048])
def test_compact_preserves_next_update_and_snapshot(next_rows):
    from mlx_vlm.models.cache import RotatingKVCache

    full, compact = RotatingKVCache(1024), RotatingKVCache(1024)
    for step in (1, 2):
        t = mx.random.normal((1, 2, 2048, 8), key=mx.random.key(step)).astype(mx.float16)
        a, b = full.update_and_fetch(t, -t)
        k, v = compact.update_and_fetch(t, -t)
        out = window._compact(compact, k, v, k + v)
        assert mx.array_equal(out, a + b).item()
        assert compact.offset == full.offset
        assert compact._idx == compact.keys.shape[2] == 1024
    restored = RotatingKVCache(1024)
    restored.prefix_cache_restore(compact.prefix_cache_snapshot())
    tail = t[:, :, :next_rows]
    expected = full.update_and_fetch(tail, -tail)
    actual = restored.update_and_fetch(tail, -tail)
    assert restored.meta_state == full.meta_state
    for a, b in zip(expected, actual):
        assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()


def test_preflight_evaluation_failure(monkeypatch):
    def fail(*args):
        raise RuntimeError("kernel evaluation failed")

    monkeypatch.setattr(window, "_kernel", lambda: lambda **kw: [mx.zeros((1, 1280))])
    monkeypatch.setattr(mx, "array_equal", fail)
    assert not window._ready.__wrapped__()


def test_reject_excessive_score_bound():
    norm = SimpleNamespace(weight=mx.array([16.0]))
    attn = SimpleNamespace(is_sliding=True, head_dim=256, is_kv_shared_layer=False,
                           q_norm=norm, k_norm=norm)
    layers = [SimpleNamespace(self_attn=attn)] * 50
    layers += [SimpleNamespace(self_attn=SimpleNamespace(is_sliding=False))] * 10
    assert not window._bounded(SimpleNamespace(layers=layers, window_size=1024))


def test_reinstallation_and_packed_fallback(monkeypatch):
    from mlx_vlm.models.gemma4 import language

    class Backbone:
        def _make_masks(self, *args):
            return []

    model = SimpleNamespace(language_model=SimpleNamespace(model=Backbone()))
    monkeypatch.setattr(language, "Gemma4TextModel", Backbone)
    monkeypatch.setattr(window, "_bounded", lambda m: True)
    monkeypatch.setattr(window, "_ready", lambda: True)
    monkeypatch.setattr(window, "is_m1_ultra", lambda: True)
    monkeypatch.setattr(mx, "__version__", "0.32.5")
    monkeypatch.setattr(language, "scaled_dot_product_attention", lambda *a, **kw: 1)
    window.apply_gemma4_window_prefill(model)
    masks = Backbone._make_masks
    wrapper = language.scaled_dot_product_attention
    window.apply_gemma4_window_prefill(model)
    assert wrapper is language.scaled_dot_product_attention
    wrapper._omlx_fallback = lambda *a, **kw: 2
    mask = mx.zeros((2048, 2048), mx.bool_)
    monkeypatch.setattr(window._state, "mask", lambda: mask, raising=False)
    q = mx.zeros((1, 32, 2048, 256), mx.float16)
    assert wrapper(q, (), (), None, 1.0, mask) == 2
    language.scaled_dot_product_attention = lambda *a, **kw: 3
    window.apply_gemma4_window_prefill(model)
    assert Backbone._make_masks is masks
    assert language.scaled_dot_product_attention(q, (), (), None, 1.0, mask) == 3
