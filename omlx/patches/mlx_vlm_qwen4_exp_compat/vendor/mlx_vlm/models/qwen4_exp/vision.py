"""Qwen4 vision compatibility bridge for the pinned mlx-vlm revision.

The ``VisionModel.__call__`` implementation below follows mlx-vlm commit
``1249c7d`` (PR #1982) and is used under mlx-vlm's MIT license:

Copyright © 2025 Prince Canuma

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import mlx.core as mx
import mlx.nn as nn

from omlx.utils.hardware import is_m1_ultra

from ..qwen3_vl import VisionModel as Qwen3VLVisionModel
from ..qwen3_vl.vision import apply_rotary_pos_emb_vision


@mx.compile
def _prepare_qkv(projected, rotary):
    q, k, v = mx.split(projected.reshape(-1, 3, 16, 72).transpose(1, 0, 2, 3), 3)
    q = apply_rotary_pos_emb_vision(q[None], rotary)[0]
    k = apply_rotary_pos_emb_vision(k[None], rotary)[0]
    return tuple(x.transpose(0, 2, 1, 3) for x in (q, k, v))


@mx.compile
def _residual_mlp(x, norm_weight, norm_bias, eps, up, up_bias, down, down_bias):
    h = mx.fast.layer_norm(x, norm_weight, norm_bias, eps)
    h = mx.addmm(up_bias, h, up.T)
    return x + mx.addmm(down_bias, nn.gelu_approx(h), down.T)


_HEAD_MAJOR_MIN_PATCHES = 62500


def _single_image_block(block, x, rotary):
    attn = block.attn
    q, k, v = _prepare_qkv(attn.qkv(block.norm1(x)), rotary)
    if x.shape[0] >= _HEAD_MAJOR_MIN_PATCHES:
        # At 16 MP, repeated attention reads outweigh a single layout copy.
        # Packing V also releases its reference to the interleaved projection.
        q, k, v = mx.contiguous(q), mx.contiguous(k), mx.contiguous(v)
    y = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale)
    x = x + attn.proj(y.transpose(0, 2, 1, 3).reshape(x.shape))
    up, down = block.mlp.linear_fc1, block.mlp.linear_fc2
    if type(up) is nn.Linear and type(down) is nn.Linear:
        norm = block.norm2
        return _residual_mlp(
            x, norm.weight, norm.bias, norm.eps, up.weight, up.bias, down.weight, down.bias
        )
    return x + block.mlp(block.norm2(x))


def _position_grid(tower, height, width):
    last = tower.num_grid_per_side - 1

    def neighbors(length):
        coord = mx.linspace(0, last, length)
        lo = coord.astype(mx.int32)
        fraction = coord - lo.astype(mx.float32)
        return (lo, 1 - fraction), (mx.minimum(lo + 1, last), fraction)

    rows, cols = neighbors(height), neighbors(width)
    corners = []
    for i, row_weight in rows:
        for j, col_weight in cols:
            tile = tower.pos_embed(i[:, None] * tower.num_grid_per_side + j[None, :])
            weight = row_weight[:, None] * col_weight[None, :]
            corners.append(tile * weight.astype(tile.dtype)[..., None])
    grid = sum(corners[1:], corners[0])
    grid = grid.reshape(height // 2, 2, width // 2, 2, -1)
    return grid.transpose(0, 2, 1, 3, 4).reshape(height * width, -1)


class VisionModel(Qwen3VLVisionModel):
    def __init__(self, config):
        # The pinned qwen3_vl tower predates the qwen4_exp type aliases; its
        # graph is otherwise the same published ViT used by Flash Next.
        original_type = config.model_type
        config.model_type = "qwen3_5_moe_vision"
        try:
            super().__init__(config)
        finally:
            config.model_type = original_type
        self.model_type = original_type

    def __call__(
        self,
        hidden_states: mx.array,
        grid_thw: mx.array,
        **kwargs,
    ) -> mx.array:
        """Encode Qwen4 images and videos with per-frame attention boundaries."""
        del kwargs

        proj = getattr(self.patch_embed, "proj", None)
        if (
            type(proj) is nn.Conv3d
            and hidden_states.dtype == mx.float16
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == 1536
            and 1024 <= hidden_states.shape[0] <= 65536
            and grid_thw.shape[0] == 1
            and self.spatial_merge_size == 2
            and proj.weight.shape == (1152, 2, 16, 16, 3)
            and proj.weight.dtype == mx.float16
            and "bias" in proj
            and is_m1_ultra()
            and int(grid_thw[0, 0]) == 1
        ):
            _, h, w = grid_thw[0].tolist()
            pixels = hidden_states.reshape(-1, 3, 512).transpose(0, 2, 1)
            # Conv3d rounds to FP16 before adding the bias. addmm would fuse it.
            patches = pixels.reshape(-1, 1536) @ proj.weight.reshape(1152, 1536).T
            hidden_states = (patches + proj.bias) + _position_grid(self, h, w)
            del patches, pixels
        else:
            hidden_states = self.patch_embed(hidden_states)
            hidden_states = hidden_states + self.fast_pos_embed_interpolate(grid_thw)
        rotary_pos_emb = self.rot_pos_emb(grid_thw)

        seq_len = hidden_states.shape[0]
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)

        # Attention must not span separate images or temporal patches.
        if (
            hidden_states.dtype == mx.float16
            and self.config.num_heads == 16
            and self.config.hidden_size == 1152
            and not self.deepstack_visual_indexes
            and 1024 <= seq_len <= 65536
            and grid_thw.shape[0] == 1
            and int(grid_thw[0, 0]) == 1
            and is_m1_ultra()
        ):
            for block in self.blocks:
                hidden_states = _single_image_block(
                    block, hidden_states, rotary_pos_emb
                )
            return self.merger(hidden_states), []

        cu_seqlens = []
        for i in range(grid_thw.shape[0]):
            spatial_seq_len = grid_thw[i, 1] * grid_thw[i, 2]
            temporal_patches = int(grid_thw[i, 0])
            cu_seqlens.append(mx.repeat(spatial_seq_len, temporal_patches))

        cu_seqlens = mx.concatenate(cu_seqlens)
        cu_seqlens = mx.cumsum(cu_seqlens.astype(mx.int32), axis=0)
        cu_seqlens = mx.pad(
            cu_seqlens,
            (1, 0),
            mode="constant",
            constant_values=0,
        )

        deepstack_feature_lists = []
        for layer_num, block in enumerate(self.blocks):
            hidden_states = block(
                hidden_states,
                cu_seqlens=cu_seqlens,
                rotary_pos_emb=rotary_pos_emb,
            )
            if layer_num in self.deepstack_visual_indexes:
                deepstack_feature = self.deepstack_merger_list[
                    self.deepstack_visual_indexes.index(layer_num)
                ](hidden_states)
                deepstack_feature_lists.append(deepstack_feature)

        hidden_states = self.merger(hidden_states)
        return hidden_states, deepstack_feature_lists
