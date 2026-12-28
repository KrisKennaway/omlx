# SPDX-License-Identifier: Apache-2.0
"""Qwen4 single-image patch packing for the M1 Ultra."""

import mlx.core as mx
import numpy as np
from PIL import Image

from omlx.utils.hardware import is_m1_ultra

from ..qwen3_vl.processing_qwen3_vl import Qwen3VLImageProcessor, Qwen3VLProcessor


class _ImageProcessor(Qwen3VLImageProcessor):
    def __call__(self, images, **kwargs):
        if (
            not isinstance(images, (list, tuple))
            or len(images) != 1
            or not isinstance(images[0], Image.Image)
            or images[0].mode != "RGB"
            or kwargs
            or (self.patch_size, self.merge_size, self.temporal_patch_size)
            != (16, 2, 2)
            or not self.do_normalize
            or not self.do_rescale
            or self.image_mean != [0.5] * 3
            or self.image_std != [0.5] * 3
            or not is_m1_ultra()
        ):
            return super().__call__(images, **kwargs)
        image = images[0]
        h, w = self._resolved_size(image.height, image.width)
        if image.size != (w, h):
            image = image.resize((w, h), Image.Resampling.BICUBIC)
        # Build the lookup in NumPy to preserve the processor's FP32 rounding.
        table = np.arange(256, dtype=np.float32) * self.rescale_factor
        table = (table - np.float32(0.5)) / np.float32(0.5)
        rgb = mx.array(np.asarray(image))
        pixels = mx.take(mx.array(table), rgb)
        tiles = pixels.reshape(h // 32, 2, 16, w // 32, 2, 16, 3)
        tiles = tiles.transpose(0, 3, 1, 4, 6, 2, 5)
        patches = mx.broadcast_to(
            tiles[..., None, :, :], (*tiles.shape[:-2], 2, 16, 16)
        )
        return {
            "pixel_values": patches.reshape(-1, 1536),
            "image_grid_thw": np.array([[1, h // 16, w // 16]], dtype=np.int64),
        }


class Qwen4Processor(Qwen3VLProcessor):
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        processor = super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        if type(processor.image_processor) is Qwen3VLImageProcessor and is_m1_ultra():
            processor.image_processor = _ImageProcessor(
                **vars(processor.image_processor)
            )
        return processor
