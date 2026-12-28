from omlx.model_settings import QWEN4_EXP_MODEL_TYPES

from ..base import install_auto_processor_patch
from .config import ModelConfig, TextConfig, VisionConfig
from .language import LanguageModel
from .processing import Qwen4Processor
from .qwen4_exp import Model
from .vision import VisionModel

install_auto_processor_patch(QWEN4_EXP_MODEL_TYPES, Qwen4Processor)

__all__ = [
    "LanguageModel",
    "Model",
    "ModelConfig",
    "TextConfig",
    "VisionConfig",
    "VisionModel",
]
