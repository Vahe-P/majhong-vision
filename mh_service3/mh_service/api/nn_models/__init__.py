"""模型模块：包含分动作的独立模型"""

from .base import ResBlock
from .discard_model import DiscardModel
from .furo_model import FuroModel, FuroBinaryModel, NUM_TILE_TYPES, EMPTY_TILE, NUM_OUTPUT_CLASSES
from .hu_model import HuModel

__all__ = [
    'ResBlock',
    'DiscardModel',
    'FuroModel',
    'FuroBinaryModel',
    'HuModel',
    'NUM_TILE_TYPES',
    'EMPTY_TILE',
    'NUM_OUTPUT_CLASSES',
]
