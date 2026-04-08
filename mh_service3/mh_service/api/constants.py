"""常量定义：牌面映射等"""

from typing import Dict

# 万子 (D = 大写，表示万) 0-8
# 条子 (B = 条) 9-17  
# 筒子 (C = 筒) 18-26
# 风牌 27-30: 东(EW) 南(SW) 西(WW) 北(NW)
# 箭牌 31-33: 红中(RD) 发财(GD) 白板(WD)

TILE_STR_TO_TYPE: Dict[str, int] = {
    # 万子 0-8
    "1D": 0, "2D": 1, "3D": 2, "4D": 3, "5D": 4,
    "6D": 5, "7D": 6, "8D": 7, "9D": 8,
    # 条子 9-17
    "1B": 9, "2B": 10, "3B": 11, "4B": 12, "5B": 13,
    "6B": 14, "7B": 15, "8B": 16, "9B": 17,
    # 筒子 18-26
    "1C": 18, "2C": 19, "3C": 20, "4C": 21, "5C": 22,
    "6C": 23, "7C": 24, "8C": 25, "9C": 26,
    # 风牌 27-30
    "EW": 27, "SW": 28, "WW": 29, "NW": 30,
    # 箭牌 31-33
    "RD": 31, "GD": 32, "WD": 33,
}

# 反向映射
TILE_TYPE_TO_STR: Dict[int, str] = {v: k for k, v in TILE_STR_TO_TYPE.items()}

# 牌相关常量
NUM_TILE_TYPES = 34  # 牌的种类数
MAX_TILES_PER_TYPE = 4  # 每种牌最多4张
EMPTY_TILE = 34  # 空牌标记（用于填充不足4张的情况）
NUM_OUTPUT_CLASSES = 35  # 35类（34种牌 + 1个空）
