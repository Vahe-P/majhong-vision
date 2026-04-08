"""数据类型定义"""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class ProcessedRecord:
    """处理后的单条记录"""
    game_id: str
    step: int
    player_id: int
    
    # 特征数据
    hand: List[int]           # 手牌 tile_type 列表
    melds_self: List[List[int]]   # 自己的明牌
    melds_left: List[List[int]]   # 左侧玩家明牌
    melds_right: List[List[int]]  # 右侧玩家明牌
    discards_self: List[int]      # 自己的弃牌
    discards_left: List[int]      # 左侧玩家弃牌
    discards_right: List[int]     # 右侧玩家弃牌
    godtile: int              # 财神 tile_type
    
    # 动作标签
    action_id: int            # 动作ID (0-43)
    action_tile: Optional[int]  # 动作涉及的牌（出牌时使用）
    
    # 原始数据
    raw_action_type: str
