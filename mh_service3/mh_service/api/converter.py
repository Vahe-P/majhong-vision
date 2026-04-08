"""请求数据转换器：将API请求转换为模型输入格式"""

import logging
from typing import Dict, List, Optional, Any, TYPE_CHECKING

import numpy as np

from .constants import TILE_STR_TO_TYPE, TILE_TYPE_TO_STR
from .data_types import ProcessedRecord
from .feature_encoder import ConvFeatureEncoder, ConvFeatureConfig

if TYPE_CHECKING:
    from .models import DecisionRequest, Meld

logger = logging.getLogger(__name__)


class RequestConverter:
    """
    请求数据转换器
    
    将API请求JSON转换为模型可用的格式
    """
    
    def __init__(self):
        """初始化转换器"""
        self.feature_encoder = ConvFeatureEncoder(ConvFeatureConfig())
    
    def convert_tile_str(self, tile_str: str) -> int:
        """
        将牌面字符串转换为tile_type索引
        
        Args:
            tile_str: 牌面字符串，如 "1D", "EW", "RD"
            
        Returns:
            tile_type索引 (0-33)，无效牌返回 -1
        """
        return TILE_STR_TO_TYPE.get(tile_str, -1)
    
    def convert_tile_type(self, tile_type: int) -> str:
        """
        将tile_type索引转换为牌面字符串
        
        Args:
            tile_type: 牌面索引 (0-33)
            
        Returns:
            牌面字符串，如 "1D", "EW"
        """
        return TILE_TYPE_TO_STR.get(tile_type, "")
    
    def parse_hand(self, hand: List[str]) -> List[int]:
        """
        解析手牌
        
        Args:
            hand: 手牌字符串列表
            
        Returns:
            手牌tile_type列表
        """
        return [self.convert_tile_str(t) for t in hand if self.convert_tile_str(t) >= 0]
    
    def parse_melds(self, melds: List['Meld']) -> List[List[int]]:
        """
        解析鸣牌
        
        Args:
            melds: 鸣牌对象列表
            
        Returns:
            鸣牌组列表，每组是tile_type列表
        """
        result = []
        for meld in melds:
            tiles = [self.convert_tile_str(t) for t in meld.tiles if self.convert_tile_str(t) >= 0]
            if tiles:
                result.append(tiles)
        return result
    
    def parse_discards(self, discards: List[str]) -> List[int]:
        """
        解析弃牌
        
        Args:
            discards: 弃牌字符串列表
            
        Returns:
            弃牌tile_type列表
        """
        return [self.convert_tile_str(t) for t in discards if self.convert_tile_str(t) >= 0]
    
    def get_player_positions(self, current_player: str, mode: str = "3p") -> Dict[str, str]:
        """
        获取玩家相对位置
        
        在3人麻将中：
        - 当前玩家是自己
        - 上家（左侧）是 (player_id + 2) % 3
        - 下家（右侧）是 (player_id + 1) % 3
        
        Args:
            current_player: 当前玩家ID，如 "P0", "P1", "P2"
            mode: 游戏模式，"2p" 或 "3p"
            
        Returns:
            位置映射字典 {"self": "P0", "left": "P2", "right": "P1"}
        """
        # 解析玩家ID
        player_id = int(current_player[1])  # "P0" -> 0
        
        if mode == "3p":
            num_players = 3
        else:
            num_players = 2
        
        left_id = (player_id + num_players - 1) % num_players  # 上家
        right_id = (player_id + 1) % num_players  # 下家
        
        return {
            "self": current_player,
            "left": f"P{left_id}",
            "right": f"P{right_id}",
        }
    
    def api_request_to_processed_record(
        self, 
        request: 'DecisionRequest'
    ) -> ProcessedRecord:
        """
        将API请求转换为ProcessedRecord
        
        Args:
            request: API请求对象
            
        Returns:
            ProcessedRecord对象
        """
        # 获取玩家位置
        positions = self.get_player_positions(
            request.current_player, 
            request.rule.mode
        )
        
        # 解析手牌
        hand = self.parse_hand(request.state.hand)
        
        # 解析自己的鸣牌
        melds_self = self.parse_melds(request.state.melds)
        
        # 解析其他玩家的鸣牌
        other_melds = request.state.other_melds
        melds_left = []
        melds_right = []
        
        if positions["left"] in other_melds:
            melds_left = self.parse_melds(other_melds[positions["left"]])
        if positions["right"] in other_melds:
            melds_right = self.parse_melds(other_melds[positions["right"]])
        
        # 解析弃牌
        discards = request.state.discards
        discards_self = self.parse_discards(discards.get(positions["self"], []))
        discards_left = self.parse_discards(discards.get(positions["left"], []))
        discards_right = self.parse_discards(discards.get(positions["right"], []))
        
        # 解析财神
        godtile = self.convert_tile_str(request.state.caisheng)
        
        # 创建ProcessedRecord
        return ProcessedRecord(
            game_id=request.game_id,
            step=request.turn_id,
            player_id=int(request.current_player[1]),
            hand=hand,
            melds_self=melds_self,
            melds_left=melds_left,
            melds_right=melds_right,
            discards_self=discards_self,
            discards_left=discards_left,
            discards_right=discards_right,
            godtile=godtile,
            action_id=0,  # 预测时不需要
            action_tile=None,
            raw_action_type="",
        )
    
    def encode_for_discard(self, request: 'DecisionRequest') -> np.ndarray:
        """
        为出牌模型编码特征
        
        Args:
            request: API请求对象
            
        Returns:
            特征张量 (channels, 34)
        """
        record = self.api_request_to_processed_record(request)
        return self.feature_encoder.encode_for_discard(record)
    
    def encode_for_furo(
        self, 
        request: 'DecisionRequest',
        trigger_tile: Optional[int] = None
    ) -> np.ndarray:
        """
        为副露模型编码特征
        
        Args:
            request: API请求对象
            trigger_tile: 触发牌的tile_type，None时从last_event获取
            
        Returns:
            特征张量 (channels, 34)
        """
        record = self.api_request_to_processed_record(request)
        
        # 获取触发牌
        if trigger_tile is None and request.last_event.tile:
            trigger_tile = self.convert_tile_str(request.last_event.tile)
        
        # 确定触发来源（0=上家，1=下家，2=自己摸牌）
        trigger_source = 0
        if request.last_event.type == "draw":
            trigger_source = 2  # 自摸
        elif request.last_event.player:
            positions = self.get_player_positions(
                request.current_player, 
                request.rule.mode
            )
            if request.last_event.player == positions["left"]:
                trigger_source = 0  # 上家
            elif request.last_event.player == positions["right"]:
                trigger_source = 1  # 下家
        
        return self.feature_encoder.encode_for_furo(
            record, 
            trigger_tile, 
            trigger_source
        )
    
    def encode_for_hu(
        self, 
        request: 'DecisionRequest',
        trigger_tile: Optional[int] = None
    ) -> np.ndarray:
        """
        为胡牌模型编码特征
        
        Args:
            request: API请求对象
            trigger_tile: 触发牌的tile_type，None时从last_event获取
            
        Returns:
            特征张量 (channels, 34)
        """
        record = self.api_request_to_processed_record(request)
        
        # 获取触发牌
        if trigger_tile is None and request.last_event.tile:
            trigger_tile = self.convert_tile_str(request.last_event.tile)
        
        # 判断是否自摸
        is_self_draw = request.last_event.type == "draw"
        
        return self.feature_encoder.encode_for_hu(
            record, 
            trigger_tile, 
            is_self_draw
        )
    
    def get_available_mask(self, request: 'DecisionRequest') -> np.ndarray:
        """
        获取可用牌掩码（手牌中存在的牌）
        
        Args:
            request: API请求对象
            
        Returns:
            掩码数组 (34,)，1表示可出，0表示不可出
        """
        mask = np.zeros(34, dtype=np.float32)
        for tile_str in request.state.hand:
            tile_type = self.convert_tile_str(tile_str)
            if 0 <= tile_type < 34:
                mask[tile_type] = 1.0
        return mask


# 全局转换器实例
_converter: Optional[RequestConverter] = None


def get_converter() -> RequestConverter:
    """获取全局转换器实例"""
    global _converter
    if _converter is None:
        _converter = RequestConverter()
    return _converter
