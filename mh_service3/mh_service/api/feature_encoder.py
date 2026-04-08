"""卷积特征编码器：将游戏状态转换为 (channels, 34) 格式的张量"""

import numpy as np
from typing import List, Optional
from dataclasses import dataclass

from .constants import NUM_TILE_TYPES
from .data_types import ProcessedRecord


@dataclass
class ConvFeatureConfig:
    """卷积特征配置"""
    
    # 手牌编码通道：5个通道表示0-4张（one-hot）
    hand_channels: int = 5
    
    # 明牌编码通道：4个通道表示0-4张（one-hot）
    meld_channels: int = 4
    
    # 弃牌编码通道：4个通道表示0-4张（one-hot）
    discard_channels: int = 4
    
    # 财神编码通道：1个通道
    godtile_channels: int = 1
    
    # 可用牌通道：1个通道（手牌中可出的牌）
    available_channels: int = 1
    
    # 玩家数量
    num_players: int = 3
    
    @property
    def base_channels(self) -> int:
        """计算基础特征通道数（不含触发牌）"""
        return (
            self.hand_channels +                           # 手牌: 5
            self.meld_channels * self.num_players +        # 明牌: 4 * 3 = 12
            self.discard_channels * self.num_players +     # 弃牌: 4 * 3 = 12
            self.godtile_channels +                        # 财神: 1
            self.available_channels                        # 可用牌: 1
        )  # 总计: 31
    
    @property
    def furo_extra_channels(self) -> int:
        """副露模型额外通道数（触发牌等）"""
        return 2  # 触发牌 1 + 触发牌来源 1
    
    @property
    def discard_channels_total(self) -> int:
        """出牌模型总通道数"""
        return self.base_channels
    
    @property
    def furo_channels_total(self) -> int:
        """副露模型总通道数"""
        return self.base_channels + self.furo_extra_channels
    
    @property
    def hu_channels_total(self) -> int:
        """胡牌模型总通道数"""
        return self.base_channels + self.furo_extra_channels  # 同样需要触发牌信息


class ConvFeatureEncoder:
    """
    卷积特征编码器
    
    将游戏状态编码为 (channels, 34) 格式的张量，用于 Conv1d 模型输入
    """
    
    def __init__(self, config: Optional[ConvFeatureConfig] = None):
        """
        初始化卷积特征编码器
        
        Args:
            config: 特征配置，为None时使用默认配置
        """
        self.config = config or ConvFeatureConfig()
    
    def encode_for_discard(self, record: ProcessedRecord) -> np.ndarray:
        """
        为出牌模型编码特征
        
        Args:
            record: 处理后的记录
            
        Returns:
            特征张量 (base_channels, 34)
        """
        channels = []
        
        # 1. 手牌编码 (5 通道)
        hand_features = self._encode_hand(record.hand)
        channels.append(hand_features)
        
        # 2. 自己的明牌 (4 通道)
        meld_self = self._encode_tiles_count(self._flatten_melds(record.melds_self))
        channels.append(meld_self)
        
        # 3. 上家（左侧）明牌 (4 通道)
        meld_left = self._encode_tiles_count(self._flatten_melds(record.melds_left))
        channels.append(meld_left)
        
        # 4. 下家（右侧）明牌 (4 通道)
        meld_right = self._encode_tiles_count(self._flatten_melds(record.melds_right))
        channels.append(meld_right)
        
        # 5. 自己的弃牌 (4 通道)
        discard_self = self._encode_tiles_count(record.discards_self)
        channels.append(discard_self)
        
        # 6. 上家弃牌 (4 通道)
        discard_left = self._encode_tiles_count(record.discards_left)
        channels.append(discard_left)
        
        # 7. 下家弃牌 (4 通道)
        discard_right = self._encode_tiles_count(record.discards_right)
        channels.append(discard_right)
        
        # 8. 财神 (1 通道)
        godtile = self._encode_godtile(record.godtile)
        channels.append(godtile)
        
        # 9. 可用牌（手牌中有的牌）(1 通道)
        available = self._encode_available(record.hand)
        channels.append(available)
        
        # 拼接所有通道
        features = np.concatenate(channels, axis=0)
        return features.astype(np.float32)
    
    def encode_for_furo(
        self, 
        record: ProcessedRecord, 
        trigger_tile: Optional[int] = None,
        trigger_source: int = 0
    ) -> np.ndarray:
        """
        为副露模型编码特征
        
        Args:
            record: 处理后的记录
            trigger_tile: 触发牌（别人打出的牌），None表示无
            trigger_source: 触发牌来源玩家（0=上家，1=下家，2=自己摸牌）
            
        Returns:
            特征张量 (furo_channels_total, 34)
        """
        # 基础特征
        base_features = self.encode_for_discard(record)
        
        # 额外特征
        extra_channels = []
        
        # 触发牌 (1 通道)
        trigger = np.zeros((1, NUM_TILE_TYPES), dtype=np.float32)
        if trigger_tile is not None and 0 <= trigger_tile < NUM_TILE_TYPES:
            trigger[0, trigger_tile] = 1.0
        extra_channels.append(trigger)
        
        # 触发牌来源 (1 通道) - 归一化
        source = np.full((1, NUM_TILE_TYPES), trigger_source / 2.0, dtype=np.float32)
        extra_channels.append(source)
        
        extra_features = np.concatenate(extra_channels, axis=0)
        
        return np.concatenate([base_features, extra_features], axis=0)
    
    def encode_for_hu(
        self, 
        record: ProcessedRecord, 
        trigger_tile: Optional[int] = None,
        is_self_draw: bool = False
    ) -> np.ndarray:
        """
        为胡牌模型编码特征
        
        Args:
            record: 处理后的记录
            trigger_tile: 触发牌（可胡的牌），None表示无
            is_self_draw: 是否自摸
            
        Returns:
            特征张量 (hu_channels_total, 34)
        """
        # 使用与副露相同的格式
        trigger_source = 2 if is_self_draw else 0
        return self.encode_for_furo(record, trigger_tile, trigger_source)
    
    def _encode_hand(self, hand: List[int]) -> np.ndarray:
        """
        编码手牌（one-hot 形式）
        
        Args:
            hand: 手牌列表
            
        Returns:
            (5, 34) 数组，每种牌的数量用 one-hot 表示
        """
        # 统计每种牌的数量
        counts = np.zeros(NUM_TILE_TYPES, dtype=np.int32)
        for tile_type in hand:
            if 0 <= tile_type < NUM_TILE_TYPES:
                counts[tile_type] += 1
        
        # 转换为 one-hot (5 通道)
        features = np.zeros((5, NUM_TILE_TYPES), dtype=np.float32)
        for i, count in enumerate(counts):
            features[min(count, 4), i] = 1.0
        
        return features
    
    def _encode_tiles_count(self, tiles: List[int]) -> np.ndarray:
        """
        编码牌计数（one-hot 形式）
        
        Args:
            tiles: 牌列表
            
        Returns:
            (4, 34) 数组
        """
        counts = np.zeros(NUM_TILE_TYPES, dtype=np.int32)
        for tile_type in tiles:
            if 0 <= tile_type < NUM_TILE_TYPES:
                counts[tile_type] += 1
        
        # 转换为 one-hot (4 通道，因为明牌/弃牌不超过4张)
        features = np.zeros((4, NUM_TILE_TYPES), dtype=np.float32)
        for i, count in enumerate(counts):
            if count > 0:
                features[min(count - 1, 3), i] = 1.0
        
        return features
    
    def _encode_godtile(self, godtile: int) -> np.ndarray:
        """
        编码财神（one-hot）
        
        Args:
            godtile: 财神牌类型
            
        Returns:
            (1, 34) 数组
        """
        features = np.zeros((1, NUM_TILE_TYPES), dtype=np.float32)
        if 0 <= godtile < NUM_TILE_TYPES:
            features[0, godtile] = 1.0
        return features
    
    def _encode_available(self, hand: List[int]) -> np.ndarray:
        """
        编码可用牌（手牌中有的牌）
        
        Args:
            hand: 手牌列表
            
        Returns:
            (1, 34) 数组，有牌为1，无牌为0
        """
        features = np.zeros((1, NUM_TILE_TYPES), dtype=np.float32)
        for tile_type in hand:
            if 0 <= tile_type < NUM_TILE_TYPES:
                features[0, tile_type] = 1.0
        return features
    
    def _flatten_melds(self, melds: List[List[int]]) -> List[int]:
        """将明牌组展平为牌列表"""
        tiles = []
        for meld in melds:
            tiles.extend(meld)
        return tiles
