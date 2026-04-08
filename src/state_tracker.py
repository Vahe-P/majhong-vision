"""
游戏状态追踪器

维护和更新游戏状态，将检测结果转换为结构化的游戏状态
"""

from collections import Counter
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass

from .models import (
    Detection, Frame, GameVideo, GameState, 
    Region, TileDetection, is_valid_tile
)
from .region_detector import RegionDetector, RegionConfig, report_unclassified_detections


@dataclass
class TrackingConfig:
    """追踪配置"""
    # 置信度阈值
    min_confidence: float = 0.5
    
    # 手牌数量范围（三人麻将）
    min_hand_tiles: int = 1
    max_hand_tiles: int = 14
    
    # 是否过滤无效牌类型
    filter_invalid_tiles: bool = True
    
    # 去重时的位置容差（像素）
    dedup_tolerance: float = 30.0
    
    # 默认财神
    default_godtile: str = "GD"
    
    # 是否过滤掉包含未分类检测的帧（只保留完整帧）
    filter_incomplete_frames: bool = True
    
    # 是否收集未分类检测数据（用于导出报告）
    collect_unclassified: bool = True


class StateTracker:
    """游戏状态追踪器"""
    
    def __init__(
        self, 
        region_detector: Optional[RegionDetector] = None,
        config: Optional[TrackingConfig] = None
    ):
        self.region_detector = region_detector or RegionDetector()
        self.config = config or TrackingConfig()
        
        # 状态历史
        self.state_history: List[GameState] = []
        
        # 未分类检测数据（用于保存报告）
        self.all_unclassified_data: List[Dict[str, Any]] = []
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> "StateTracker":
        """从YAML配置文件创建追踪器"""
        region_detector = RegionDetector.from_yaml(yaml_path)
        return cls(region_detector=region_detector)
    
    def process_frame(self, frame: Frame) -> GameState:
        """
        处理单帧，生成游戏状态
        
        Args:
            frame: 帧数据
            
        Returns:
            GameState: 游戏状态
        """
        # 过滤低置信度和无效检测
        valid_detections = self._filter_detections(frame.detections)
        
        # 区域分类
        tile_detections = self.region_detector.classify_all(valid_detections)
        
        # 去除重复检测
        tile_detections = self._deduplicate(tile_detections)
        
        # 构建游戏状态
        state = self._build_state(frame.timestamp_sec, tile_detections)
        
        return state
    
    def process_video(self, video: GameVideo) -> List[GameState]:
        """
        处理整个视频，生成状态序列
        
        Args:
            video: 视频数据
            
        Returns:
            List[GameState]: 状态序列
        """
        self.state_history = []
        
        # 根据视频的原始分辨率缩放区域配置
        # bbox 坐标是基于原始分辨率的，需要将区域配置缩放到相同分辨率
        # 注意：每次从原始配置开始缩放，避免累积缩放错误
        orig_width = video.meta.orig_width
        orig_height = video.meta.orig_height
        if orig_width > 0 and orig_height > 0:
            self.region_detector.scale_to_resolution(orig_width, orig_height)
        
        # 按时间戳排序帧
        sorted_frames = sorted(video.frames, key=lambda f: f.timestamp_sec)
        
        # 处理所有帧
        all_states = []
        
        for frame in sorted_frames:
            state = self.process_frame(frame)
            all_states.append(state)
            
            # 收集未分类的检测数据（用于导出报告）
            if self.config.collect_unclassified:
                for td in state.raw_detections:
                    if td.region == Region.UNKNOWN:
                        x1, y1, x2, y2 = td.bbox
                        self.all_unclassified_data.append({
                            "video_id": video.game_id,
                            "timestamp": frame.timestamp_sec,
                            "tile": td.tile_code,
                            "confidence": round(td.confidence, 4),
                            "center_x": round(td.center[0], 1),
                            "center_y": round(td.center[1], 1),
                            "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
                        })
        
        # 过滤包含未分类检测的帧
        if self.config.filter_incomplete_frames:
            self.state_history = [
                state for state in all_states
                if not any(td.region == Region.FILTERED for td in state.raw_detections)
            ]
        else:
            self.state_history = all_states
        
        return self.state_history
    
    def save_unclassified_report(self, output_path: str) -> int:
        """
        保存未分类检测报告到文件
        
        Args:
            output_path: 输出文件路径（支持 .json 或 .jsonl）
            
        Returns:
            保存的记录数
        """
        import json
        from pathlib import Path
        
        if not self.all_unclassified_data:
            return 0
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if output_path.suffix == '.jsonl':
            with open(output_path, 'w', encoding='utf-8') as f:
                for item in self.all_unclassified_data:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
        else:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(self.all_unclassified_data, f, ensure_ascii=False, indent=2)
        
        return len(self.all_unclassified_data)
    
    def clear_unclassified_data(self) -> None:
        """清空未分类检测数据"""
        self.all_unclassified_data = []
    
    def _filter_detections(self, detections: List[Detection]) -> List[Detection]:
        """过滤检测结果"""
        result = []
        for det in detections:
            # 置信度过滤
            if det.confidence < self.config.min_confidence:
                continue
            
            # 无效牌类型过滤
            if self.config.filter_invalid_tiles and not is_valid_tile(det.class_name):
                continue
            
            result.append(det)
        
        return result
    
    def _deduplicate(
        self, 
        tile_detections: List[TileDetection]
    ) -> List[TileDetection]:
        """
        去除重复检测（位置接近的同类型牌）
        
        注意：同一区域内可能有多张相同的牌（如手牌中的对子、刻子等），
        因此不进行去重，直接返回所有检测结果
        
        Args:
            tile_detections: 检测结果列表
            
        Returns:
            检测结果列表（不去重）
        """
        # 直接返回所有检测结果，不进行去重
        return tile_detections
    
    def _deduplicate_group(
        self, 
        tile_detections: List[TileDetection]
    ) -> List[TileDetection]:
        """
        对同一区域内的检测去重（已禁用）
        
        注意：此方法已不再使用，因为同一区域内可能有多张相同的牌
        """
        # 已禁用，直接返回原列表
        return tile_detections
    
    def _distance(
        self, 
        p1: Tuple[float, float], 
        p2: Tuple[float, float]
    ) -> float:
        """计算两点之间的距离"""
        return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5
    
    def _build_state(
        self, 
        timestamp: float, 
        tile_detections: List[TileDetection]
    ) -> GameState:
        """
        从检测结果构建游戏状态
        
        Args:
            timestamp: 时间戳
            tile_detections: 检测结果列表
            
        Returns:
            GameState: 游戏状态
        """
        state = GameState(timestamp=timestamp)
        state.raw_detections = tile_detections
        
        # 按区域提取牌
        for td in tile_detections:
            tile = td.tile_code
            
            if td.region == Region.HAND:
                state.hand.append(tile)
            elif td.region == Region.MELD:
                state.melds.append(tile)
            elif td.region == Region.DISCARD_SELF:
                state.discard_self.append(tile)
            elif td.region == Region.DISCARD_LEFT:
                state.discard_left.append(tile)
            elif td.region == Region.DISCARD_RIGHT:
                state.discard_right.append(tile)
            elif td.region == Region.MELD_LEFT:
                state.meld_left.append(tile)
            elif td.region == Region.MELD_RIGHT:
                state.meld_right.append(tile)
            elif td.region == Region.GODTILE:
                state.godtile = tile
            elif td.region == Region.NEXT_SELF:
                state.next_self = tile
            elif td.region == Region.NEXT_LEFT:
                state.next_left = tile
            elif td.region == Region.NEXT_RIGHT:
                state.next_right = tile
        
        # 排序手牌（按X坐标）
        hand_sorted = self.region_detector.sort_hand_tiles(
            [td for td in tile_detections if td.region == Region.HAND]
        )
        state.hand = [td.tile_code for td in hand_sorted]
        
        # 排序牌河
        for region_attr, region_enum in [
            ("discard_self", Region.DISCARD_SELF),
            ("discard_left", Region.DISCARD_LEFT),
            ("discard_right", Region.DISCARD_RIGHT),
        ]:
            sorted_tiles = self.region_detector.sort_discard_tiles(
                [td for td in tile_detections if td.region == region_enum],
                region_enum
            )
            setattr(state, region_attr, [td.tile_code for td in sorted_tiles])
        
        # 排序明牌
        # player_0: 按X轴从左往右
        meld_sorted = self.region_detector.sort_meld_tiles(
            [td for td in tile_detections if td.region == Region.MELD],
            Region.MELD
        )
        state.melds = [td.tile_code for td in meld_sorted]
        
        # player_1 (右家): 按Y轴从上往下
        meld_right_sorted = self.region_detector.sort_meld_tiles(
            [td for td in tile_detections if td.region == Region.MELD_RIGHT],
            Region.MELD_RIGHT
        )
        state.meld_right = [td.tile_code for td in meld_right_sorted]
        
        # player_2 (左家): 按Y轴从上往下
        meld_left_sorted = self.region_detector.sort_meld_tiles(
            [td for td in tile_detections if td.region == Region.MELD_LEFT],
            Region.MELD_LEFT
        )
        state.meld_left = [td.tile_code for td in meld_left_sorted]
        
        # 设置默认财神
        if state.godtile is None:
            state.godtile = self.config.default_godtile
        
        return state
    
    def get_state_at(self, timestamp: float, tolerance: float = 0.5) -> Optional[GameState]:
        """
        获取指定时间戳的状态
        
        Args:
            timestamp: 时间戳
            tolerance: 容差
            
        Returns:
            GameState或None
        """
        for state in self.state_history:
            if abs(state.timestamp - timestamp) <= tolerance:
                return state
        return None
    
    def get_state_changes(
        self, 
        prev_state: GameState, 
        curr_state: GameState
    ) -> Dict[str, Any]:
        """
        获取两个状态之间的变化
        
        Args:
            prev_state: 前一个状态
            curr_state: 当前状态
            
        Returns:
            变化描述字典
        """
        changes = {
            "timestamp_diff": curr_state.timestamp - prev_state.timestamp,
            "hand": self._get_list_diff(prev_state.hand, curr_state.hand),
            "melds": self._get_list_diff(prev_state.melds, curr_state.melds),
            "discard_self": self._get_list_diff(
                prev_state.discard_self, curr_state.discard_self
            ),
            "discard_left": self._get_list_diff(
                prev_state.discard_left, curr_state.discard_left
            ),
            "discard_right": self._get_list_diff(
                prev_state.discard_right, curr_state.discard_right
            ),
        }
        return changes
    
    def _get_list_diff(
        self, 
        prev_list: List[str], 
        curr_list: List[str]
    ) -> Dict[str, List[str]]:
        """获取两个列表之间的差异"""
        prev_counter = Counter(prev_list)
        curr_counter = Counter(curr_list)
        
        added = curr_counter - prev_counter
        removed = prev_counter - curr_counter
        
        return {
            "added": list(added.elements()),
            "removed": list(removed.elements()),
            "prev_count": len(prev_list),
            "curr_count": len(curr_list),
        }


class StateSequenceAnalyzer:
    """状态序列分析器"""
    
    def __init__(self, states: List[GameState]):
        self.states = states
    
    def get_stable_states(self, min_duration: float = 1.0) -> List[GameState]:
        """
        获取稳定的状态（连续多帧相同的状态）
        
        Args:
            min_duration: 最小持续时间（秒）
            
        Returns:
            稳定状态列表
        """
        if len(self.states) < 2:
            return self.states.copy()
        
        stable = []
        i = 0
        
        while i < len(self.states):
            j = i + 1
            # 找到连续相同的状态
            while j < len(self.states):
                if not self._states_equal(self.states[i], self.states[j]):
                    break
                j += 1
            
            # 检查持续时间
            duration = self.states[j-1].timestamp - self.states[i].timestamp
            if duration >= min_duration or j - i >= 2:
                stable.append(self.states[i])
            
            i = j
        
        return stable
    
    def _states_equal(self, s1: GameState, s2: GameState) -> bool:
        """检查两个状态是否相等（手牌和牌河相同）"""
        return (
            Counter(s1.hand) == Counter(s2.hand) and
            Counter(s1.discard_self) == Counter(s2.discard_self)
        )
    
    def find_significant_changes(self) -> List[Tuple[int, GameState, GameState]]:
        """
        找到显著变化的帧
        
        Returns:
            List of (index, prev_state, curr_state)
        """
        changes = []
        
        for i in range(1, len(self.states)):
            prev = self.states[i - 1]
            curr = self.states[i]
            
            # 检查是否有显著变化
            hand_changed = Counter(prev.hand) != Counter(curr.hand)
            discard_changed = (
                len(curr.discard_self) != len(prev.discard_self) or
                len(curr.discard_left) != len(prev.discard_left) or
                len(curr.discard_right) != len(prev.discard_right)
            )
            meld_changed = Counter(prev.melds) != Counter(curr.melds)
            
            if hand_changed or discard_changed or meld_changed:
                changes.append((i, prev, curr))
        
        return changes
    
    def get_hand_history(self) -> List[Tuple[float, List[str]]]:
        """
        获取手牌变化历史
        
        Returns:
            List of (timestamp, hand_tiles)
        """
        history = []
        prev_hand = None
        
        for state in self.states:
            curr_hand = tuple(sorted(state.hand))
            if curr_hand != prev_hand:
                history.append((state.timestamp, list(state.hand)))
                prev_hand = curr_hand
        
        return history
    
    def get_discard_history(self, player: int = 0) -> List[Tuple[float, str]]:
        """
        获取牌河增量历史
        
        Args:
            player: 玩家ID (0=自己, 1=右家, 2=左家)
            
        Returns:
            List of (timestamp, discarded_tile)
        """
        history = []
        prev_discards = []
        
        attr_map = {
            0: "discard_self",
            1: "discard_right",
            2: "discard_left",
        }
        attr = attr_map.get(player, "discard_self")
        
        for state in self.states:
            curr_discards = getattr(state, attr)
            
            # 找到新增的牌
            if len(curr_discards) > len(prev_discards):
                for tile in curr_discards[len(prev_discards):]:
                    history.append((state.timestamp, tile))
            
            prev_discards = curr_discards.copy()
        
        return history
