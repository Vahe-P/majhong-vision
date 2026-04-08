"""
动作识别器

通过比较相邻帧的状态变化来识别玩家动作
"""

from collections import Counter
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass

from .models import (
    GameState, PlayerAction, ActionType, 
    get_tile_value, get_tile_suit
)


@dataclass
class ActionRecognitionConfig:
    """动作识别配置"""
    # 是否检测摸牌动作
    detect_draw: bool = True
    
    # 手牌数量变化阈值
    hand_change_threshold: int = 1
    
    # 检测窗口大小
    window_size: int = 2
    
    # 是否合并连续的相同动作
    merge_consecutive: bool = True


class ActionRecognizer:
    """动作识别器"""
    
    def __init__(self, config: Optional[ActionRecognitionConfig] = None):
        self.config = config or ActionRecognitionConfig()
    
    def recognize(
        self, 
        prev_state: GameState, 
        curr_state: GameState
    ) -> List[PlayerAction]:
        """
        比较两个状态，识别发生的动作
        
        Args:
            prev_state: 前一个状态
            curr_state: 当前状态
            
        Returns:
            List[PlayerAction]: 识别到的动作列表
        """
        actions = []
        
        # 计算各区域变化
        hand_diff = self._count_diff(prev_state.hand, curr_state.hand)
        
        # 各玩家的 meld 变化
        meld_self_diff = self._count_diff(prev_state.melds, curr_state.melds)
        meld_left_diff = self._count_diff(prev_state.meld_left, curr_state.meld_left)
        meld_right_diff = self._count_diff(prev_state.meld_right, curr_state.meld_right)
        
        # 各玩家的 discard 变化
        discard_self_diff = self._count_diff(
            prev_state.discard_self, curr_state.discard_self
        )
        discard_left_diff = self._count_diff(
            prev_state.discard_left, curr_state.discard_left
        )
        discard_right_diff = self._count_diff(
            prev_state.discard_right, curr_state.discard_right
        )
        
        # 检测游戏结束状态
        meld_left_count = len(curr_state.meld_left)
        meld_right_count = len(curr_state.meld_right)
        player0_total = len(curr_state.hand) + len(curr_state.melds)
        
        if meld_left_count >= 13 or meld_right_count >= 13:
            if player0_total == 14:
                hu_player = 0
            elif meld_right_count == 14:
                hu_player = 1
            elif meld_left_count == 14:
                hu_player = 2
            else:
                hu_player = 0  # 默认
            
            actions.append(PlayerAction(
                action_type=ActionType.HU,
                tile=None,
                tiles=None,
                player_id=hu_player,
                source_player=None,
                timestamp=curr_state.timestamp,
            ))
            return actions  # 游戏结束，不再检测其他动作
        
        # 1. 检测出牌
        if discard_self_diff["added"]:
            for tile in discard_self_diff["added"]:
                actions.append(PlayerAction(
                    action_type=ActionType.DISCARD,
                    tile=tile,
                    player_id=0,
                    timestamp=curr_state.timestamp,
                ))
        
        if discard_left_diff["added"]:
            for tile in discard_left_diff["added"]:
                actions.append(PlayerAction(
                    action_type=ActionType.DISCARD,
                    tile=tile,
                    player_id=2,  # 左家
                    timestamp=curr_state.timestamp,
                ))
        
        if discard_right_diff["added"]:
            for tile in discard_right_diff["added"]:
                actions.append(PlayerAction(
                    action_type=ActionType.DISCARD,
                    tile=tile,
                    player_id=1,  # 右家
                    timestamp=curr_state.timestamp,
                ))
        
        # 2. 检测吃碰杠
        if meld_self_diff["added"] or meld_self_diff["removed"]:
            source_player = self._find_meld_source(
                discard_self_diff, discard_left_diff, discard_right_diff
            )
            meld_action = self._identify_meld_action_v2(
                meld_self_diff["added"],
                meld_self_diff["removed"],
                prev_melds=prev_state.melds,
                player_id=0,
                source_player=source_player,
                timestamp=curr_state.timestamp
            )
            if meld_action:
                actions.append(meld_action)
        
        # player_1 (右家) 的吃碰杠
        if meld_right_diff["added"] or meld_right_diff["removed"]:
            source_player = self._find_meld_source(
                discard_self_diff, discard_left_diff, discard_right_diff
            )
            meld_action = self._identify_meld_action_v2(
                meld_right_diff["added"],
                meld_right_diff["removed"],
                prev_melds=prev_state.meld_right,
                player_id=1,
                source_player=source_player,
                timestamp=curr_state.timestamp
            )
            if meld_action:
                actions.append(meld_action)
        
        # player_2 (左家) 的吃碰杠
        if meld_left_diff["added"] or meld_left_diff["removed"]:
            source_player = self._find_meld_source(
                discard_self_diff, discard_left_diff, discard_right_diff
            )
            meld_action = self._identify_meld_action_v2(
                meld_left_diff["added"],
                meld_left_diff["removed"],
                prev_melds=prev_state.meld_left,
                player_id=2,
                source_player=source_player,
                timestamp=curr_state.timestamp
            )
            if meld_action:
                actions.append(meld_action)
        
        # 3. 检测摸牌（手牌增加，非吃碰杠）
        if self.config.detect_draw:
            if hand_diff["added"] and not meld_self_diff["added"]:
                if len(hand_diff["added"]) == 1 and len(hand_diff["removed"]) == 0:
                    actions.append(PlayerAction(
                        action_type=ActionType.DRAW,
                        tile=hand_diff["added"][0],
                        player_id=0,
                        timestamp=curr_state.timestamp,
                    ))
        
        return actions
    
    def _find_meld_source(
        self,
        discard_self_diff: Dict[str, List[str]],
        discard_left_diff: Dict[str, List[str]],
        discard_right_diff: Dict[str, List[str]]
    ) -> Optional[int]:
        """
        找到被吃/碰/杠的来源玩家
        
        Returns:
            来源玩家ID，或None（如果是暗杠/自摸杠）
        """
        if discard_self_diff["removed"]:
            return 0
        if discard_left_diff["removed"]:
            return 2
        if discard_right_diff["removed"]:
            return 1
        return None
    
    def _get_upper_player(self, player_id: int) -> int:
        """
        获取上家玩家ID（三人麻将）
        - player_0 的上家是 player_2
        - player_1 的上家是 player_0
        - player_2 的上家是 player_1
        """
        return (player_id + 2) % 3
    
    def _identify_meld_action_v2(
        self, 
        added_melds: List[str],
        removed_melds: List[str],
        prev_melds: List[str],
        player_id: int,
        source_player: Optional[int],
        timestamp: float
    ) -> Optional[PlayerAction]:
        """
        识别吃碰杠动作（改进版）
        
        Args:
            added_melds: 新增的明牌
            removed_melds: 减少的明牌
            prev_melds: 之前的明牌状态
            player_id: 执行动作的玩家ID
            source_player: 被吃/碰/杠的来源玩家ID
            timestamp: 时间戳
            
        Returns:
            PlayerAction或None
        """
        if removed_melds and len(removed_melds) >= 2:
            removed_counter = Counter(removed_melds)
            for tile, count in removed_counter.items():
                if count == 2:
                    prev_counter = Counter(prev_melds)
                    if prev_counter.get(tile, 0) >= 3:
                        return PlayerAction(
                            action_type=ActionType.GANG,
                            tile=tile,
                            tiles=[tile] * 4,
                            player_id=player_id,
                            source_player=None,
                            timestamp=timestamp,
                        )
        
        if not added_melds:
            return None
        
        # 检查是否是游戏结束状态
        if len(added_melds) > 4:
            return None
        
        meld_counter = Counter(added_melds)
        
        # 检查加杠/杠牌情况：只新增1张牌
        if len(added_melds) == 1:
            tile = added_melds[0]
            prev_counter = Counter(prev_melds)
            
            # player_0：检查之前是否有3张一样的牌（加杠）
            if player_id == 0:
                if prev_counter.get(tile, 0) >= 3:
                    return PlayerAction(
                        action_type=ActionType.GANG,
                        tile=tile,
                        tiles=[tile] * 4,
                        player_id=player_id,
                        source_player=None,
                        timestamp=timestamp,
                    )
            else:
                return PlayerAction(
                    action_type=ActionType.GANG,
                    tile=tile,
                    tiles=[tile] * 4,
                    player_id=player_id,
                    source_player=source_player,
                    timestamp=timestamp,
                )
        
        for tile, count in meld_counter.items():
            if count >= 4:
                return PlayerAction(
                    action_type=ActionType.GANG,
                    tile=tile,
                    tiles=[tile] * count,
                    player_id=player_id,
                    source_player=source_player,
                    timestamp=timestamp,
                )
            elif count == 3:
                return PlayerAction(
                    action_type=ActionType.PENG,
                    tile=tile,
                    tiles=[tile] * 3,
                    player_id=player_id,
                    source_player=source_player,
                    timestamp=timestamp,
                )
        
        # 检查是否是顺子（吃）- 只能吃上家的牌
        if len(added_melds) >= 3:
            # 检查来源是否是上家
            upper_player = self._get_upper_player(player_id)
            if source_player is not None and source_player != upper_player:
                # 来源不是上家，不能是吃
                return None
            
            sequence = self._find_sequence(added_melds)
            if sequence:
                sorted_tiles = sorted(sequence, key=lambda t: get_tile_value(t) or 0)
                return PlayerAction(
                    action_type=ActionType.CHI,
                    tile=sorted_tiles[0],
                    tiles=sorted_tiles,
                    player_id=player_id,
                    source_player=source_player,
                    timestamp=timestamp,
                )
        
        return None
    
    def _find_sequence(self, tiles: List[str]) -> Optional[List[str]]:
        """从牌列表中找出顺子"""
        if len(tiles) < 3:
            return None
        
        # 按花色分组
        suits = {}
        for tile in tiles:
            suit = get_tile_suit(tile)
            if suit in ["wan", "tong", "tiao"]:
                if suit not in suits:
                    suits[suit] = []
                suits[suit].append(tile)
        
        # 在每个花色中找顺子
        for suit, suit_tiles in suits.items():
            if len(suit_tiles) >= 3:
                values = [(tile, get_tile_value(tile)) for tile in suit_tiles]
                values = [(t, v) for t, v in values if v is not None]
                values.sort(key=lambda x: x[1])
                
                # 找连续的三张
                for i in range(len(values) - 2):
                    if values[i+1][1] == values[i][1] + 1 and values[i+2][1] == values[i][1] + 2:
                        return [values[i][0], values[i+1][0], values[i+2][0]]
        
        return None
    
    def _count_diff(
        self, 
        prev_list: List[str], 
        curr_list: List[str]
    ) -> Dict[str, List[str]]:
        """计算两个列表的差异"""
        prev_counter = Counter(prev_list)
        curr_counter = Counter(curr_list)
        
        added = list((curr_counter - prev_counter).elements())
        removed = list((prev_counter - curr_counter).elements())
        
        return {
            "added": added,
            "removed": removed,
        }
    
    def recognize_sequence(
        self, 
        states: List[GameState]
    ) -> List[Tuple[int, GameState, List[PlayerAction]]]:
        """
        识别整个状态序列中的动作
        
        Args:
            states: 状态序列
            
        Returns:
            List of (frame_index, state, actions)
        """
        results = []
        hu_detected = False
        
        for i in range(1, len(states)):
            # 如果已经检测到胡牌，停止处理后续帧
            if hu_detected:
                break
                
            prev_state = states[i - 1]
            curr_state = states[i]
            
            actions = self.recognize(prev_state, curr_state)
            
            if actions:
                results.append((i, curr_state, actions))
                
                # 检查是否有胡牌动作
                for action in actions:
                    if action.action_type == ActionType.HU:
                        hu_detected = True
                        break
        
        if self.config.merge_consecutive:
            results = self._merge_consecutive_actions(results)
        
        return results
    
    def _merge_consecutive_actions(
        self, 
        results: List[Tuple[int, GameState, List[PlayerAction]]]
    ) -> List[Tuple[int, GameState, List[PlayerAction]]]:
        """合并连续的相同动作"""
        if len(results) <= 1:
            return results
        
        merged = []
        i = 0
        
        while i < len(results):
            idx, state, actions = results[i]
            
            # 检查后续帧是否有相同动作
            j = i + 1
            while j < len(results):
                next_idx, next_state, next_actions = results[j]
                
                # 检查动作是否相同
                if self._actions_equal(actions, next_actions):
                    j += 1
                else:
                    break
            
            # 保留第一个动作
            merged.append((idx, state, actions))
            i = j
        
        return merged
    
    def _actions_equal(
        self, 
        actions1: List[PlayerAction], 
        actions2: List[PlayerAction]
    ) -> bool:
        """检查两个动作列表是否相同"""
        if len(actions1) != len(actions2):
            return False
        
        for a1, a2 in zip(actions1, actions2):
            if (a1.action_type != a2.action_type or 
                a1.tile != a2.tile or 
                a1.player_id != a2.player_id):
                return False
        
        return True


class ActionSequenceBuilder:
    """动作序列构建器"""
    
    def __init__(self, game_id: str):
        self.game_id = game_id
        self.actions: List[PlayerAction] = []
        self.states: List[GameState] = []
    
    def add_action(self, state: GameState, action: PlayerAction):
        """添加一个动作"""
        self.actions.append(action)
        self.states.append(state)
    
    def add_actions(self, state: GameState, actions: List[PlayerAction]):
        """添加多个动作"""
        for action in actions:
            self.add_action(state, action)
    
    def get_action_sequence(self) -> List[Tuple[GameState, PlayerAction]]:
        """获取动作序列"""
        return list(zip(self.states, self.actions))
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取动作统计"""
        stats = {
            "total_actions": len(self.actions),
            "by_type": {},
            "by_player": {},
        }
        
        for action in self.actions:
            # 按类型统计
            action_type = action.action_type.value
            if action_type not in stats["by_type"]:
                stats["by_type"][action_type] = 0
            stats["by_type"][action_type] += 1
            
            # 按玩家统计
            player = f"player_{action.player_id}"
            if player not in stats["by_player"]:
                stats["by_player"][player] = 0
            stats["by_player"][player] += 1
        
        return stats
    
    def filter_by_player(self, player_id: int) -> List[PlayerAction]:
        """过滤指定玩家的动作"""
        return [a for a in self.actions if a.player_id == player_id]
    
    def filter_by_type(self, action_type: ActionType) -> List[PlayerAction]:
        """过滤指定类型的动作"""
        return [a for a in self.actions if a.action_type == action_type]


def analyze_game_actions(
    states: List[GameState],
    recognizer: Optional[ActionRecognizer] = None
) -> Dict[str, Any]:
    """
    分析游戏中的所有动作
    
    Args:
        states: 状态序列
        recognizer: 动作识别器
        
    Returns:
        分析结果字典
    """
    if recognizer is None:
        recognizer = ActionRecognizer()
    
    action_results = recognizer.recognize_sequence(states)
    
    # 统计
    total_discards = 0
    total_melds = 0
    discard_tiles = []
    
    for idx, state, actions in action_results:
        for action in actions:
            if action.action_type == ActionType.DISCARD:
                total_discards += 1
                if action.tile:
                    discard_tiles.append(action.tile)
            elif action.action_type in [ActionType.CHI, ActionType.PENG, ActionType.GANG]:
                total_melds += 1
    
    # 牌频统计
    tile_freq = Counter(discard_tiles)
    
    return {
        "total_frames": len(states),
        "frames_with_actions": len(action_results),
        "total_discards": total_discards,
        "total_melds": total_melds,
        "most_common_discards": tile_freq.most_common(10),
        "action_results": action_results,
    }
