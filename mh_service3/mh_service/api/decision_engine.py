"""决策引擎：协调模型预测，生成最终决策"""

import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any, TYPE_CHECKING

import numpy as np

from .model_loader import ModelLoader, get_model_loader
from .converter import RequestConverter, get_converter

if TYPE_CHECKING:
    from .models import DecisionRequest

logger = logging.getLogger(__name__)

# 常量
EMPTY_TILE = 34  # 空牌标记
NUM_TILE_TYPES = 34


@dataclass
class DecisionResult:
    """决策结果"""
    action: str  # "discard", "chi", "peng", "gang", "hu", "pass"
    tile: Optional[str] = None  # 相关牌面
    chi_tiles: Optional[List[str]] = None  # 吃牌时用的两张手牌
    gang_type: Optional[str] = None  # 杠的类型
    confidence: float = 0.0  # 置信度
    model_name: str = ""  # 使用的模型
    latency_ms: int = 0  # 推理耗时
    candidates: Optional[List[Dict[str, Any]]] = None  # 候选动作


class DecisionEngine:
    """
    决策引擎
    
    根据游戏阶段和状态，调用相应模型进行预测，返回最佳决策
    """
    
    def __init__(
        self, 
        model_loader: Optional[ModelLoader] = None,
        converter: Optional[RequestConverter] = None
    ):
        """
        初始化决策引擎
        
        Args:
            model_loader: 模型加载器，为None时使用全局实例
            converter: 请求转换器，为None时使用全局实例
        """
        self.model_loader = model_loader or get_model_loader()
        self.converter = converter or get_converter()
        
        # 胡牌决策阈值
        self.hu_threshold = 0.5
        # 副露决策阈值（置信度低于此值时选择pass）
        self.furo_threshold = 0.3
    
    def make_decision(
        self, 
        request: 'DecisionRequest',
        return_candidates: bool = False,
        max_candidates: int = 5
    ) -> DecisionResult:
        """
        根据请求做出决策
        
        Args:
            request: API请求对象
            return_candidates: 是否返回候选动作
            max_candidates: 最多返回候选数
            
        Returns:
            DecisionResult对象
        """
        start_time = time.time()
        
        if request.phase == "discarding":
            result = self._handle_discarding(request, return_candidates, max_candidates)
        elif request.phase == "waiting_action":
            result = self._handle_waiting_action(request, return_candidates, max_candidates)
        else:
            logger.warning(f"未知的游戏阶段: {request.phase}")
            result = DecisionResult(
                action="pass",
                confidence=1.0,
                model_name="none"
            )
        
        # 计算总耗时
        result.latency_ms = int((time.time() - start_time) * 1000)
        
        return result
    
    def _handle_discarding(
        self, 
        request: 'DecisionRequest',
        return_candidates: bool,
        max_candidates: int
    ) -> DecisionResult:
        """
        处理出牌阶段
        
        Args:
            request: API请求对象
            return_candidates: 是否返回候选动作
            max_candidates: 最多返回候选数
            
        Returns:
            DecisionResult对象
        """
        # 编码特征
        features = self.converter.encode_for_discard(request)
        available_mask = self.converter.get_available_mask(request)
        
        # 预测
        best_tile, confidence, candidates = self.model_loader.predict_discard(
            features, 
            available_mask,
            top_k=max_candidates
        )
        
        # 转换牌面
        tile_str = self.converter.convert_tile_type(best_tile)
        
        # 构建候选列表
        candidate_list = None
        if return_candidates:
            candidate_list = [
                {
                    "action": {"type": "discard", "tile": self.converter.convert_tile_type(t)},
                    "score": float(s)
                }
                for t, s in candidates
            ]
        
        return DecisionResult(
            action="discard",
            tile=tile_str,
            confidence=confidence,
            model_name="discard-model",
            candidates=candidate_list
        )
    
    def _handle_waiting_action(
        self, 
        request: 'DecisionRequest',
        return_candidates: bool,
        max_candidates: int
    ) -> DecisionResult:
        """
        处理等待响应阶段
        
        优先级：胡 > 副露 > 过
        
        Args:
            request: API请求对象
            return_candidates: 是否返回候选动作
            max_candidates: 最多返回候选数
            
        Returns:
            DecisionResult对象
        """
        candidates_all = []
        
        # 1. 检查是否应该胡牌
        hu_result = self._check_hu(request)
        if hu_result:
            candidates_all.append({
                "action": {"type": "hu"},
                "score": hu_result[1]  # probability
            })
            
            if hu_result[0]:  # should_hu
                return DecisionResult(
                    action="hu",
                    confidence=hu_result[1],
                    model_name="hu-model",
                    candidates=candidates_all[:max_candidates] if return_candidates else None
                )
        
        # 2. 检查是否应该副露
        furo_result = self._check_furo(request)
        if furo_result:
            action, tile, chi_tiles, gang_type, confidence = furo_result
            
            if action != "pass":
                action_dict = {"type": action}
                if tile:
                    action_dict["tile"] = tile
                if chi_tiles:
                    action_dict["chi_tiles"] = chi_tiles
                if gang_type:
                    action_dict["gang_type"] = gang_type
                
                candidates_all.append({
                    "action": action_dict,
                    "score": confidence
                })
                
                if confidence > self.furo_threshold:
                    return DecisionResult(
                        action=action,
                        tile=tile,
                        chi_tiles=chi_tiles,
                        gang_type=gang_type,
                        confidence=confidence,
                        model_name="furo-model",
                        candidates=candidates_all[:max_candidates] if return_candidates else None
                    )
        
        # 3. 默认选择过
        candidates_all.append({
            "action": {"type": "pass"},
            "score": 1.0 - (hu_result[1] if hu_result else 0.0)
        })
        
        # 按分数排序
        candidates_all.sort(key=lambda x: x["score"], reverse=True)
        
        return DecisionResult(
            action="pass",
            confidence=1.0,
            model_name="none",
            candidates=candidates_all[:max_candidates] if return_candidates else None
        )
    
    def _check_hu(self, request: 'DecisionRequest') -> Optional[Tuple[bool, float]]:
        """
        检查是否应该胡牌
        
        Args:
            request: API请求对象
            
        Returns:
            (should_hu, probability) 或 None
        """
        try:
            # 编码特征
            features = self.converter.encode_for_hu(request)
            
            # 预测
            should_hu, probability = self.model_loader.predict_hu(
                features, 
                threshold=self.hu_threshold
            )
            
            return (should_hu, probability)
        except Exception as e:
            logger.error(f"胡牌预测失败: {e}")
            return None
    
    def _check_furo(
        self, 
        request: 'DecisionRequest'
    ) -> Optional[Tuple[str, Optional[str], Optional[List[str]], Optional[str], float]]:
        """
        检查是否应该副露
        
        Args:
            request: API请求对象
            
        Returns:
            (action, tile, chi_tiles, gang_type, confidence) 或 None
            - action: "chi", "peng", "gang", "pass"
            - tile: 相关牌面（杠时需要）
            - chi_tiles: 吃牌时用的两张手牌
            - gang_type: 杠的类型
            - confidence: 置信度
        """
        try:
            # 编码特征
            features = self.converter.encode_for_furo(request)
            
            # 预测
            tiles, confidence, tile_probs = self.model_loader.predict_furo(features)
            
            # 分析副露类型
            action, tile, chi_tiles, gang_type = self._analyze_furo_tiles(
                tiles, 
                request
            )
            
            return (action, tile, chi_tiles, gang_type, confidence)
        except Exception as e:
            logger.error(f"副露预测失败: {e}")
            return None
    
    def _analyze_furo_tiles(
        self, 
        tiles: List[int],
        request: 'DecisionRequest'
    ) -> Tuple[str, Optional[str], Optional[List[str]], Optional[str]]:
        """
        分析副露牌组，确定动作类型
        
        Args:
            tiles: 预测的4张牌 [tile1, tile2, tile3, tile4]，34表示空
            request: API请求对象
            
        Returns:
            (action, tile, chi_tiles, gang_type)
        """
        # 过滤掉空牌
        valid_tiles = [t for t in tiles if t < EMPTY_TILE]
        
        if not valid_tiles:
            return ("pass", None, None, None)
        
        # 获取触发牌
        trigger_tile = None
        if request.last_event.tile:
            trigger_tile = self.converter.convert_tile_str(request.last_event.tile)
        
        # 统计牌的数量
        tile_counts = {}
        for t in valid_tiles:
            tile_counts[t] = tile_counts.get(t, 0) + 1
        
        # 判断类型
        if len(valid_tiles) == 4:
            # 4张牌，可能是杠
            if len(tile_counts) == 1:
                # 4张相同，杠
                tile_type = list(tile_counts.keys())[0]
                tile_str = self.converter.convert_tile_type(tile_type)
                
                # 判断杠的类型
                gang_type = self._determine_gang_type(tile_type, request)
                return ("gang", tile_str, None, gang_type)
        
        elif len(valid_tiles) == 3:
            if len(tile_counts) == 1:
                # 3张相同，碰
                tile_type = list(tile_counts.keys())[0]
                return ("peng", None, None, None)
            
            else:
                # 检查是否是顺子（吃）
                sorted_tiles = sorted(valid_tiles)
                if self._is_sequence(sorted_tiles):
                    # 是顺子，吃牌
                    # chi_tiles 是除了触发牌之外的两张手牌
                    chi_tiles = []
                    trigger_found = False
                    for t in sorted_tiles:
                        if t == trigger_tile and not trigger_found:
                            trigger_found = True
                            continue
                        chi_tiles.append(self.converter.convert_tile_type(t))
                    
                    # 如果没找到触发牌，说明是其他类型
                    if len(chi_tiles) == 2:
                        return ("chi", None, chi_tiles, None)
                    else:
                        # 返回前两张作为chi_tiles
                        chi_tiles = [
                            self.converter.convert_tile_type(sorted_tiles[0]),
                            self.converter.convert_tile_type(sorted_tiles[1])
                        ]
                        return ("chi", None, chi_tiles, None)
        
        # 默认返回pass
        return ("pass", None, None, None)
    
    def _is_sequence(self, tiles: List[int]) -> bool:
        """
        判断是否是顺子
        
        Args:
            tiles: 已排序的牌列表
            
        Returns:
            是否是顺子
        """
        if len(tiles) != 3:
            return False
        
        # 必须是数牌（万/条/筒）
        for t in tiles:
            if t >= 27:  # 字牌不能组顺子
                return False
        
        # 必须是同花色
        suit1 = tiles[0] // 9
        suit2 = tiles[1] // 9
        suit3 = tiles[2] // 9
        if suit1 != suit2 or suit2 != suit3:
            return False
        
        # 必须是连续的
        return tiles[1] == tiles[0] + 1 and tiles[2] == tiles[1] + 1
    
    def _determine_gang_type(
        self, 
        tile_type: int, 
        request: 'DecisionRequest'
    ) -> str:
        """
        确定杠的类型
        
        Args:
            tile_type: 杠的牌面
            request: API请求对象
            
        Returns:
            "ming_gang", "an_gang", 或 "bu_gang"
        """
        # 检查是否是自摸的牌
        is_self_draw = request.last_event.type == "draw"
        
        # 检查是否已有该牌的碰
        has_peng = False
        for meld in request.state.melds:
            if meld.type == "peng":
                meld_tiles = [self.converter.convert_tile_str(t) for t in meld.tiles]
                if tile_type in meld_tiles:
                    has_peng = True
                    break
        
        if has_peng:
            return "bu_gang"  # 补杠
        elif is_self_draw:
            return "an_gang"  # 暗杠
        else:
            return "ming_gang"  # 明杠


# 全局决策引擎实例
_decision_engine: Optional[DecisionEngine] = None


def get_decision_engine() -> DecisionEngine:
    """获取全局决策引擎实例"""
    global _decision_engine
    if _decision_engine is None:
        _decision_engine = DecisionEngine()
    return _decision_engine
