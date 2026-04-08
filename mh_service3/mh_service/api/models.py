"""API数据模型：使用Pydantic定义请求和响应结构"""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


class RuleConfig(BaseModel):
    """规则配置"""
    variant: str = Field(..., description="麻将变体", examples=["shenzhou"])
    mode: str = Field(..., description="玩家人数", examples=["2p", "3p"])


class LastEvent(BaseModel):
    """最近发生的事件"""
    type: str = Field(..., description="事件类型", examples=["draw", "discard", "chi", "peng", "gang"])
    tile: Optional[str] = Field(None, description="相关牌面", examples=["5D", "EW"])
    player: Optional[str] = Field(None, description="事件发起玩家", examples=["P0", "P1", "P2"])
    source: Optional[str] = Field(None, description="摸牌来源", examples=["wall", "tail"])


class Meld(BaseModel):
    """鸣牌对象"""
    type: str = Field(..., description="鸣牌类型", examples=["chi", "peng", "ming_gang", "an_gang", "bu_gang"])
    tiles: List[str] = Field(..., description="组成的牌", examples=[["3C", "4C", "5C"]])
    from_player: Optional[str] = Field(None, description="牌来源玩家", examples=["P1"])
    exposed_tile: Optional[str] = Field(None, description="被吃/碰/杠的那张牌", examples=["4C"])


class GameState(BaseModel):
    """游戏状态"""
    hand: List[str] = Field(..., description="当前玩家手牌", examples=[["1D", "2D", "3D", "EW", "EW"]])
    melds: List[Meld] = Field(default_factory=list, description="当前玩家的鸣牌")
    discards: Dict[str, List[str]] = Field(..., description="各玩家弃牌堆")
    other_melds: Dict[str, List[Meld]] = Field(default_factory=dict, description="其他玩家的鸣牌")
    caisheng: str = Field(..., description="财神牌面", examples=["7C"])
    remaining_tiles: int = Field(..., description="牌墙剩余牌数", examples=[42])
    dealer: str = Field(..., description="庄家位置", examples=["P0"])
    dealer_streak: int = Field(0, description="连庄次数", examples=[0, 1, 2])
    scores: Dict[str, int] = Field(..., description="各玩家当前分数")


class RequestOptions(BaseModel):
    """请求选项"""
    return_candidates: bool = Field(False, description="是否返回候选动作列表")
    max_candidates: int = Field(3, description="最多返回候选数", ge=1, le=10)


class DecisionRequest(BaseModel):
    """决策请求"""
    request_id: str = Field(..., description="请求唯一标识")
    game_id: str = Field(..., description="对局唯一标识")
    turn_id: int = Field(..., description="当前回合序号", ge=1)
    rule: RuleConfig = Field(..., description="规则配置")
    phase: str = Field(..., description="当前游戏阶段", examples=["discarding", "waiting_action"])
    current_player: str = Field(..., description="当前需要行动的玩家", examples=["P0", "P1", "P2"])
    last_event: LastEvent = Field(..., description="最近发生的事件")
    state: GameState = Field(..., description="游戏状态")
    options: Optional[RequestOptions] = Field(None, description="请求选项")
    
    model_config = {
        "json_schema_extra": {
            "examples": [{
                "request_id": "b0f8c6f2-6f2e-4c4f-9b78-3a2d3dbd2a2a",
                "game_id": "G20260124_0001",
                "turn_id": 37,
                "rule": {
                    "variant": "shenzhou",
                    "mode": "3p"
                },
                "phase": "discarding",
                "current_player": "P0",
                "last_event": {
                    "type": "draw",
                    "tile": "5D",
                    "source": "wall"
                },
                "state": {
                    "hand": ["1D", "2D", "3D", "4C", "5C", "6C", "7B", "8B", "9B", "EW", "EW", "GD", "5D"],
                    "melds": [
                        {"type": "chi", "tiles": ["3C", "4C", "5C"], "from_player": "P1", "exposed_tile": "5C"}
                    ],
                    "discards": {
                        "P0": ["9C", "1B"],
                        "P1": ["3B"],
                        "P2": ["6D"]
                    },
                    "other_melds": {
                        "P1": [],
                        "P2": []
                    },
                    "caisheng": "7C",
                    "remaining_tiles": 42,
                    "dealer": "P0",
                    "dealer_streak": 0,
                    "scores": {"P0": 25000, "P1": 26000, "P2": 24000}
                },
                "options": {
                    "return_candidates": True,
                    "max_candidates": 5
                }
            }]
        }
    }


class Decision(BaseModel):
    """模型推荐的最佳动作"""
    action: str = Field(..., description="动作类型", examples=["discard", "chi", "peng", "gang", "hu", "pass"])
    tile: Optional[str] = Field(None, description="相关牌面（出牌/杠时需要）", examples=["EW"])
    chi_tiles: Optional[List[str]] = Field(None, description="吃牌时用的两张手牌", examples=[["3C", "5C"]])
    gang_type: Optional[str] = Field(None, description="杠的类型", examples=["ming_gang", "an_gang", "bu_gang"])
    confidence: float = Field(..., description="置信度（0-1）", ge=0, le=1)


class CandidateAction(BaseModel):
    """候选动作详情"""
    type: str = Field(..., description="动作类型")
    tile: Optional[str] = Field(None, description="相关牌面")
    chi_tiles: Optional[List[str]] = Field(None, description="吃牌时用的两张手牌")
    gang_type: Optional[str] = Field(None, description="杠的类型")


class Candidate(BaseModel):
    """候选动作"""
    action: CandidateAction = Field(..., description="动作详情")
    score: float = Field(..., description="模型评分（0-1）", ge=0, le=1)


class ModelInfo(BaseModel):
    """模型信息"""
    name: str = Field(..., description="模型名称", examples=["mahjong-v1"])
    version: str = Field(..., description="模型版本", examples=["1.0.0"])
    latency_ms: int = Field(..., description="推理耗时（毫秒）", ge=0)


class ErrorInfo(BaseModel):
    """错误信息"""
    code: str = Field(..., description="错误码", examples=["INVALID_STATE", "TIMEOUT", "MODEL_ERROR"])
    message: str = Field(..., description="错误描述")


class DecisionResponse(BaseModel):
    """决策响应"""
    request_id: str = Field(..., description="原请求ID")
    game_id: str = Field(..., description="对局ID")
    turn_id: int = Field(..., description="回合序号")
    decision: Decision = Field(..., description="模型推荐的最佳动作")
    candidates: Optional[List[Candidate]] = Field(None, description="候选动作列表（按分数降序）")
    model: ModelInfo = Field(..., description="模型信息")
    error: Optional[ErrorInfo] = Field(None, description="错误信息（出错时返回）")
    
    model_config = {
        "json_schema_extra": {
            "examples": [{
                "request_id": "b0f8c6f2-6f2e-4c4f-9b78-3a2d3dbd2a2a",
                "game_id": "G20260124_0001",
                "turn_id": 37,
                "decision": {
                    "action": "discard",
                    "tile": "EW",
                    "confidence": 0.87
                },
                "candidates": [
                    {
                        "action": {"type": "discard", "tile": "EW"},
                        "score": 0.78
                    },
                    {
                        "action": {"type": "discard", "tile": "5D"},
                        "score": 0.55
                    }
                ],
                "model": {
                    "name": "mahjong-v1",
                    "version": "1.0.0",
                    "latency_ms": 45
                }
            }]
        }
    }


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str = Field(..., description="服务状态")
    version: str = Field(..., description="API版本")
    models_loaded: bool = Field(..., description="模型是否已加载")
    device: str = Field(..., description="推理设备")


class ModelInfoResponse(BaseModel):
    """模型信息响应"""
    device: str = Field(..., description="推理设备")
    discard_model: Dict[str, Any] = Field(..., description="出牌模型配置")
    furo_model: Dict[str, Any] = Field(..., description="副露模型配置")
    hu_model: Dict[str, Any] = Field(..., description="胡牌模型配置")
