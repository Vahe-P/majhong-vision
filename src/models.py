"""
数据模型定义

定义麻将数据处理中使用的所有数据结构
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum


# ============== 麻将牌类型映射 ==============

TILE_NAMES: Dict[str, str] = {
    # 万子 (C = Character/万)
    "1C": "一万", "2C": "二万", "3C": "三万", "4C": "四万", "5C": "五万",
    "6C": "六万", "7C": "七万", "8C": "八万", "9C": "九万",
    # 条子 (B = Bamboo/条)
    "1B": "一条", "2B": "二条", "3B": "三条", "4B": "四条", "5B": "五条",
    "6B": "六条", "7B": "七条", "8B": "八条", "9B": "九条",
    # 筒子 (D = Dot/筒)
    "1D": "一筒", "2D": "二筒", "3D": "三筒", "4D": "四筒", "5D": "五筒",
    "6D": "六筒", "7D": "七筒", "8D": "八筒", "9D": "九筒",
    # 风牌
    "EW": "东风", "SW": "南风", "WW": "西风", "NW": "北风",
    # 箭牌
    "RD": "红中", "GD": "发财", "WD": "白板",
}

# 所有有效的牌类型
VALID_TILES = set(TILE_NAMES.keys())

# 数牌花色
NUMBERED_SUITS = {
    "wan": ["1C", "2C", "3C", "4C", "5C", "6C", "7C", "8C", "9C"],
    "tiao": ["1B", "2B", "3B", "4B", "5B", "6B", "7B", "8B", "9B"],
    "tong": ["1D", "2D", "3D", "4D", "5D", "6D", "7D", "8D", "9D"],
}

# 字牌
HONOR_TILES = {
    "feng": ["EW", "SW", "WW", "NW"],
    "jian": ["RD", "GD", "WD"],
}


def get_tile_name(tile_code: str) -> str:
    """获取牌的中文名称"""
    return TILE_NAMES.get(tile_code, tile_code)


def get_tile_value(tile_code: str) -> Optional[int]:
    """获取数牌的数值（1-9），字牌返回None"""
    if len(tile_code) == 2 and tile_code[0].isdigit():
        return int(tile_code[0])
    return None


def get_tile_suit(tile_code: str) -> str:
    """获取牌的花色"""
    if tile_code in NUMBERED_SUITS["wan"]:
        return "wan"  # 万子 (C)
    elif tile_code in NUMBERED_SUITS["tiao"]:
        return "tiao"  # 条子 (B)
    elif tile_code in NUMBERED_SUITS["tong"]:
        return "tong"  # 筒子 (D)
    elif tile_code in HONOR_TILES["feng"]:
        return "feng"
    elif tile_code in HONOR_TILES["jian"]:
        return "jian"
    return "unknown"


def is_valid_tile(tile_code: str) -> bool:
    """检查是否是有效的牌类型"""
    return tile_code in VALID_TILES


# ============== 枚举类型 ==============

class Region(Enum):
    """牌所在的区域"""
    HAND = "hand"                    # 当前玩家手牌
    MELD = "meld"                    # 当前玩家明牌（副露）
    MELD_TMP = "meld_tmp"           # 杠牌临时区域
    DISCARD_SELF = "discard_self"   # 当前玩家牌河
    DISCARD_LEFT = "discard_left"   # 左边玩家牌河
    DISCARD_RIGHT = "discard_right" # 右边玩家牌河
    GODTILE = "godtile"             # 财神标识区域
    CENTER = "center"               # 中央区域
    MELD_LEFT = "meld_left"         # 左家明牌
    MELD_RIGHT = "meld_right"       # 右家明牌
    NEXT_SELF = "next_self"         # 自己的下一张牌区域
    NEXT_LEFT = "next_left"         # 左家的下一张牌区域
    NEXT_RIGHT = "next_right"       # 右家的下一张牌区域
    UNKNOWN = "unknown"             # 未知区域
    FILTERED = "filtered"           # 在区域内但置信度低，需要过滤


class ActionType(Enum):
    """动作类型"""
    INIT = "init"        # 初始状态
    DISCARD = "discard"  # 出牌
    DRAW = "draw"        # 摸牌
    CHI = "chi"          # 吃
    PENG = "peng"        # 碰
    GANG = "gang"        # 杠
    HU = "hu"            # 胡
    PASS = "pass"        # 过
    UNKNOWN = "unknown"  # 未知


# ============== 数据类 ==============

@dataclass
class Detection:
    """单个检测结果"""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    
    @property
    def center(self) -> Tuple[float, float]:
        """获取边界框中心点"""
        return (
            (self.bbox[0] + self.bbox[2]) / 2,
            (self.bbox[1] + self.bbox[3]) / 2
        )
    
    @property
    def width(self) -> float:
        """获取边界框宽度"""
        return self.bbox[2] - self.bbox[0]
    
    @property
    def height(self) -> float:
        """获取边界框高度"""
        return self.bbox[3] - self.bbox[1]
    
    @property
    def area(self) -> float:
        """获取边界框面积"""
        return self.width * self.height
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Detection":
        """从字典创建Detection对象"""
        return cls(
            class_id=data.get("class_id", -1),
            class_name=data.get("class_name", "unknown"),
            confidence=data.get("confidence", 0.0),
            bbox=tuple(data.get("bbox_xyxy", [0, 0, 0, 0]))
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox_xyxy": list(self.bbox)
        }


@dataclass
class TileDetection:
    """带区域信息的牌检测结果"""
    detection: Detection
    region: Region
    
    @property
    def tile_code(self) -> str:
        """获取牌的代码"""
        return self.detection.class_name
    
    @property
    def confidence(self) -> float:
        """获取置信度"""
        return self.detection.confidence
    
    @property
    def center(self) -> Tuple[float, float]:
        """获取中心点"""
        return self.detection.center
    
    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        """获取边界框"""
        return self.detection.bbox


@dataclass
class Frame:
    """单帧数据"""
    sample_index: int
    timestamp_sec: float
    detections: List[Detection] = field(default_factory=list)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Frame":
        """从字典创建Frame对象"""
        detections = [
            Detection.from_dict(d) for d in data.get("detections", [])
        ]
        return cls(
            sample_index=data.get("sample_index", 0),
            timestamp_sec=data.get("timestamp_sec", 0.0),
            detections=detections
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "sample_index": self.sample_index,
            "timestamp_sec": self.timestamp_sec,
            "detections": [d.to_dict() for d in self.detections]
        }


@dataclass
class VideoMeta:
    """视频元数据"""
    video_id: str
    path: str
    orig_width: int
    orig_height: int
    scaled_width: int
    scaled_height: int
    fps: float
    duration_sec: float
    start_sec: float
    interval_sec: float
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VideoMeta":
        """从字典创建VideoMeta对象"""
        return cls(
            video_id=data.get("id", ""),
            path=data.get("path", ""),
            orig_width=data.get("orig_width", 0),
            orig_height=data.get("orig_height", 0),
            scaled_width=data.get("scaled_width", 0),
            scaled_height=data.get("scaled_height", 0),
            fps=data.get("fps_reported", 0.0),
            duration_sec=data.get("duration_sec", 0.0),
            start_sec=data.get("start_sec", 0.0),
            interval_sec=data.get("interval_sec", 1.0)
        )
    
    def extract_game_id(self) -> str:
        """从视频ID中提取游戏ID"""
        # 格式示例: "E:/三人二号修改/176_analysis/games/176_game001_0000.mp4"
        # 提取: "176_game001_0000"
        import os
        basename = os.path.basename(self.video_id)
        name_without_ext = os.path.splitext(basename)[0]
        return name_without_ext


@dataclass
class GameVideo:
    """单局游戏视频数据"""
    meta: VideoMeta
    frames: List[Frame] = field(default_factory=list)
    
    @property
    def game_id(self) -> str:
        """获取游戏ID"""
        return self.meta.extract_game_id()
    
    @property
    def frame_count(self) -> int:
        """获取帧数"""
        return len(self.frames)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GameVideo":
        """从字典创建GameVideo对象"""
        meta = VideoMeta.from_dict(data.get("video_meta", {}))
        frames = [Frame.from_dict(f) for f in data.get("frames", [])]
        return cls(meta=meta, frames=frames)


@dataclass
class GameState:
    """游戏状态快照"""
    timestamp: float
    hand: List[str] = field(default_factory=list)           # 手牌列表
    melds: List[str] = field(default_factory=list)          # 明牌列表
    discard_self: List[str] = field(default_factory=list)   # 自己的牌河
    discard_left: List[str] = field(default_factory=list)   # 左家的牌河
    discard_right: List[str] = field(default_factory=list)  # 右家的牌河
    godtile: Optional[str] = None                           # 财神牌
    meld_left: List[str] = field(default_factory=list)      # 左家明牌
    meld_right: List[str] = field(default_factory=list)     # 右家明牌
    next_self: Optional[str] = None                         # 自己的下一张牌
    next_left: Optional[str] = None                         # 左家的下一张牌
    next_right: Optional[str] = None                        # 右家的下一张牌
    
    # 用于存储原始检测数据的辅助信息
    raw_detections: List[TileDetection] = field(default_factory=list)
    
    def get_all_discards(self) -> Dict[str, List[str]]:
        """获取所有玩家的牌河"""
        return {
            "player_0": self.discard_self.copy(),
            "player_1": self.discard_right.copy(),
            "player_2": self.discard_left.copy(),
        }
    
    def get_all_melds(self) -> Dict[str, List[str]]:
        """获取所有玩家的明牌"""
        return {
            "player_0": self.melds.copy(),
            "player_1": self.meld_right.copy(),
            "player_2": self.meld_left.copy(),
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "timestamp": self.timestamp,
            "hand": self.hand.copy(),
            "melds": self.melds.copy(),
            "discards": self.get_all_discards(),
            "godtile": self.godtile,
        }
    
    def copy(self) -> "GameState":
        """创建状态的深拷贝"""
        return GameState(
            timestamp=self.timestamp,
            hand=self.hand.copy(),
            melds=self.melds.copy(),
            discard_self=self.discard_self.copy(),
            discard_left=self.discard_left.copy(),
            discard_right=self.discard_right.copy(),
            godtile=self.godtile,
            meld_left=self.meld_left.copy(),
            meld_right=self.meld_right.copy(),
            next_self=self.next_self,
            next_left=self.next_left,
            next_right=self.next_right,
            raw_detections=self.raw_detections.copy(),
        )
    
    def has_next_tiles(self) -> bool:
        """检查是否有任何下一张牌被检测到"""
        return any([self.next_self, self.next_left, self.next_right])
    
    def get_next_tiles_count(self) -> int:
        """获取检测到的下一张牌数量"""
        count = 0
        if self.next_self:
            count += 1
        if self.next_left:
            count += 1
        if self.next_right:
            count += 1
        return count
    
    def get_all_next_tiles(self) -> Dict[str, Optional[str]]:
        """获取所有玩家的下一张牌"""
        return {
            "player_0": self.next_self,
            "player_1": self.next_right,
            "player_2": self.next_left,
        }


@dataclass
class PlayerAction:
    """玩家动作"""
    action_type: ActionType
    tile: Optional[str] = None           # 涉及的主要牌
    tiles: Optional[List[str]] = None    # 涉及的多张牌（如吃牌的顺子）
    player_id: int = 0                   # 执行动作的玩家
    source_player: Optional[int] = None  # 来源玩家（吃碰杠时）
    timestamp: float = 0.0               # 动作发生的时间戳
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "action_type": self.action_type.value,
            "tile": self.tile,
            "tiles": self.tiles,
            "player_id": self.player_id,
            "source_player": self.source_player,
            "timestamp": self.timestamp,
        }


@dataclass
class DecisionRecord:
    """决策记录 - 最终输出格式"""
    gameid: str
    step: int
    player_id: int
    hand: List[str]
    discards: Dict[str, List[str]]
    melds: Dict[str, List[str]]  # 各玩家的明牌
    godtile: str
    action_type: str
    actiontile: Optional[str]
    valid_actions: Optional[List[str]] = None
    timestamp: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典（用于JSON导出）"""
        result = {
            "gameid": self.gameid,
            "step": self.step,
            "player_id": self.player_id,
            "hand": self.hand,
            "discards": self.discards,
            "melds": self.melds,
            "godtile": self.godtile,
            "action_type": self.action_type,
            "actiontile": self.actiontile,
            "valid_actions": self.valid_actions,
        }
        if self.timestamp is not None:
            result["timestamp"] = self.timestamp
        return result
    
    @classmethod
    def from_state_and_action(
        cls,
        gameid: str,
        step: int,
        state: GameState,
        action: PlayerAction
    ) -> "DecisionRecord":
        """从游戏状态和动作创建决策记录"""
        return cls(
            gameid=gameid,
            step=step,
            player_id=action.player_id,
            hand=state.hand.copy(),
            discards=state.get_all_discards(),
            melds=state.get_all_melds(),  # 使用 get_all_melds() 获取各玩家明牌
            godtile=state.godtile or "GD",
            action_type=action.action_type.value,
            actiontile=action.tile,
            valid_actions=None,
            timestamp=action.timestamp,
        )


@dataclass
class RunMeta:
    """运行元数据"""
    created_at: str
    input_dir: str
    recursive: bool
    video_count: int
    start_sec: float
    interval_sec: float
    conf: float
    iou: float
    imgsz: int
    scale_width: int
    device: str
    model: str
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RunMeta":
        """从字典创建RunMeta对象"""
        return cls(
            created_at=data.get("created_at", ""),
            input_dir=data.get("input_dir", ""),
            recursive=data.get("recursive", False),
            video_count=data.get("video_count", 0),
            start_sec=data.get("start_sec", 0.0),
            interval_sec=data.get("interval_sec", 1.0),
            conf=data.get("conf", 0.25),
            iou=data.get("iou", 0.45),
            imgsz=data.get("imgsz", 1440),
            scale_width=data.get("scale_width", 1440),
            device=data.get("device", "0"),
            model=data.get("model", "")
        )
