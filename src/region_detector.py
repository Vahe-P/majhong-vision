"""
区域检测器

根据检测框的坐标位置判断牌所属的区域
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

from .models import Detection, Region, TileDetection

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


@dataclass
class RegionBounds:
    """区域边界"""
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    min_confidence: float = None  # 区域特定的最低置信度，None 表示使用全局阈值
    
    def contains(self, x: float, y: float) -> bool:
        """检查点是否在区域内"""
        return (self.x_min <= x <= self.x_max and 
                self.y_min <= y <= self.y_max)
    
    def contains_bbox_center(self, bbox: Tuple[float, float, float, float]) -> bool:
        """检查边界框中心是否在区域内"""
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        return self.contains(center_x, center_y)
    
    def contains_bbox_fully(self, bbox: Tuple[float, float, float, float]) -> bool:
        """检查边界框是否完全在区域内（四个角都在区域内）"""
        x1, y1, x2, y2 = bbox
        return (self.x_min <= x1 and x2 <= self.x_max and 
                self.y_min <= y1 and y2 <= self.y_max)


@dataclass
class RegionConfig:
    """区域配置"""
    screen_width: int = 1440
    screen_height: int = 648
    
    # 各区域边界
    regions: Dict[Region, RegionBounds] = None
    
    # 置信度阈值
    min_confidence: float = 0.5
    high_confidence: float = 0.8
    
    def __post_init__(self):
        if self.regions is None:
            self.regions = self._default_regions()
    
    def _default_regions(self) -> Dict[Region, RegionBounds]:
        """默认区域配置（基于1440x648分辨率）"""
        return {
            # 当前玩家区域（底部）
            Region.HAND: RegionBounds(0, 1300, 500, 648),
            Region.MELD: RegionBounds(0, 1440, 525, 635),
            Region.MELD_TMP: RegionBounds(1100, 1440, 450, 500),
            Region.DISCARD_SELF: RegionBounds(500, 950, 380, 510),
            
            # 左家区域 (player_2)
            Region.MELD_LEFT: RegionBounds(90, 150, 110, 500),
            Region.DISCARD_LEFT: RegionBounds(140, 320, 110, 400),
            
            # 右家区域 (player_1)
            Region.DISCARD_RIGHT: RegionBounds(1120, 1290, 110, 400),
            Region.MELD_RIGHT: RegionBounds(1280, 1340, 110, 500),
            
            # 其他区域
            Region.GODTILE: RegionBounds(0, 80, 0, 80),
            Region.CENTER: RegionBounds(600, 839, 250, 370),
            
            # 下一张牌区域
            Region.NEXT_SELF: RegionBounds(460, 575, 340, 465),
            Region.NEXT_RIGHT: RegionBounds(975, 1100, 195, 345),
            Region.NEXT_LEFT: RegionBounds(340, 465, 195, 345),
        }
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> "RegionConfig":
        """从YAML配置文件加载"""
        if not HAS_YAML:
            print("警告: yaml模块未安装，使用默认配置")
            return cls()
        
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            print(f"警告: 配置文件不存在 {yaml_path}，使用默认配置")
            return cls()
        
        with open(yaml_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # 解析屏幕尺寸
        screen = config.get("screen", {})
        screen_width = screen.get("width", 1440)
        screen_height = screen.get("height", 648)
        
        # 解析置信度
        confidence = config.get("confidence", {})
        min_confidence = confidence.get("min_threshold", 0.5)
        high_confidence = confidence.get("high_threshold", 0.8)
        
        # 解析区域
        regions_config = config.get("regions", {})
        regions = {}
        
        region_mapping = {
            "hand": Region.HAND,
            "meld": Region.MELD,
            "meld_tmp": Region.MELD_TMP,
            "discard_self": Region.DISCARD_SELF,
            "discard_left": Region.DISCARD_LEFT,
            "discard_right": Region.DISCARD_RIGHT,
            "godtile": Region.GODTILE,
            "center": Region.CENTER,
            "meld_left": Region.MELD_LEFT,
            "meld_right": Region.MELD_RIGHT,
            "next_self": Region.NEXT_SELF,
            "next_left": Region.NEXT_LEFT,
            "next_right": Region.NEXT_RIGHT,
        }
        
        for name, region_enum in region_mapping.items():
            if name in regions_config:
                r = regions_config[name]
                regions[region_enum] = RegionBounds(
                    x_min=r.get("x_min", 0),
                    x_max=r.get("x_max", screen_width),
                    y_min=r.get("y_min", 0),
                    y_max=r.get("y_max", screen_height),
                    min_confidence=r.get("min_confidence", None),
                )
        
        result = cls(
            screen_width=screen_width,
            screen_height=screen_height,
            min_confidence=min_confidence,
            high_confidence=high_confidence,
        )
        
        if regions:
            result.regions = {**result._default_regions(), **regions}
        
        return result
    
    def scale_to_resolution(self, width: int, height: int) -> "RegionConfig":
        """
        缩放配置到新的分辨率
        
        Args:
            width: 新宽度
            height: 新高度
            
        Returns:
            缩放后的配置
        """
        scale_x = width / self.screen_width
        scale_y = height / self.screen_height
        
        new_regions = {}
        for region, bounds in self.regions.items():
            new_regions[region] = RegionBounds(
                x_min=bounds.x_min * scale_x,
                x_max=bounds.x_max * scale_x,
                y_min=bounds.y_min * scale_y,
                y_max=bounds.y_max * scale_y,
                min_confidence=bounds.min_confidence,
            )
        
        return RegionConfig(
            screen_width=width,
            screen_height=height,
            regions=new_regions,
            min_confidence=self.min_confidence,
            high_confidence=self.high_confidence,
        )


class RegionDetector:
    """区域检测器"""
    
    def __init__(self, config: Optional[RegionConfig] = None):
        self.config = config or RegionConfig()
        self._original_config = self.config
        
        self.region_priority = [
            Region.MELD,        
            Region.MELD_TMP,     
            Region.MELD_LEFT,   
            Region.MELD_RIGHT,
            Region.DISCARD_SELF,
            Region.DISCARD_LEFT,
            Region.DISCARD_RIGHT,
            Region.GODTILE,
            Region.HAND,     
            Region.NEXT_SELF,   
            Region.NEXT_LEFT,
            Region.NEXT_RIGHT,
            Region.CENTER,
        ]
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> "RegionDetector":
        """从YAML配置文件创建检测器"""
        config = RegionConfig.from_yaml(yaml_path)
        return cls(config)
    
    def scale_to_resolution(self, width: int, height: int) -> None:
        """
        缩放区域配置到指定分辨率
        
        始终从原始配置开始缩放，避免累积缩放错误
        
        Args:
            width: 目标宽度
            height: 目标高度
        """
        self.config = self._original_config.scale_to_resolution(width, height)
    
    def classify(self, detection: Detection) -> Region:
        """
        对单个检测结果进行区域分类
        
        支持区域特定的置信度阈值：
        - 如果区域配置了 min_confidence，则使用该阈值
        - 否则使用全局 min_confidence

        Args:
            detection: 检测结果
            
        Returns:
            Region: 所属区域
        """
        bbox = detection.bbox  # (x1, y1, x2, y2)
        found_in_region = False
        
        for region in self.region_priority:
            if region in self.config.regions:
                bounds = self.config.regions[region]
                if bounds.contains_bbox_fully(bbox):
                    found_in_region = True
                    threshold = bounds.min_confidence if bounds.min_confidence is not None else self.config.min_confidence
                    if detection.confidence >= threshold:
                        return region
        
        # 如果曾在某个区域内但置信度都不足，返回 FILTERED
        if found_in_region:
            return Region.FILTERED
        
        # 不在任何区域内，返回 UNKNOWN
        return Region.UNKNOWN
    
    def classify_all(self, detections: List[Detection]) -> List[TileDetection]:
        """
        对所有检测结果进行区域分类
        
        注意：
        1. MELD_TMP 区域的检测结果会自动合并到 MELD 区域，
           用于处理杠牌高度超出普通明牌区域的情况。
           杠牌时有一张被盖住，所以 MELD_TMP 中检测到的每张牌会添加2次。
        2. FILTERED 区域的检测结果会被过滤掉（在区域内但置信度低）。
        
        Args:
            detections: 检测结果列表
            
        Returns:
            List[TileDetection]: 带区域信息的检测结果列表
        """
        results = []
        for det in detections:
            region = self.classify(det)
            
            # 过滤掉在区域内但置信度低的检测
            if region == Region.FILTERED:
                continue
            
            # 将 MELD_TMP 自动合并到 MELD，且每张牌添加2次
            if region == Region.MELD_TMP:
                region = Region.MELD
                results.append(TileDetection(detection=det, region=region))
            results.append(TileDetection(detection=det, region=region))
        return results
    
    def filter_by_region(
        self, 
        tile_detections: List[TileDetection], 
        region: Region
    ) -> List[TileDetection]:
        """
        过滤指定区域的检测结果
        
        Args:
            tile_detections: 检测结果列表
            region: 目标区域
            
        Returns:
            过滤后的检测结果列表
        """
        return [td for td in tile_detections if td.region == region]
    
    def get_region_statistics(
        self, 
        tile_detections: List[TileDetection]
    ) -> Dict[Region, int]:
        """
        获取各区域的检测数量统计
        
        Args:
            tile_detections: 检测结果列表
            
        Returns:
            各区域的检测数量字典
        """
        stats = {region: 0 for region in Region}
        for td in tile_detections:
            stats[td.region] += 1
        return stats
    
    def sort_hand_tiles(
        self, 
        tile_detections: List[TileDetection]
    ) -> List[TileDetection]:
        """
        对手牌按X轴中心坐标排序（从左到右）
        
        Args:
            tile_detections: 手牌区域的检测结果
            
        Returns:
            排序后的检测结果
        """
        hand_tiles = [td for td in tile_detections if td.region == Region.HAND]
        # 按X轴中心坐标排序（center[0]是X坐标，从左到右）
        return sorted(hand_tiles, key=lambda td: td.center[0])
    
    def sort_discard_tiles(
        self, 
        tile_detections: List[TileDetection],
        region: Region
    ) -> List[TileDetection]:
        """
        对牌河按位置排序
        - DISCARD_SELF: 按X轴中心从左到右
        - DISCARD_LEFT, DISCARD_RIGHT: 按Y轴中心从上到下
        
        Args:
            tile_detections: 牌河区域的检测结果
            region: 牌河区域类型
            
        Returns:
            排序后的检测结果
        """
        discard_tiles = [td for td in tile_detections if td.region == region]
        
        if not discard_tiles:
            return []
        
        if region == Region.DISCARD_SELF:
            return sorted(discard_tiles, key=lambda td: td.center[0])
        else:
            return sorted(discard_tiles, key=lambda td: td.center[1])
    
    def sort_meld_tiles(
        self, 
        tile_detections: List[TileDetection],
        region: Region
    ) -> List[TileDetection]:
        """
        对明牌按位置排序
        - MELD (player_0): 按X轴中心从左往右
        - MELD_LEFT (player_2): 按Y轴中心从上往下
        - MELD_RIGHT (player_1): 按Y轴中心从下往上
        
        Args:
            tile_detections: 明牌区域的检测结果
            region: 明牌区域类型
            
        Returns:
            排序后的检测结果
        """
        meld_tiles = [td for td in tile_detections if td.region == region]
        
        if not meld_tiles:
            return []
        
        if region == Region.MELD:
            return sorted(meld_tiles, key=lambda td: td.center[0])
        elif region == Region.MELD_RIGHT:
            return sorted(meld_tiles, key=lambda td: -td.center[1])
        else:
            return sorted(meld_tiles, key=lambda td: td.center[1])


def analyze_frame_regions(
    detections: List[Detection],
    detector: RegionDetector
) -> Dict[str, Any]:
    """
    分析单帧的区域分布
    
    Args:
        detections: 检测结果列表
        detector: 区域检测器
        
    Returns:
        分析结果字典
    """
    tile_detections = detector.classify_all(detections)
    
    result = {
        "total_detections": len(detections),
        "classified_detections": len([td for td in tile_detections 
                                      if td.region != Region.UNKNOWN]),
        "regions": {},
    }
    
    for region in Region:
        region_tiles = [td for td in tile_detections if td.region == region]
        if region_tiles:
            result["regions"][region.value] = {
                "count": len(region_tiles),
                "tiles": [td.tile_code for td in region_tiles],
                "avg_confidence": sum(td.confidence for td in region_tiles) / len(region_tiles),
            }
    
    return result


def report_unclassified_detections(
    tile_detections: List[TileDetection],
    verbose: bool = True
) -> Dict[str, Any]:
    """
    报告未被划分到任何区域的检测结果（UNKNOWN）    
    Args:
        tile_detections: 带区域信息的检测结果列表（已过滤掉FILTERED）
        verbose: 是否输出详细信息到控制台
        
    Returns:
        包含未分类检测信息的字典
    """
    # 找出所有UNKNOWN区域的检测
    unknown_detections = [td for td in tile_detections if td.region == Region.UNKNOWN]
    
    total_count = len(tile_detections)
    unknown_count = len(unknown_detections)
    classified_count = total_count - unknown_count
    
    result = {
        "total_detections": total_count,
        "classified_detections": classified_count,
        "unclassified_detections": unknown_count,
        "classification_rate": (classified_count / total_count * 100) if total_count > 0 else 0,
        "unclassified_details": []
    }
    
    if unknown_detections:
        for td in unknown_detections:
            result["unclassified_details"].append({
                "tile": td.tile_code,
                "confidence": td.confidence,
                "bbox": td.bbox,
                "center": td.center
            })
        
        if verbose:
            print(f"   总检测数: {total_count}")
            print(f"   已分类: {classified_count} ({result['classification_rate']:.1f}%)")
            print(f"   未分类: {unknown_count} ({100 - result['classification_rate']:.1f}%)")
            for i, td in enumerate(unknown_detections, 1):
                x1, y1, x2, y2 = td.bbox
                print(f"     {i}. {td.tile_code} "
                      f"(置信度: {td.confidence:.3f}, "
                      f"中心点: ({td.center[0]:.1f}, {td.center[1]:.1f}), "
                      f"bbox: [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}])")
    
    return result
