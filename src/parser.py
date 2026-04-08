"""
JSON数据解析器

解析新格式的视频检测数据JSON文件
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from .models import RunMeta, GameVideo, VideoMeta, Frame, Detection


class DataParser:
    """数据解析器"""
    
    def __init__(self):
        self.run_meta: Optional[RunMeta] = None
        self.videos: List[GameVideo] = []
    
    def parse_file(self, filepath: str) -> Tuple[RunMeta, List[GameVideo]]:
        """
        解析JSON文件
        
        Args:
            filepath: JSON文件路径
            
        Returns:
            (RunMeta, List[GameVideo]): 运行元数据和游戏视频列表
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"文件不存在: {filepath}")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return self.parse_data(data)
    
    def parse_data(self, data: Dict[str, Any]) -> Tuple[RunMeta, List[GameVideo]]:
        """
        解析JSON数据
        
        Args:
            data: JSON数据字典
            
        Returns:
            (RunMeta, List[GameVideo]): 运行元数据和游戏视频列表
        """
        # 解析运行元数据
        self.run_meta = RunMeta.from_dict(data.get("run_meta", {}))
        
        # 解析所有视频
        self.videos = []
        for video_data in data.get("videos", []):
            video = self._parse_video(video_data)
            if video:
                self.videos.append(video)
        
        return self.run_meta, self.videos
    
    def _parse_video(self, video_data: Dict[str, Any]) -> Optional[GameVideo]:
        """
        解析单个视频数据
        
        Args:
            video_data: 视频数据字典
            
        Returns:
            GameVideo对象，如果解析失败返回None
        """
        try:
            return GameVideo.from_dict(video_data)
        except Exception as e:
            print(f"解析视频数据失败: {e}")
            return None
    
    def get_video_by_id(self, game_id: str) -> Optional[GameVideo]:
        """
        根据游戏ID获取视频
        
        Args:
            game_id: 游戏ID
            
        Returns:
            GameVideo对象，如果不存在返回None
        """
        for video in self.videos:
            if video.game_id == game_id:
                return video
        return None
    
    def get_video_ids(self) -> List[str]:
        """获取所有视频的游戏ID列表"""
        return [video.game_id for video in self.videos]
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取解析统计信息
        
        Returns:
            统计信息字典
        """
        if not self.run_meta:
            return {}
        
        total_frames = sum(video.frame_count for video in self.videos)
        total_detections = sum(
            sum(len(frame.detections) for frame in video.frames)
            for video in self.videos
        )
        
        return {
            "video_count": len(self.videos),
            "total_frames": total_frames,
            "total_detections": total_detections,
            "avg_frames_per_video": total_frames / len(self.videos) if self.videos else 0,
            "avg_detections_per_frame": total_detections / total_frames if total_frames else 0,
            "run_meta": {
                "created_at": self.run_meta.created_at,
                "model": self.run_meta.model,
                "scale_width": self.run_meta.scale_width,
            }
        }


class FrameIterator:
    """帧迭代器，用于按时间顺序遍历帧"""
    
    def __init__(self, video: GameVideo):
        self.video = video
        self.frames = sorted(video.frames, key=lambda f: f.timestamp_sec)
        self.index = 0
    
    def __iter__(self):
        return self
    
    def __next__(self) -> Frame:
        if self.index >= len(self.frames):
            raise StopIteration
        frame = self.frames[self.index]
        self.index += 1
        return frame
    
    def __len__(self) -> int:
        return len(self.frames)
    
    def reset(self):
        """重置迭代器"""
        self.index = 0
    
    def peek(self) -> Optional[Frame]:
        """查看下一帧但不移动指针"""
        if self.index >= len(self.frames):
            return None
        return self.frames[self.index]
    
    def get_frame_at(self, timestamp: float, tolerance: float = 0.5) -> Optional[Frame]:
        """
        获取指定时间戳附近的帧
        
        Args:
            timestamp: 时间戳
            tolerance: 时间容差
            
        Returns:
            Frame对象，如果不存在返回None
        """
        for frame in self.frames:
            if abs(frame.timestamp_sec - timestamp) <= tolerance:
                return frame
        return None


# filepath直接传文件名（因为在同一目录）

def load_json_data(filepath: str) -> Tuple[RunMeta, List[GameVideo]]:
    """
    便捷函数：加载并解析JSON数据
    
    Args:
        filepath: JSON文件路径
        
    Returns:
        (RunMeta, List[GameVideo]): 运行元数据和游戏视频列表
    """
    parser = DataParser()
    return parser.parse_file(filepath)


def validate_detection_data(video: GameVideo) -> List[str]:
    """
    验证检测数据的完整性
    
    Args:
        video: 游戏视频数据
        
    Returns:
        警告信息列表
    """
    warnings = []
    
    # 检查帧数
    if video.frame_count == 0:
        warnings.append(f"视频 {video.game_id} 没有帧数据")
        return warnings
    
    # 检查时间戳连续性
    timestamps = [f.timestamp_sec for f in video.frames]
    sorted_timestamps = sorted(timestamps)
    
    if timestamps != sorted_timestamps:
        warnings.append(f"视频 {video.game_id} 的帧时间戳未按顺序排列")
    
    # 检查检测数量
    empty_frame_count = sum(1 for f in video.frames if len(f.detections) == 0)
    if empty_frame_count > len(video.frames) * 0.5:
        warnings.append(
            f"视频 {video.game_id} 有 {empty_frame_count}/{video.frame_count} "
            f"个帧没有检测结果"
        )
    
    return warnings
