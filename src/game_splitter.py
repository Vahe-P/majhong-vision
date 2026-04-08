"""
游戏分局检测器

自动检测一个长视频中的多局游戏边界，将视频数据分割成独立的游戏局
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
from collections import Counter

from .models import GameVideo, VideoMeta, Frame, Detection, GameState
from .region_detector import RegionDetector
from .state_tracker import StateTracker, TrackingConfig


@dataclass
class GameRound:
    """单局游戏数据"""
    video_id: str           # 原视频ID
    round_index: int        # 局号
    start_frame_idx: int    # 起始帧索引
    end_frame_idx: int      # 结束帧索引
    start_timestamp: float  # 起始时间戳
    end_timestamp: float    # 结束时间戳
    frames: List[Frame] = field(default_factory=list)
    
    @property
    def game_id(self) -> str:
        """获取游戏ID（视频ID + 局号）"""
        # 从视频ID中提取基础名称
        import os
        basename = os.path.basename(self.video_id)
        name_without_ext = os.path.splitext(basename)[0]
        return f"{name_without_ext}_round{self.round_index:03d}"
    
    @property
    def frame_count(self) -> int:
        """帧数"""
        return len(self.frames)
    
    @property
    def duration_sec(self) -> float:
        """持续时间（秒）"""
        return self.end_timestamp - self.start_timestamp
    
    def to_game_video(self, original_meta: VideoMeta) -> GameVideo:
        """
        转换为 GameVideo 对象，复用原视频的元数据
        
        Args:
            original_meta: 原视频的元数据
            
        Returns:
            GameVideo 对象
        """
        # 创建新的元数据，修改ID和路径以包含局号
        new_meta = VideoMeta(
            video_id=self.game_id,
            path=original_meta.path,
            orig_width=original_meta.orig_width,
            orig_height=original_meta.orig_height,
            scaled_width=original_meta.scaled_width,
            scaled_height=original_meta.scaled_height,
            fps=original_meta.fps,
            duration_sec=self.duration_sec,
            start_sec=self.start_timestamp,
            interval_sec=original_meta.interval_sec
        )
        
        return GameVideo(meta=new_meta, frames=self.frames)


@dataclass
class SplitConfig:
    """分局检测配置"""
    # 检测阈值
    min_confidence: float = 0.5
    
    # 分局检测条件
    # 牌河清空
    min_discard_before: int = 3          # 之前牌河最少有多少张
    max_discard_after: int = 1           # 之后牌河最多有多少张
    
    # 手牌数量突变
    few_hand_tiles: int = 5              # 少手牌阈值
    many_hand_tiles: int = 11            # 多手牌阈值
    
    # 检测数量骤降
    min_detection_drop_ratio: float = 0.5  # 检测数量下降比例阈值
    
    # 连续几帧满足条件才确认分局
    confirm_frames: int = 2
    
    # 最小局长度
    min_round_frames: int = 10
    
    # 是否在分局点前后扩展帧
    extend_boundary: int = 1
    
    # 合并相邻分局点的阈值，避免同一分局点被检测多次
    merge_threshold: int = 5
    
    # 详细日志
    verbose: bool = True


class GameSplitter:
    """游戏分局检测器"""
    
    def __init__(
        self,
        region_detector: Optional[RegionDetector] = None,
        config: Optional[SplitConfig] = None
    ):
        self.region_detector = region_detector or RegionDetector()
        self.config = config or SplitConfig()
        
        # 状态追踪器
        tracker_config = TrackingConfig(
            min_confidence=self.config.min_confidence,
            filter_incomplete_frames=False,  # 分局检测时不过滤帧
            collect_unclassified=False       # 分局检测时不收集未分类数据
        )
        self.tracker = StateTracker(
            region_detector=self.region_detector,
            config=tracker_config
        )
    
    def split_video(self, video: GameVideo) -> List[GameRound]:
        """
        将视频分割成多个游戏局
        
        Args:
            video: 游戏视频数据
            
        Returns:
            游戏局列表
        """
        if video.frame_count == 0:
            return []
        
        # 根据视频分辨率缩放区域配置
        if video.meta.orig_width > 0 and video.meta.orig_height > 0:
            self.region_detector.scale_to_resolution(
                video.meta.orig_width, 
                video.meta.orig_height
            )
        
        # 按时间戳排序帧
        sorted_frames = sorted(video.frames, key=lambda f: f.timestamp_sec)
        
        # 处理所有帧，生成状态序列
        states = []
        for frame in sorted_frames:
            state = self.tracker.process_frame(frame)
            states.append(state)
        
        # 检测分局点
        split_points = self._detect_split_points(states, sorted_frames)
        
        if self.config.verbose:
            print(f"  视频 {video.meta.video_id}: "
                  f"检测到 {len(split_points)} 个分局点")
        
        # 根据分局点创建游戏局
        rounds = self._create_rounds(
            video.meta.video_id,
            sorted_frames,
            split_points
        )
        
        if self.config.verbose:
            print(f"  分割成 {len(rounds)} 局游戏")
            for r in rounds:
                print(f"    - {r.game_id}: "
                      f"帧 {r.start_frame_idx}-{r.end_frame_idx}, "
                      f"时间 {r.start_timestamp:.1f}s-{r.end_timestamp:.1f}s, "
                      f"共 {r.frame_count} 帧")
        
        return rounds
    
    def _detect_split_points(
        self,
        states: List[GameState],
        frames: List[Frame]
    ) -> List[int]:
        """
        检测分局点
        
        Args:
            states: 状态序列
            frames: 帧序列
            
        Returns:
            分局点帧索引列表（每个分局点是新一局的第一帧）
        """
        split_points = []
        n = len(states)
        
        if n < 2:
            return []
        
        # 滑动窗口检测分局特征
        i = 1
        while i < n:
            is_split = False
            split_reason = ""
            
            prev_state = states[i - 1]
            curr_state = states[i]
            
            # 特征1：牌河清空
            prev_discards = (len(prev_state.discard_self) + 
                           len(prev_state.discard_left) + 
                           len(prev_state.discard_right))
            curr_discards = (len(curr_state.discard_self) + 
                           len(curr_state.discard_left) + 
                           len(curr_state.discard_right))
            
            if (prev_discards >= self.config.min_discard_before and 
                curr_discards <= self.config.max_discard_after):
                is_split = True
                split_reason = f"牌河清空: {prev_discards} -> {curr_discards}"
            
            # 特征2：手牌数量突变（从少变多）
            prev_hand = len(prev_state.hand)
            curr_hand = len(curr_state.hand)
            
            if (prev_hand <= self.config.few_hand_tiles and 
                curr_hand >= self.config.many_hand_tiles):
                is_split = True
                split_reason = f"手牌突增: {prev_hand} -> {curr_hand}"
            
            # 特征3：明牌清空 + 牌河清空（同时发生）
            prev_melds = (len(prev_state.melds) + 
                        len(prev_state.meld_left) + 
                        len(prev_state.meld_right))
            curr_melds = (len(curr_state.melds) + 
                        len(curr_state.meld_left) + 
                        len(curr_state.meld_right))
            
            if (prev_melds > 0 and curr_melds == 0 and 
                prev_discards >= 2 and curr_discards <= 1):
                is_split = True
                split_reason = f"明牌+牌河清空: 明牌{prev_melds}->{curr_melds}, 牌河{prev_discards}->{curr_discards}"
            
            # 特征4：检测数量骤降后恢复（可能有过渡画面）
            if i >= 2:
                prev_prev_det = len(frames[i-2].detections)
                prev_det = len(frames[i-1].detections)
                curr_det = len(frames[i].detections)
                
                # 中间帧检测数量骤降
                if prev_prev_det > 10 and prev_det < prev_prev_det * 0.3 and curr_det > prev_det * 2:
                    # 检查是否同时有牌河/手牌变化
                    if curr_discards <= 2 and curr_hand >= 10:
                        is_split = True
                        split_reason = f"过渡画面后新局: 检测{prev_prev_det}->{prev_det}->{curr_det}"
            
            if is_split:
                # 确认分局：检查后续几帧是否也满足"新局"特征
                if self._confirm_split(states, i):
                    split_points.append((i, split_reason))
                    # 跳过确认帧
                    i += self.config.confirm_frames
                    continue
            
            i += 1
        
        # 合并相邻的分局点
        merged_points = self._merge_nearby_splits(split_points)
        
        if self.config.verbose:
            for idx, reason in merged_points:
                timestamp = states[idx].timestamp
                print(f"    分局点 @ 帧{idx} (时间 {timestamp:.1f}s): {reason}")
        
        return [idx for idx, _ in merged_points]
    
    def _merge_nearby_splits(
        self, 
        split_points: List[Tuple[int, str]]
    ) -> List[Tuple[int, str]]:
        """
        合并相邻的分局点
        
        Args:
            split_points: (帧索引, 原因) 列表
            
        Returns:
            合并后的列表
        """
        if not split_points:
            return []
        
        merged = []
        current_group = [split_points[0]]
        
        for point in split_points[1:]:
            # 检查是否与当前组相邻
            if point[0] - current_group[-1][0] <= self.config.merge_threshold:
                current_group.append(point)
            else:
                # 从当前组选择最佳分局点（取最后一个，通常是"手牌突增"的点）
                merged.append(current_group[-1])
                current_group = [point]
        
        # 处理最后一组
        if current_group:
            merged.append(current_group[-1])
        
        return merged
    
    def _confirm_split(self, states: List[GameState], start_idx: int) -> bool:
        """
        确认分局点：检查后续几帧是否持续满足新局特征
        
        Args:
            states: 状态序列
            start_idx: 候选分局点索引
            
        Returns:
            是否确认为分局点
        """
        confirm_count = min(self.config.confirm_frames, len(states) - start_idx)
        
        for i in range(confirm_count):
            state = states[start_idx + i]
            
            # 新局特征：牌河较少
            total_discards = (len(state.discard_self) + 
                            len(state.discard_left) + 
                            len(state.discard_right))
            
            # 新局开始时牌河应该很少
            if total_discards > 5:
                return False
        
        return True
    
    def _create_rounds(
        self,
        video_id: str,
        frames: List[Frame],
        split_points: List[int]
    ) -> List[GameRound]:
        """
        根据分局点创建游戏局
        
        Args:
            video_id: 视频ID
            frames: 帧序列
            split_points: 分局点列表
            
        Returns:
            游戏局列表
        """
        rounds = []
        n = len(frames)
        
        # 添加起始点和结束点
        boundaries = [0] + split_points + [n]
        
        for i in range(len(boundaries) - 1):
            start_idx = boundaries[i]
            end_idx = boundaries[i + 1]
            
            # 应用边界扩展（但不超出范围）
            actual_start = max(0, start_idx - self.config.extend_boundary) if i > 0 else start_idx
            actual_end = min(n, end_idx + self.config.extend_boundary) if i < len(boundaries) - 2 else end_idx
            
            # 检查最小局长度
            if actual_end - actual_start < self.config.min_round_frames:
                if self.config.verbose:
                    print(f"    跳过过短的局: 帧 {actual_start}-{actual_end} "
                          f"(仅 {actual_end - actual_start} 帧)")
                continue
            
            round_frames = frames[actual_start:actual_end]
            
            game_round = GameRound(
                video_id=video_id,
                round_index=len(rounds),
                start_frame_idx=actual_start,
                end_frame_idx=actual_end,
                start_timestamp=round_frames[0].timestamp_sec if round_frames else 0.0,
                end_timestamp=round_frames[-1].timestamp_sec if round_frames else 0.0,
                frames=round_frames
            )
            
            rounds.append(game_round)
        
        return rounds
    
    def split_all_videos(
        self,
        videos: List[GameVideo]
    ) -> Tuple[List[GameRound], Dict[str, List[GameRound]]]:
        """
        分割所有视频
        
        Args:
            videos: 视频列表
            
        Returns:
            (所有游戏局列表, 按视频ID分组的游戏局字典)
        """
        all_rounds = []
        rounds_by_video = {}
        
        for video in videos:
            rounds = self.split_video(video)
            all_rounds.extend(rounds)
            rounds_by_video[video.meta.video_id] = rounds
        
        return all_rounds, rounds_by_video


def split_video_into_rounds(
    video: GameVideo,
    region_detector: Optional[RegionDetector] = None,
    config: Optional[SplitConfig] = None
) -> List[GameVideo]:
    """
    便捷函数：将视频分割成多个 GameVideo 对象
    
    Args:
        video: 原视频
        region_detector: 区域检测器
        config: 分局配置
        
    Returns:
        GameVideo 列表，每个代表一局游戏
    """
    splitter = GameSplitter(region_detector=region_detector, config=config)
    rounds = splitter.split_video(video)
    
    # 转换为 GameVideo 对象
    return [r.to_game_video(video.meta) for r in rounds]
