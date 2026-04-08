"""
主程序入口

批量处理视频分析数据，生成训练数据集
"""

import os
import sys
import argparse
from pathlib import Path
from typing import List, Dict, Optional, Any
from datetime import datetime

from .parser import DataParser, load_json_data, validate_detection_data
from .region_detector import RegionDetector, RegionConfig
from .state_tracker import StateTracker, TrackingConfig
from .action_recognizer import ActionRecognizer, ActionRecognitionConfig
from .exporter import (
    DataExporter, BatchExporter, RecordBuilder, 
    export_processing_report, export_frame_states
)
from .models import DecisionRecord, GameVideo, GameState, PlayerAction
from .game_splitter import GameSplitter, SplitConfig, split_video_into_rounds
from typing import Tuple


def process_single_game(
    video: GameVideo,
    region_detector: RegionDetector,
    action_recognizer: ActionRecognizer,
    tracker: StateTracker = None,
    verbose: bool = False
) -> Tuple[List[GameState], List[DecisionRecord]]:
    """
    处理单局游戏数据
    
    Args:
        video: 游戏视频数据
        region_detector: 区域检测器
        action_recognizer: 动作识别器
        tracker: 状态追踪器（可选，用于共享未分类数据收集）
        verbose: 是否输出详细信息
        
    Returns:
        (状态列表, 决策记录列表)
    """
    game_id = video.game_id
    
    if verbose:
        print(f"  处理游戏: {game_id}")
        print(f"    帧数: {video.frame_count}")
    
    # 使用传入的追踪器或创建新的
    if tracker is None:
        tracker = StateTracker(region_detector=region_detector)
    
    # 处理视频，生成状态序列
    states = tracker.process_video(video)
    
    if verbose:
        print(f"    状态数: {len(states)}")
    
    # 识别动作
    action_results = action_recognizer.recognize_sequence(states)
    
    if verbose:
        print(f"    动作帧数: {len(action_results)}")
    
    # 构建决策记录
    record_builder = RecordBuilder(game_id)
    
    # 1. 记录第一帧的初始状态
    if states:
        from .models import PlayerAction, ActionType
        init_action = PlayerAction(
            action_type=ActionType.INIT,  # 初始状态
            tile=None,
            player_id=0,
            timestamp=states[0].timestamp,
        )
        record_builder.add_record(states[0], init_action)
    
    # 2. 记录所有玩家的动作
    for frame_idx, state, actions in action_results:
        for action in actions:
            record_builder.add_record(state, action)
    
    records = record_builder.get_records()
    
    if verbose:
        print(f"    决策记录: {len(records)}")
    
    return states, records


def process_all(
    input_path: str,
    output_dir: str,
    config_path: Optional[str] = None,
    formats: List[str] = None,
    verbose: bool = False,
    export_per_game: bool = False,
    split_games: bool = True
) -> Dict[str, Any]:
    """
    处理所有数据
    
    Args:
        input_path: 输入JSON文件路径
        output_dir: 输出目录
        config_path: 配置文件路径（可选）
        formats: 输出格式列表
        verbose: 是否输出详细信息
        export_per_game: 是否按游戏分别导出
        split_games: 是否自动分局
        
    Returns:
        处理结果信息
    """
    if formats is None:
        formats = ["json", "jsonl", "csv"]
    
    print("=" * 50)
    print("麻将数据处理系统 v2.1")
    print("=" * 50)
    print(f"输入文件: {input_path}")
    print(f"输出目录: {output_dir}")
    print(f"输出格式: {', '.join(formats)}")
    print(f"自动分局: {'启用' if split_games else '禁用'}")
    print()
    
    # 加载配置
    if config_path and Path(config_path).exists():
        print(f"加载配置: {config_path}")
        region_config = RegionConfig.from_yaml(config_path)
    else:
        print("使用默认配置")
        region_config = RegionConfig()
    
    # 初始化组件
    region_detector = RegionDetector(region_config)
    action_recognizer = ActionRecognizer()
    batch_exporter = BatchExporter(output_dir)
    
    # 创建共享的状态追踪器（用于收集未分类数据）
    shared_tracker = StateTracker(region_detector=region_detector)
    
    # 加载数据
    print()
    print("正在加载数据...")

    parser = DataParser()
    run_meta, videos = parser.parse_file(input_path)
    
    stats = parser.get_statistics()
    print(f"  视频数量: {stats['video_count']}")
    print(f"  总帧数: {stats['total_frames']}")
    print(f"  总检测数: {stats['total_detections']}")
    print()
    
    # 验证数据
    print("验证数据...")
    for video in videos:
        warnings = validate_detection_data(video)
        for w in warnings:
            print(f"  警告: {w}")
    print()
    
    # 自动分局检测
    games_to_process = []
    split_stats = {"total_videos": len(videos), "total_rounds": 0, "split_details": []}
    
    if split_games:
        print("自动分局检测...")
        split_config = SplitConfig(verbose=verbose)
        game_splitter = GameSplitter(
            region_detector=region_detector,
            config=split_config
        )
        
        for video in videos:
            try:
                # 将视频分割成多局
                round_videos = split_video_into_rounds(
                    video, 
                    region_detector=region_detector,
                    config=split_config
                )
                
                if len(round_videos) > 1:
                    split_stats["split_details"].append({
                        "video_id": video.meta.video_id,
                        "rounds": len(round_videos)
                    })
                    if verbose:
                        print(f"  {video.game_id}: 分割为 {len(round_videos)} 局")
                
                games_to_process.extend(round_videos)
                split_stats["total_rounds"] += len(round_videos)
                
            except Exception as e:
                print(f"  分局检测失败 [{video.game_id}]: {str(e)}")
                # 分局失败时，保留原视频作为一局
                games_to_process.append(video)
                split_stats["total_rounds"] += 1
        
        print(f"  共 {len(videos)} 个视频 -> {split_stats['total_rounds']} 局游戏")
        print()
    else:
        # 不分局，每个视频作为一局
        games_to_process = videos
        split_stats["total_rounds"] = len(videos)
    
    # 创建中间结果目录
    intermediate_dir = Path(output_dir) / "intermediate"
    intermediate_dir.mkdir(parents=True, exist_ok=True)
    
    # 处理每局游戏
    print("处理游戏...")
    processed_count = 0
    error_count = 0
    
    for i, game in enumerate(games_to_process, 1):
        try:
            if verbose:
                print(f"[{i}/{len(games_to_process)}]")
            
            states, records = process_single_game(
                game, 
                region_detector, 
                action_recognizer,
                tracker=shared_tracker,
                verbose=verbose
            )
            
            batch_exporter.add_game_records(records)
            
            # 导出每帧状态（中间结果）
            frame_states_path = export_frame_states(
                str(intermediate_dir),
                game.game_id,
                states
            )
            if verbose:
                print(f"    中间结果: {frame_states_path}")
            
            processed_count += 1
            
        except Exception as e:
            print(f"  错误 [{game.game_id}]: {str(e)}")
            error_count += 1
    
    print()
    print("=" * 50)
    print(f"处理完成")
    print(f"  原始视频数: {split_stats['total_videos']}")
    print(f"  处理局数: {split_stats['total_rounds']}")
    print(f"  成功: {processed_count}")
    print(f"  失败: {error_count}")
    print(f"  总记录数: {len(batch_exporter.all_records)}")
    print()
    
    # 导出数据
    print("导出数据...")
    outputs = batch_exporter.export_all(
        formats=formats,
        export_per_game=export_per_game
    )
    
    for fmt, path in outputs.items():
        if fmt != "per_game":
            print(f"  {fmt}: {path}")
    
    if export_per_game and "per_game" in outputs:
        print(f"  per_game: {len(outputs['per_game'])} 个游戏")
    
    # 导出处理报告
    export_stats = batch_exporter.get_statistics()
    export_stats["run_info"] = {
        "input_path": input_path,
        "config_path": config_path,
        "split_games_enabled": split_games,
        "original_videos": split_stats["total_videos"],
        "total_rounds": split_stats["total_rounds"],
        "processed_games": processed_count,
        "failed_games": error_count,
        "split_details": split_stats.get("split_details", []),
    }
    
    report_path = export_processing_report(output_dir, export_stats)
    print(f"  报告: {report_path}")
    
    # 保存未分类检测报告
    if shared_tracker.all_unclassified_data:
        unclassified_path = Path(output_dir) / "unclassified_detections.jsonl"
        shared_tracker.save_unclassified_report(str(unclassified_path))
    
    print()
    
    return {
        "outputs": outputs,
        "statistics": export_stats,
        "report_path": report_path,
    }


def main():
    """主函数"""

    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='输入JSON文件路径'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='output/training_data',
        help='输出目录（默认: output/training_data）'
    )
    
    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config/regions.yaml',
        help='区域配置文件路径（默认: config/regions.yaml）'
    )
    
    parser.add_argument(
        '--format', '-f',
        type=str,
        default='json,jsonl,csv',
        help='输出格式，逗号分隔（默认: json,jsonl,csv）'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='显示详细处理信息'
    )
    
    parser.add_argument(
        '--per-game',
        action='store_true',
        help='按游戏分别导出文件'
    )
    
    parser.add_argument(
        '--no-split',
        action='store_true',
        help='禁用自动分局检测'
    )
    
    args = parser.parse_args()
    
    # 检查输入文件
    if not Path(args.input).exists():
        print(f"错误: 输入文件不存在: {args.input}")
        sys.exit(1)
    
    # 解析输出格式
    formats = [f.strip() for f in args.format.split(',')]
    valid_formats = ['json', 'jsonl', 'csv']
    for fmt in formats:
        if fmt not in valid_formats:
            print(f"警告: 不支持的格式 '{fmt}'，忽略")
            formats.remove(fmt)
    
    if not formats:
        formats = ['json']
    
    # 检查配置文件
    config_path = args.config if Path(args.config).exists() else None
    
    # 执行处理
    try:
        result = process_all(
            input_path=args.input,
            output_dir=args.output,
            config_path=config_path,
            formats=formats,
            verbose=args.verbose,
            export_per_game=args.per_game,
            split_games=not args.no_split,
        )
        
        print("处理成功完成!")
        
    except Exception as e:
        print(f"处理失败: {str(e)}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
