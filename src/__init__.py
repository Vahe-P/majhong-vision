"""
麻将数据处理模块

将视频检测数据还原为完整的决策序列，构建监督学习训练集
"""

__version__ = "2.1.0"

# 延迟导入，避免循环依赖
def __getattr__(name):
    if name in _lazy_imports:
        module_name, attr_name = _lazy_imports[name]
        import importlib
        module = importlib.import_module(module_name, __package__)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

_lazy_imports = {
    # 数据模型
    "Detection": (".models", "Detection"),
    "Frame": (".models", "Frame"),
    "GameVideo": (".models", "GameVideo"),
    "GameState": (".models", "GameState"),
    "PlayerAction": (".models", "PlayerAction"),
    "DecisionRecord": (".models", "DecisionRecord"),
    "ActionType": (".models", "ActionType"),
    "Region": (".models", "Region"),
    "TILE_NAMES": (".models", "TILE_NAMES"),
    "TileDetection": (".models", "TileDetection"),
    "VideoMeta": (".models", "VideoMeta"),
    "RunMeta": (".models", "RunMeta"),
    # 核心模块
    "DataParser": (".parser", "DataParser"),
    "load_json_data": (".parser", "load_json_data"),
    "RegionDetector": (".region_detector", "RegionDetector"),
    "RegionConfig": (".region_detector", "RegionConfig"),
    "StateTracker": (".state_tracker", "StateTracker"),
    "ActionRecognizer": (".action_recognizer", "ActionRecognizer"),
    "DataExporter": (".exporter", "DataExporter"),
    "BatchExporter": (".exporter", "BatchExporter"),
    "RecordBuilder": (".exporter", "RecordBuilder"),
    # 分局检测
    "GameSplitter": (".game_splitter", "GameSplitter"),
    "GameRound": (".game_splitter", "GameRound"),
    "SplitConfig": (".game_splitter", "SplitConfig"),
    "split_video_into_rounds": (".game_splitter", "split_video_into_rounds"),
}

__all__ = list(_lazy_imports.keys())
