"""
数据导出器

将处理结果导出为多种格式（JSON, JSONL, CSV）
"""

import json
import csv
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

from .models import DecisionRecord, GameState, PlayerAction


class DataExporter:
    """数据导出器"""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def export_json(
        self, 
        records: List[DecisionRecord], 
        filename: str = "training_data.json",
        indent: int = 2
    ) -> str:
        """
        导出为JSON格式
        
        Args:
            records: 决策记录列表
            filename: 输出文件名
            indent: 缩进空格数
            
        Returns:
            输出文件路径
        """
        output_path = self.output_dir / filename
        
        data = [record.to_dict() for record in records]
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)
        
        return str(output_path)
    
    def export_jsonl(
        self, 
        records: List[DecisionRecord], 
        filename: str = "training_data.jsonl"
    ) -> str:
        """
        导出为JSONL格式（每行一条记录）
        
        Args:
            records: 决策记录列表
            filename: 输出文件名
            
        Returns:
            输出文件路径
        """
        output_path = self.output_dir / filename
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for record in records:
                line = json.dumps(record.to_dict(), ensure_ascii=False)
                f.write(line + '\n')
        
        return str(output_path)
    
    def export_csv(
        self, 
        records: List[DecisionRecord], 
        filename: str = "training_data.csv"
    ) -> str:
        """
        导出为CSV格式
        
        Args:
            records: 决策记录列表
            filename: 输出文件名
            
        Returns:
            输出文件路径
        """
        output_path = self.output_dir / filename
        
        if not records:
            return str(output_path)
        
        # CSV字段
        fieldnames = [
            "gameid", "step", "player_id", 
            "hand", 
            "discards_player_0", "discards_player_1", "discards_player_2",
            "melds_player_0", "melds_player_1", "melds_player_2",
            "godtile", "action_type", "actiontile", "timestamp"
        ]
        
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for record in records:
                row = {
                    "gameid": record.gameid,
                    "step": record.step,
                    "player_id": record.player_id,
                    "hand": "|".join(record.hand),
                    "discards_player_0": "|".join(record.discards.get("player_0", [])),
                    "discards_player_1": "|".join(record.discards.get("player_1", [])),
                    "discards_player_2": "|".join(record.discards.get("player_2", [])),
                    "melds_player_0": "|".join(record.melds.get("player_0", [])),
                    "melds_player_1": "|".join(record.melds.get("player_1", [])),
                    "melds_player_2": "|".join(record.melds.get("player_2", [])),
                    "godtile": record.godtile,
                    "action_type": record.action_type,
                    "actiontile": record.actiontile or "",
                    "timestamp": record.timestamp or "",
                }
                writer.writerow(row)
        
        return str(output_path)
    
    def export_all(
        self, 
        records: List[DecisionRecord], 
        base_filename: str = "training_data"
    ) -> Dict[str, str]:
        """
        导出为所有支持的格式
        
        Args:
            records: 决策记录列表
            base_filename: 基础文件名
            
        Returns:
            格式名称到文件路径的映射
        """
        outputs = {}
        
        outputs["json"] = self.export_json(
            records, f"{base_filename}.json"
        )
        outputs["jsonl"] = self.export_jsonl(
            records, f"{base_filename}.jsonl"
        )
        outputs["csv"] = self.export_csv(
            records, f"{base_filename}.csv"
        )
        
        return outputs


class BatchExporter:
    """批量导出器"""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.all_records: List[DecisionRecord] = []
        self.game_records: Dict[str, List[DecisionRecord]] = {}
    
    def add_game_records(self, records: List[DecisionRecord]):
        """
        添加一局游戏的记录
        
        Args:
            records: 决策记录列表
        """
        if not records:
            return
        
        game_id = records[0].gameid
        
        if game_id not in self.game_records:
            self.game_records[game_id] = []
        
        self.game_records[game_id].extend(records)
        self.all_records.extend(records)
    
    def export_all(
        self, 
        formats: List[str] = None,
        export_per_game: bool = False
    ) -> Dict[str, str]:
        """
        导出所有记录
        
        Args:
            formats: 要导出的格式列表，默认全部
            export_per_game: 是否按游戏分别导出
            
        Returns:
            输出文件路径字典
        """
        if formats is None:
            formats = ["json", "jsonl", "csv"]
        
        outputs = {}
        exporter = DataExporter(str(self.output_dir))
        
        # 导出合并数据
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"all_records_{timestamp}"
        
        if "json" in formats:
            outputs["json"] = exporter.export_json(
                self.all_records, f"{base_name}.json"
            )
        if "jsonl" in formats:
            outputs["jsonl"] = exporter.export_jsonl(
                self.all_records, f"{base_name}.jsonl"
            )
        if "csv" in formats:
            outputs["csv"] = exporter.export_csv(
                self.all_records, f"{base_name}.csv"
            )
        
        # 按游戏分别导出
        if export_per_game:
            per_game_dir = self.output_dir / "per_game"
            per_game_dir.mkdir(exist_ok=True)
            
            per_game_exporter = DataExporter(str(per_game_dir))
            outputs["per_game"] = {}
            
            for game_id, records in self.game_records.items():
                game_outputs = per_game_exporter.export_all(records, game_id)
                outputs["per_game"][game_id] = game_outputs
        
        return outputs
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        stats = {
            "total_games": len(self.game_records),
            "total_records": len(self.all_records),
            "records_per_game": {},
            "action_type_distribution": {},
        }
        
        # 每局游戏的记录数
        for game_id, records in self.game_records.items():
            stats["records_per_game"][game_id] = len(records)
        
        # 动作类型分布
        for record in self.all_records:
            action = record.action_type
            if action not in stats["action_type_distribution"]:
                stats["action_type_distribution"][action] = 0
            stats["action_type_distribution"][action] += 1
        
        return stats


class RecordBuilder:
    """决策记录构建器"""
    
    def __init__(self, game_id: str):
        self.game_id = game_id
        self.step_counter = 0
        self.records: List[DecisionRecord] = []
    
    def create_record(
        self, 
        state: GameState, 
        action: PlayerAction
    ) -> DecisionRecord:
        """
        从状态和动作创建决策记录
        
        Args:
            state: 游戏状态
            action: 玩家动作
            
        Returns:
            DecisionRecord
        """
        self.step_counter += 1
        
        return DecisionRecord(
            gameid=self.game_id,
            step=self.step_counter,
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
    
    def add_record(
        self, 
        state: GameState, 
        action: PlayerAction
    ) -> DecisionRecord:
        """
        创建并添加一条记录
        
        Args:
            state: 游戏状态
            action: 玩家动作
            
        Returns:
            创建的DecisionRecord
        """
        record = self.create_record(state, action)
        self.records.append(record)
        return record
    
    def get_records(self) -> List[DecisionRecord]:
        """获取所有记录"""
        return self.records.copy()
    
    def reset(self):
        """重置构建器"""
        self.step_counter = 0
        self.records = []


def export_processing_report(
    output_dir: str,
    statistics: Dict[str, Any],
    filename: str = "processing_report.json"
) -> str:
    """
    导出处理报告
    
    Args:
        output_dir: 输出目录
        statistics: 统计信息
        filename: 文件名
        
    Returns:
        输出文件路径
    """
    output_path = Path(output_dir) / filename
    
    report = {
        "generated_at": datetime.now().isoformat(),
        "statistics": statistics,
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    return str(output_path)


def export_frame_states(
    output_dir: str,
    game_id: str,
    states: List[GameState],
    filename: str = None
) -> str:
    """
    导出每帧的状态数据（中间结果）
    
    Args:
        output_dir: 输出目录
        game_id: 游戏ID
        states: 游戏状态列表（每帧一个）
        filename: 文件名（可选）
        
    Returns:
        输出文件路径
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if filename is None:
        filename = f"{game_id}_frame_states.jsonl"
    
    filepath = output_path / filename
    
    with open(filepath, 'w', encoding='utf-8') as f:
        for i, state in enumerate(states):
            frame_data = {
                "frame_index": i,
                "timestamp": state.timestamp,
                "hand": state.hand,
                "hand_count": len(state.hand),
                "melds": state.melds,
                "meld_count": len(state.melds),
                "discard_self": state.discard_self,
                "discard_left": state.discard_left,
                "discard_right": state.discard_right,
                "godtile": state.godtile,
                "meld_left": state.meld_left,
                "meld_right": state.meld_right,
            }
            line = json.dumps(frame_data, ensure_ascii=False)
            f.write(line + '\n')
    
    return str(filepath)
