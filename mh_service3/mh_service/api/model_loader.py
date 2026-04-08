"""模型加载器：加载和管理训练好的模型"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .nn_models.discard_model import DiscardModel
from .nn_models.furo_model import FuroModel
from .nn_models.hu_model import HuModel

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent

logger = logging.getLogger(__name__)


class ModelLoader:
    """
    模型加载器
    
    负责加载和管理三个训练好的模型：
    - discard-model: 出牌模型
    - furo-model: 副露模型（吃/碰/杠）
    - hu-model: 胡牌模型
    """
    
    def __init__(self, output_dir: Optional[str] = None):
        """
        初始化模型加载器
        
        Args:
            output_dir: 模型输出目录，默认为 PROJECT_ROOT/output
        """
        self.output_dir = Path(output_dir) if output_dir else PROJECT_ROOT / "output"
        
        # 自动检测设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"使用设备: {self.device}")
        
        # 模型实例
        self.discard_model: Optional[DiscardModel] = None
        self.furo_model: Optional[FuroModel] = None
        self.hu_model: Optional[HuModel] = None
        
        # 模型配置
        self.discard_config: Dict = {}
        self.furo_config: Dict = {}
        self.hu_config: Dict = {}
        
        # 加载所有模型
        self._load_all_models()
    
    def _load_all_models(self):
        """加载所有模型"""
        self._load_discard_model()
        self._load_furo_model()
        self._load_hu_model()
        logger.info("所有模型加载完成")
    
    def _load_discard_model(self):
        """加载出牌模型"""
        model_dir = self.output_dir / "discard-model"
        config_path = model_dir / "config.json"
        checkpoint_path = model_dir / "checkpoints" / "best.pt"
        
        if not config_path.exists():
            raise FileNotFoundError(f"出牌模型配置文件不存在: {config_path}")
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"出牌模型权重文件不存在: {checkpoint_path}")
        
        # 读取配置
        with open(config_path, 'r') as f:
            self.discard_config = json.load(f)
        
        # 创建模型
        self.discard_model = DiscardModel(
            in_channels=self.discard_config['in_channels'],
            num_layers=self.discard_config.get('num_layers', 20),
            hidden_channels=self.discard_config.get('hidden_channels', 256)
        )
        
        # 加载权重
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.discard_model.load_state_dict(checkpoint['state_dict'])
        self.discard_model.to(self.device)
        self.discard_model.eval()
        
        logger.info(f"出牌模型加载成功: in_channels={self.discard_config['in_channels']}")
    
    def _load_furo_model(self):
        """加载副露模型"""
        model_dir = self.output_dir / "furo-model"
        config_path = model_dir / "config.json"
        checkpoint_path = model_dir / "checkpoints" / "best.pt"
        
        if not config_path.exists():
            raise FileNotFoundError(f"副露模型配置文件不存在: {config_path}")
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"副露模型权重文件不存在: {checkpoint_path}")
        
        # 读取配置
        with open(config_path, 'r') as f:
            self.furo_config = json.load(f)
        
        # 创建模型
        self.furo_model = FuroModel(
            in_channels=self.furo_config['in_channels'],
            num_layers=self.furo_config.get('num_layers', 20),
            hidden_channels=self.furo_config.get('hidden_channels', 256)
        )
        
        # 加载权重
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.furo_model.load_state_dict(checkpoint['state_dict'])
        self.furo_model.to(self.device)
        self.furo_model.eval()
        
        logger.info(f"副露模型加载成功: in_channels={self.furo_config['in_channels']}")
    
    def _load_hu_model(self):
        """加载胡牌模型"""
        model_dir = self.output_dir / "hu-model"
        config_path = model_dir / "config.json"
        checkpoint_path = model_dir / "checkpoints" / "best.pt"
        
        if not config_path.exists():
            raise FileNotFoundError(f"胡牌模型配置文件不存在: {config_path}")
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"胡牌模型权重文件不存在: {checkpoint_path}")
        
        # 读取配置
        with open(config_path, 'r') as f:
            self.hu_config = json.load(f)
        
        # 创建模型
        self.hu_model = HuModel(
            in_channels=self.hu_config['in_channels'],
            num_layers=self.hu_config.get('num_layers', 20),
            hidden_channels=self.hu_config.get('hidden_channels', 256)
        )
        
        # 加载权重
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.hu_model.load_state_dict(checkpoint['state_dict'])
        self.hu_model.to(self.device)
        self.hu_model.eval()
        
        logger.info(f"胡牌模型加载成功: in_channels={self.hu_config['in_channels']}")
    
    @torch.no_grad()
    def predict_discard(
        self, 
        features: np.ndarray, 
        available_mask: Optional[np.ndarray] = None,
        top_k: int = 5
    ) -> Tuple[int, float, List[Tuple[int, float]]]:
        """
        预测出牌
        
        Args:
            features: 特征张量 (channels, 34) 或 (batch, channels, 34)
            available_mask: 可用牌掩码 (34,) 或 (batch, 34)
            top_k: 返回前k个候选
            
        Returns:
            (best_tile, confidence, candidates)
            - best_tile: 最佳出牌的tile_type (0-33)
            - confidence: 置信度
            - candidates: [(tile_type, score), ...] 候选列表
        """
        # 确保维度正确
        if features.ndim == 2:
            features = features[np.newaxis, ...]  # (1, channels, 34)
        
        # 转换为张量
        x = torch.from_numpy(features).float().to(self.device)
        
        # 前向传播
        logits = self.discard_model(x)  # (batch, 34)
        probs = torch.softmax(logits, dim=1)  # (batch, 34)
        
        # 应用可用牌掩码
        if available_mask is not None:
            if available_mask.ndim == 1:
                available_mask = available_mask[np.newaxis, ...]
            mask = torch.from_numpy(available_mask).float().to(self.device)
            probs = probs * mask
            # 重新归一化
            probs = probs / (probs.sum(dim=1, keepdim=True) + 1e-8)
        
        # 获取预测结果
        probs_np = probs[0].cpu().numpy()
        best_tile = int(np.argmax(probs_np))
        confidence = float(probs_np[best_tile])
        
        # 获取top_k候选
        top_indices = np.argsort(probs_np)[::-1][:top_k]
        candidates = [(int(idx), float(probs_np[idx])) for idx in top_indices]
        
        return best_tile, confidence, candidates
    
    @torch.no_grad()
    def predict_furo(
        self, 
        features: np.ndarray
    ) -> Tuple[List[int], float, np.ndarray]:
        """
        预测副露牌组
        
        Args:
            features: 特征张量 (channels, 34) 或 (batch, channels, 34)
            
        Returns:
            (tiles, confidence, tile_probs)
            - tiles: 预测的牌组 [tile1, tile2, tile3, tile4]，34表示空
            - confidence: 置信度（4张牌概率的几何平均）
            - tile_probs: 每张牌的概率 (4,)
        """
        # 确保维度正确
        if features.ndim == 2:
            features = features[np.newaxis, ...]  # (1, channels, 34)
        
        # 转换为张量
        x = torch.from_numpy(features).float().to(self.device)
        
        # 前向传播
        logits = self.furo_model(x)  # (batch, 4, 35)
        probs = torch.softmax(logits, dim=-1)  # (batch, 4, 35)
        
        # 获取预测结果
        predictions = torch.argmax(logits, dim=-1)  # (batch, 4)
        tiles = predictions[0].cpu().numpy().tolist()
        
        # 计算每张牌的概率
        probs_np = probs[0].cpu().numpy()  # (4, 35)
        tile_probs = np.array([probs_np[i, tiles[i]] for i in range(4)])
        
        # 计算置信度（几何平均）
        # 只考虑非空牌
        valid_probs = [tile_probs[i] for i in range(4) if tiles[i] < 34]
        if valid_probs:
            confidence = float(np.exp(np.mean(np.log(np.array(valid_probs) + 1e-8))))
        else:
            confidence = 0.0
        
        return tiles, confidence, tile_probs
    
    @torch.no_grad()
    def predict_hu(
        self, 
        features: np.ndarray,
        threshold: float = 0.5
    ) -> Tuple[bool, float]:
        """
        预测是否胡牌
        
        Args:
            features: 特征张量 (channels, 34) 或 (batch, channels, 34)
            threshold: 决策阈值
            
        Returns:
            (should_hu, probability)
            - should_hu: 是否应该胡牌
            - probability: 胡牌概率
        """
        # 确保维度正确
        if features.ndim == 2:
            features = features[np.newaxis, ...]  # (1, channels, 34)
        
        # 转换为张量
        x = torch.from_numpy(features).float().to(self.device)
        
        # 前向传播
        logits = self.hu_model(x)  # (batch, 1)
        prob = torch.sigmoid(logits).squeeze()  # scalar
        
        probability = float(prob.cpu().numpy())
        should_hu = probability > threshold
        
        return should_hu, probability
    
    def get_model_info(self) -> Dict:
        """获取模型信息"""
        return {
            "device": str(self.device),
            "discard_model": {
                "in_channels": self.discard_config.get('in_channels'),
                "num_layers": self.discard_config.get('num_layers'),
                "hidden_channels": self.discard_config.get('hidden_channels'),
            },
            "furo_model": {
                "in_channels": self.furo_config.get('in_channels'),
                "num_layers": self.furo_config.get('num_layers'),
                "hidden_channels": self.furo_config.get('hidden_channels'),
            },
            "hu_model": {
                "in_channels": self.hu_config.get('in_channels'),
                "num_layers": self.hu_config.get('num_layers'),
                "hidden_channels": self.hu_config.get('hidden_channels'),
            },
        }


# 全局模型加载器实例（懒加载）
_model_loader: Optional[ModelLoader] = None


def get_model_loader() -> ModelLoader:
    """获取全局模型加载器实例"""
    global _model_loader
    if _model_loader is None:
        _model_loader = ModelLoader()
    return _model_loader
