"""副露模型：预测吃/碰/杠具体使用哪几张牌"""

import torch
from torch import nn
from typing import Tuple, List
from .base import ResBlock


# 牌类型常量
NUM_TILE_TYPES = 34  # 0-33 表示具体的牌
EMPTY_TILE = 34      # 34 表示空（用于填充不足4张的情况）
NUM_OUTPUT_CLASSES = 35  # 包括空标记


class FuroModel(nn.Module):
    """
    副露模型（吃/碰/杠）- 预测具体使用哪几张牌
    
    输入: (batch, in_channels, 34) - 特征张量（包含触发牌信息）
    输出: (batch, 4, 35) - 预测4张牌，每张牌是35分类（0-33为牌类型，34为空）
    
    使用 CrossEntropyLoss 进行训练（4个独立的分类任务）
    
    示例：
    - 吃: 手牌有 6,7，动作牌是 8 -> 预测 [6, 7, 8, 34(空)]
    - 碰: 手牌有 9,9，动作牌是 9 -> 预测 [9, 9, 9, 34(空)]
    - 杠: 手牌有 9,9,9，动作牌是 9 -> 预测 [9, 9, 9, 9]
    """
    
    def __init__(self, in_channels: int, num_layers: int = 20, hidden_channels: int = 256):
        """
        初始化副露模型
        
        Args:
            in_channels: 输入通道数（包含额外的触发牌通道）
            num_layers: ResBlock 层数，默认20
            hidden_channels: 隐藏层通道数，默认256
        """
        super(FuroModel, self).__init__()
        
        self.in_channels = in_channels
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        self.num_output_tiles = 4  # 最多预测4张牌
        self.num_classes = NUM_OUTPUT_CLASSES  # 35类（34种牌 + 1个空）
        
        # 输入卷积层
        self.in_conv = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=3, padding='same'),
            nn.BatchNorm1d(hidden_channels),
            nn.LeakyReLU(0.2)
        )
        
        # 残差块堆叠
        self.res_blocks = nn.Sequential(
            *[ResBlock(hidden_channels) for _ in range(num_layers)]
        )
        
        # 共享的特征提取层
        self.shared_conv = nn.Sequential(
            nn.Conv1d(hidden_channels, 64, kernel_size=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2)
        )
        
        # 共享的全连接特征层
        self.shared_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 34, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
        )
        
        # 4个独立的输出头，每个预测一张牌
        self.tile_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(512, 256),
                nn.BatchNorm1d(256),
                nn.LeakyReLU(0.2),
                nn.Linear(256, self.num_classes)  # 35类
            )
            for _ in range(self.num_output_tiles)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch, in_channels, 34)
            
        Returns:
            输出张量 (batch, 4, 35) - 每个位置的牌分类 logits
        """
        # 特征提取
        x = self.in_conv(x)
        x = self.res_blocks(x)
        x = self.shared_conv(x)
        x = self.shared_fc(x)  # (batch, 512)
        
        # 4个独立的预测头
        outputs = []
        for head in self.tile_heads:
            out = head(x)  # (batch, 35)
            outputs.append(out)
        
        # 堆叠成 (batch, 4, 35)
        return torch.stack(outputs, dim=1)
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        预测具体的牌组合
        
        Args:
            x: 输入张量 (batch, in_channels, 34)
            
        Returns:
            预测结果 (batch, 4)，每个位置是牌的类型 (0-34，34表示空)
        """
        logits = self.forward(x)  # (batch, 4, 35)
        return torch.argmax(logits, dim=-1)  # (batch, 4)
    
    def predict_with_probs(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        预测具体的牌组合，并返回概率
        
        Args:
            x: 输入张量 (batch, in_channels, 34)
            
        Returns:
            (predictions, probabilities)
            - predictions: (batch, 4) 预测的牌类型
            - probabilities: (batch, 4) 对应的概率
        """
        logits = self.forward(x)  # (batch, 4, 35)
        probs = torch.softmax(logits, dim=-1)  # (batch, 4, 35)
        predictions = torch.argmax(logits, dim=-1)  # (batch, 4)
        
        # 获取每个位置预测的概率
        batch_size = x.size(0)
        pred_probs = torch.zeros(batch_size, 4, device=x.device)
        for i in range(4):
            pred_probs[:, i] = probs[:, i, predictions[:, i].long()].diag()
        
        return predictions, pred_probs
    
    def get_config(self) -> dict:
        """获取模型配置"""
        return {
            'in_channels': self.in_channels,
            'num_layers': self.num_layers,
            'hidden_channels': self.hidden_channels,
            'num_output_tiles': self.num_output_tiles,
            'num_classes': self.num_classes,
        }


class FuroBinaryModel(nn.Module):
    """
    副露二分类模型 - 保留旧版本，用于判断是否执行副露
    
    输入: (batch, in_channels, 34) - 特征张量（包含触发牌信息）
    输出: (batch, 1) - 是否执行副露的概率
    """
    
    def __init__(self, in_channels: int, num_layers: int = 20, hidden_channels: int = 256):
        super(FuroBinaryModel, self).__init__()
        
        self.in_channels = in_channels
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        
        # 输入卷积层
        self.in_conv = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=3, padding='same'),
            nn.BatchNorm1d(hidden_channels),
            nn.LeakyReLU(0.2)
        )
        
        # 残差块堆叠
        self.res_blocks = nn.Sequential(
            *[ResBlock(hidden_channels) for _ in range(num_layers)]
        )
        
        # 输出卷积层
        self.out_conv = nn.Sequential(
            nn.Conv1d(hidden_channels, 3, kernel_size=1),
            nn.BatchNorm1d(3),
            nn.LeakyReLU(0.2)
        )
        
        # 全连接层
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 34, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1)
        )
        
        self.threshold = 0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.in_conv(x)
        x = self.res_blocks(x)
        x = self.out_conv(x)
        x = self.fc(x)
        return x
    
    def predict(self, x: torch.Tensor, threshold: float = None) -> torch.Tensor:
        if threshold is None:
            threshold = self.threshold
        logits = self.forward(x)
        probs = torch.sigmoid(logits.squeeze(1))
        return (probs > threshold).long()
    
    def get_proba(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        return torch.sigmoid(logits.squeeze(1))
    
    def set_threshold(self, threshold: float):
        self.threshold = threshold
    
    def get_config(self) -> dict:
        return {
            'in_channels': self.in_channels,
            'num_layers': self.num_layers,
            'hidden_channels': self.hidden_channels,
            'threshold': self.threshold,
        }
