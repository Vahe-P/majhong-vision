"""胡牌模型：预测是否胡牌"""

import torch
from torch import nn
from .base import ResBlock


class HuModel(nn.Module):
    """
    胡牌模型
    
    输入: (batch, in_channels, 34) - 特征张量
    输出: (batch, 1) - 是否胡牌的概率
    
    使用 BCEWithLogitsLoss 进行训练
    
    包括：胡牌和飞鸟两种动作
    """
    
    def __init__(self, in_channels: int, num_layers: int = 20, hidden_channels: int = 256):
        """
        初始化胡牌模型
        
        Args:
            in_channels: 输入通道数
            num_layers: ResBlock 层数，默认20
            hidden_channels: 隐藏层通道数，默认256
        """
        super(HuModel, self).__init__()
        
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
        
        # 全连接层：将 3*34 映射到1（二分类）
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
        
        # 决策阈值
        self.threshold = 0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch, in_channels, 34)
            
        Returns:
            输出张量 (batch, 1) - logits
        """
        x = self.in_conv(x)
        x = self.res_blocks(x)
        x = self.out_conv(x)
        x = self.fc(x)
        return x
    
    def predict(self, x: torch.Tensor, threshold: float = None) -> torch.Tensor:
        """
        预测是否胡牌
        
        Args:
            x: 输入张量 (batch, in_channels, 34)
            threshold: 决策阈值，None则使用模型保存的阈值
            
        Returns:
            预测结果 (batch,)，1表示胡牌，0表示不胡
        """
        if threshold is None:
            threshold = self.threshold
            
        logits = self.forward(x)
        probs = torch.sigmoid(logits.squeeze(1))
        return (probs > threshold).long()
    
    def get_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取胡牌概率
        
        Args:
            x: 输入张量 (batch, in_channels, 34)
            
        Returns:
            概率值 (batch,)
        """
        logits = self.forward(x)
        return torch.sigmoid(logits.squeeze(1))
    
    def set_threshold(self, threshold: float):
        """设置决策阈值"""
        self.threshold = threshold
    
    def get_config(self) -> dict:
        """获取模型配置"""
        return {
            'in_channels': self.in_channels,
            'num_layers': self.num_layers,
            'hidden_channels': self.hidden_channels,
            'threshold': self.threshold,
        }
