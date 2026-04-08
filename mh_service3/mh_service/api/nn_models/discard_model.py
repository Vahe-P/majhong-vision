"""出牌模型：预测打出哪张牌"""

import torch
from torch import nn
from .base import ResBlock


class DiscardModel(nn.Module):
    """
    出牌模型
    
    输入: (batch, in_channels, 34) - 特征张量
    输出: (batch, 34) - 34种牌的出牌概率
    
    使用 CrossEntropyLoss 进行训练
    """
    
    def __init__(self, in_channels: int, num_layers: int = 20, hidden_channels: int = 256):
        """
        初始化出牌模型
        
        Args:
            in_channels: 输入通道数
            num_layers: ResBlock 层数，默认20
            hidden_channels: 隐藏层通道数，默认256
        """
        super(DiscardModel, self).__init__()
        
        self.in_channels = in_channels
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        
        # 输入卷积层：将输入通道数映射到隐藏通道数
        self.in_conv = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=3, padding='same'),
            nn.BatchNorm1d(hidden_channels),
            nn.LeakyReLU(0.2)
        )
        
        # 残差块堆叠
        self.res_blocks = nn.Sequential(
            *[ResBlock(hidden_channels) for _ in range(num_layers)]
        )
        
        # 输出卷积层：将隐藏通道数映射到1，输出每种牌的打出概率
        self.out_conv = nn.Sequential(
            nn.Conv1d(hidden_channels, 1, kernel_size=1),
            nn.BatchNorm1d(1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch, in_channels, 34)
            
        Returns:
            输出张量 (batch, 34) - 每种牌的logits
        """
        x = self.in_conv(x)
        x = self.res_blocks(x)
        x = self.out_conv(x)
        return x.squeeze(1)  # (batch, 1, 34) -> (batch, 34)
    
    def predict(self, x: torch.Tensor, available_mask: torch.Tensor = None) -> torch.Tensor:
        """
        预测出牌（带可用牌掩码）
        
        Args:
            x: 输入张量 (batch, in_channels, 34)
            available_mask: 可用牌掩码 (batch, 34)，1表示可用，0表示不可用
            
        Returns:
            预测的牌索引 (batch,)
        """
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)
        
        if available_mask is not None:
            # 将不可用的牌概率设为0
            probs = probs * available_mask
        
        return probs.argmax(dim=1)
    
    def get_config(self) -> dict:
        """获取模型配置"""
        return {
            'in_channels': self.in_channels,
            'num_layers': self.num_layers,
            'hidden_channels': self.hidden_channels,
        }
