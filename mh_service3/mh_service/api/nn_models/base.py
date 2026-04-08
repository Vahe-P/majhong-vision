"""基础组件：ResBlock 残差块"""

import torch
from torch import nn


class ResBlock(nn.Module):
    """
    残差块：Conv1d + BatchNorm + LeakyReLU
    
    参考 reference_train/model/models.py 的设计
    """
    
    def __init__(self, channels: int = 256):
        """
        初始化残差块
        
        Args:
            channels: 通道数，默认256
        """
        super(ResBlock, self).__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding='same'),
            nn.BatchNorm1d(channels),
            nn.LeakyReLU(0.2),
            nn.Conv1d(channels, channels, kernel_size=3, padding='same'),
            nn.BatchNorm1d(channels),
            nn.LeakyReLU(0.2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch, channels, 34)
            
        Returns:
            输出张量 (batch, channels, 34)
        """
        return x + self.layers(x)
