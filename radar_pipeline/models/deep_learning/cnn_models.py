"""
CNN models for radar signal classification.

1D CNN for IQ time series, 2D CNN for spectrograms/Range-Doppler maps.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class CNN1D(nn.Module):
    """
    1D CNN for raw IQ time series or feature sequences.
    
    Architecture:
    - Multiple conv1d layers with batch norm and pooling
    - Global average pooling
    - Fully connected classifier
    """
    
    def __init__(self,
                 input_channels: int = 2,  # I and Q channels
                 num_classes: int = 8,
                 num_filters: list = [64, 128, 256],
                 kernel_sizes: list = [7, 5, 3],
                 dropout: float = 0.5):
        """
        Initialize 1D CNN.
        
        Args:
            input_channels: Number of input channels (e.g., 2 for I/Q)
            num_classes: Number of target classes
            num_filters: Number of filters in each conv layer
            kernel_sizes: Kernel sizes for each conv layer
            dropout: Dropout rate
        """
        super(CNN1D, self).__init__()
        
        self.input_channels = input_channels
        self.num_classes = num_classes
        
        # Convolutional layers
        self.conv_layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        
        in_channels = input_channels
        for filters, kernel_size in zip(num_filters, kernel_sizes):
            self.conv_layers.append(
                nn.Conv1d(in_channels, filters, kernel_size, padding=kernel_size//2)
            )
            self.bn_layers.append(nn.BatchNorm1d(filters))
            in_channels = filters
        
        # Pooling and dropout
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(dropout)
        
        # Fully connected layers
        self.fc1 = nn.Linear(num_filters[-1], 256)
        self.fc2 = nn.Linear(256, num_classes)
        
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, channels, length)
            
        Returns:
            Output logits (batch_size, num_classes)
        """
        # Convolutional blocks
        for conv, bn in zip(self.conv_layers, self.bn_layers):
            x = conv(x)
            x = bn(x)
            x = F.relu(x)
            x = self.pool(x)
            x = self.dropout(x)
        
        # Global average pooling
        x = F.adaptive_avg_pool1d(x, 1)
        x = x.squeeze(-1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


class CNN2D(nn.Module):
    """
    2D CNN for spectrograms, Range-Doppler maps, or other 2D representations.
    
    Architecture:
    - Multiple conv2d layers with batch norm and pooling
    - Global average pooling
    - Fully connected classifier
    """
    
    def __init__(self,
                 input_channels: int = 1,
                 num_classes: int = 8,
                 num_filters: list = [32, 64, 128, 256],
                 dropout: float = 0.5):
        """
        Initialize 2D CNN.
        
        Args:
            input_channels: Number of input channels
            num_classes: Number of target classes
            num_filters: Number of filters in each conv layer
            dropout: Dropout rate
        """
        super(CNN2D, self).__init__()
        
        self.input_channels = input_channels
        self.num_classes = num_classes
        
        # Convolutional layers
        self.conv_layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        
        in_channels = input_channels
        for filters in num_filters:
            self.conv_layers.append(nn.Conv2d(in_channels, filters, 3, padding=1))
            self.bn_layers.append(nn.BatchNorm2d(filters))
            in_channels = filters
        
        # Pooling and dropout
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout2d(dropout * 0.5)  # Spatial dropout
        self.dropout_fc = nn.Dropout(dropout)
        
        # Fully connected layers
        self.fc1 = nn.Linear(num_filters[-1], 512)
        self.fc2 = nn.Linear(512, num_classes)
        
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, channels, height, width)
            
        Returns:
            Output logits (batch_size, num_classes)
        """
        # Convolutional blocks
        for conv, bn in zip(self.conv_layers, self.bn_layers):
            x = conv(x)
            x = bn(x)
            x = F.relu(x)
            x = self.pool(x)
            x = self.dropout(x)
        
        # Global average pooling
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout_fc(x)
        x = self.fc2(x)
        
        return x


class ResBlock1D(nn.Module):
    """Residual block for 1D CNN."""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super(ResBlock1D, self).__init__()
        
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # Skip connection
        self.skip = nn.Sequential()
        if in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1),
                nn.BatchNorm1d(out_channels)
            )
    
    def forward(self, x):
        identity = self.skip(x)
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        out = F.relu(out)
        
        return out


class ResNet1D(nn.Module):
    """
    1D ResNet for radar IQ sequences.
    
    More powerful than basic CNN1D, better gradient flow.
    """
    
    def __init__(self,
                 input_channels: int = 2,
                 num_classes: int = 8,
                 num_blocks: list = [2, 2, 2, 2],
                 num_filters: list = [64, 128, 256, 512],
                 dropout: float = 0.5):
        """
        Initialize 1D ResNet.
        
        Args:
            input_channels: Number of input channels
            num_classes: Number of target classes
            num_blocks: Number of residual blocks per stage
            num_filters: Number of filters per stage
            dropout: Dropout rate
        """
        super(ResNet1D, self).__init__()
        
        # Initial convolution
        self.conv1 = nn.Conv1d(input_channels, num_filters[0], 7, padding=3)
        self.bn1 = nn.BatchNorm1d(num_filters[0])
        self.pool = nn.MaxPool1d(2)
        
        # Residual stages
        self.stages = nn.ModuleList()
        in_channels = num_filters[0]
        
        for blocks, filters in zip(num_blocks, num_filters):
            stage = []
            for _ in range(blocks):
                stage.append(ResBlock1D(in_channels, filters))
                in_channels = filters
            self.stages.append(nn.Sequential(*stage))
        
        # Classifier
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters[-1], num_classes)
    
    def forward(self, x):
        # Initial conv
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        
        # Residual stages
        for stage in self.stages:
            x = stage(x)
            x = self.pool(x)
        
        # Global average pooling
        x = F.adaptive_avg_pool1d(x, 1)
        x = x.squeeze(-1)
        
        # Classifier
        x = self.dropout(x)
        x = self.fc(x)
        
        return x
