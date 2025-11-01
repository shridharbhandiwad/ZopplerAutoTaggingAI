"""
Transformer model for radar data classification.

Self-attention for capturing long-range dependencies in sequences.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer."""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerClassifier(nn.Module):
    """
    Transformer-based classifier for radar sequences.
    
    Uses self-attention to capture long-range dependencies in:
    - IQ sequences
    - Track trajectories
    - Feature time series
    """
    
    def __init__(self,
                 input_size: int,
                 d_model: int = 128,
                 nhead: int = 8,
                 num_layers: int = 4,
                 dim_feedforward: int = 512,
                 num_classes: int = 8,
                 dropout: float = 0.1,
                 max_seq_len: int = 1024):
        """
        Initialize Transformer classifier.
        
        Args:
            input_size: Input feature dimension
            d_model: Dimension of model (must be divisible by nhead)
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            dim_feedforward: Dimension of feedforward network
            num_classes: Number of target classes
            dropout: Dropout rate
            max_seq_len: Maximum sequence length
        """
        super(TransformerClassifier, self).__init__()
        
        self.d_model = d_model
        self.input_size = input_size
        
        # Input projection
        self.input_proj = nn.Linear(input_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_model, 256)
        self.fc2 = nn.Linear(256, num_classes)
        
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def forward(self, x, mask: Optional[torch.Tensor] = None):
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, seq_len, input_size)
            mask: Optional attention mask
            
        Returns:
            Output logits (batch_size, num_classes)
        """
        # Project input to d_model
        x = self.input_proj(x)
        x = x * math.sqrt(self.d_model)  # Scale
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer encoding
        x = self.transformer_encoder(x, src_key_padding_mask=mask)
        
        # Global average pooling over sequence
        x = torch.mean(x, dim=1)
        
        # Classification
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


class VisionTransformer(nn.Module):
    """
    Vision Transformer for 2D radar data (spectrograms, Range-Doppler maps).
    
    Divides image into patches and processes with transformer.
    """
    
    def __init__(self,
                 img_size: tuple = (256, 256),
                 patch_size: int = 16,
                 in_channels: int = 1,
                 d_model: int = 256,
                 nhead: int = 8,
                 num_layers: int = 6,
                 num_classes: int = 8,
                 dropout: float = 0.1):
        """
        Initialize Vision Transformer.
        
        Args:
            img_size: Input image size (height, width)
            patch_size: Size of patches
            in_channels: Number of input channels
            d_model: Model dimension
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            num_classes: Number of target classes
            dropout: Dropout rate
        """
        super(VisionTransformer, self).__init__()
        
        self.patch_size = patch_size
        self.d_model = d_model
        
        # Calculate number of patches
        self.num_patches_h = img_size[0] // patch_size
        self.num_patches_w = img_size[1] // patch_size
        self.num_patches = self.num_patches_h * self.num_patches_w
        
        # Patch embedding
        patch_dim = in_channels * patch_size * patch_size
        self.patch_embed = nn.Linear(patch_dim, d_model)
        
        # Class token
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        # Positional embedding
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches + 1, d_model))
        self.dropout = nn.Dropout(dropout)
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Classification head
        self.fc = nn.Linear(d_model, num_classes)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, channels, height, width)
            
        Returns:
            Output logits (batch_size, num_classes)
        """
        batch_size = x.shape[0]
        
        # Extract patches
        x = x.unfold(2, self.patch_size, self.patch_size).unfold(3, self.patch_size, self.patch_size)
        x = x.contiguous().view(batch_size, -1, x.shape[1] * self.patch_size * self.patch_size)
        
        # Patch embedding
        x = self.patch_embed(x)
        
        # Add class token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # Add positional embedding
        x = x + self.pos_embed
        x = self.dropout(x)
        
        # Transformer
        x = self.transformer(x)
        
        # Use class token for classification
        cls_output = x[:, 0]
        out = self.fc(cls_output)
        
        return out
