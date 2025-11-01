"""
RNN models for sequential radar data.

LSTM and GRU for track sequences and temporal patterns.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class LSTM(nn.Module):
    """
    LSTM model for sequential radar data.
    
    Suitable for:
    - Track sequences
    - Temporal IQ patterns
    - Time-series features
    """
    
    def __init__(self,
                 input_size: int,
                 hidden_size: int = 128,
                 num_layers: int = 2,
                 num_classes: int = 8,
                 dropout: float = 0.5,
                 bidirectional: bool = True):
        """
        Initialize LSTM.
        
        Args:
            input_size: Input feature dimension
            hidden_size: Hidden state size
            num_layers: Number of LSTM layers
            num_classes: Number of target classes
            dropout: Dropout rate
            bidirectional: Use bidirectional LSTM
        """
        super(LSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Attention mechanism (optional)
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        self.attention = nn.Linear(lstm_output_size, 1)
        
        # Classifier
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(lstm_output_size, 128)
        self.fc2 = nn.Linear(128, num_classes)
        
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, sequence_length, input_size)
            
        Returns:
            Output logits (batch_size, num_classes)
        """
        # LSTM
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Attention pooling
        attention_weights = F.softmax(self.attention(lstm_out), dim=1)
        attended = torch.sum(attention_weights * lstm_out, dim=1)
        
        # Classifier
        out = F.relu(self.fc1(attended))
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out


class GRU(nn.Module):
    """
    GRU model for sequential radar data.
    
    Lighter alternative to LSTM with similar performance.
    """
    
    def __init__(self,
                 input_size: int,
                 hidden_size: int = 128,
                 num_layers: int = 2,
                 num_classes: int = 8,
                 dropout: float = 0.5,
                 bidirectional: bool = True):
        """
        Initialize GRU.
        
        Args:
            input_size: Input feature dimension
            hidden_size: Hidden state size
            num_layers: Number of GRU layers
            num_classes: Number of target classes
            dropout: Dropout rate
            bidirectional: Use bidirectional GRU
        """
        super(GRU, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # GRU layers
        self.gru = nn.GRU(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Attention
        gru_output_size = hidden_size * 2 if bidirectional else hidden_size
        self.attention = nn.Linear(gru_output_size, 1)
        
        # Classifier
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(gru_output_size, 128)
        self.fc2 = nn.Linear(128, num_classes)
        
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, sequence_length, input_size)
            
        Returns:
            Output logits (batch_size, num_classes)
        """
        # GRU
        gru_out, hidden = self.gru(x)
        
        # Attention pooling
        attention_weights = F.softmax(self.attention(gru_out), dim=1)
        attended = torch.sum(attention_weights * gru_out, dim=1)
        
        # Classifier
        out = F.relu(self.fc1(attended))
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out


class CNN_LSTM(nn.Module):
    """
    Hybrid CNN-LSTM model.
    
    CNN for spatial feature extraction, LSTM for temporal modeling.
    """
    
    def __init__(self,
                 input_channels: int = 2,
                 num_classes: int = 8,
                 cnn_filters: list = [64, 128],
                 lstm_hidden: int = 128,
                 lstm_layers: int = 2,
                 dropout: float = 0.5):
        """
        Initialize CNN-LSTM.
        
        Args:
            input_channels: Number of input channels
            num_classes: Number of target classes
            cnn_filters: Number of filters in CNN layers
            lstm_hidden: LSTM hidden size
            lstm_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super(CNN_LSTM, self).__init__()
        
        # CNN feature extractor
        self.cnn_layers = nn.ModuleList()
        in_channels = input_channels
        
        for filters in cnn_filters:
            self.cnn_layers.append(nn.Sequential(
                nn.Conv1d(in_channels, filters, 7, padding=3),
                nn.BatchNorm1d(filters),
                nn.ReLU(),
                nn.MaxPool1d(2)
            ))
            in_channels = filters
        
        # LSTM
        self.lstm = nn.LSTM(
            cnn_filters[-1],
            lstm_hidden,
            lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=True
        )
        
        # Classifier
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_hidden * 2, num_classes)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, channels, length)
            
        Returns:
            Output logits (batch_size, num_classes)
        """
        # CNN feature extraction
        for cnn in self.cnn_layers:
            x = cnn(x)
        
        # Reshape for LSTM: (batch, length, features)
        x = x.permute(0, 2, 1)
        
        # LSTM
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Use final hidden state
        if self.lstm.bidirectional:
            hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            hidden = hidden[-1]
        
        # Classifier
        out = self.dropout(hidden)
        out = self.fc(out)
        
        return out
