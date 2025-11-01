"""
Graph Convolutional Network for radar track/sensor fusion.

Models relationships between tracks or multi-sensor detections.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class GraphConvLayer(nn.Module):
    """Single graph convolutional layer."""
    
    def __init__(self, in_features: int, out_features: int):
        super(GraphConvLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
    
    def forward(self, x, adj):
        """
        Forward pass.
        
        Args:
            x: Node features (batch_size, num_nodes, in_features)
            adj: Adjacency matrix (batch_size, num_nodes, num_nodes)
            
        Returns:
            Updated node features
        """
        # Aggregate neighbor features
        x = torch.bmm(adj, x)
        
        # Apply linear transformation
        x = self.linear(x)
        
        return x


class GCN(nn.Module):
    """
    Graph Convolutional Network for track/clutter fusion.
    
    Use cases:
    - Multi-track relationship modeling
    - Track-clutter association
    - Multi-sensor fusion
    """
    
    def __init__(self,
                 input_dim: int,
                 hidden_dims: list = [128, 128, 64],
                 num_classes: int = 8,
                 dropout: float = 0.5):
        """
        Initialize GCN.
        
        Args:
            input_dim: Input feature dimension per node
            hidden_dims: Hidden layer dimensions
            num_classes: Number of target classes
            dropout: Dropout rate
        """
        super(GCN, self).__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        
        # Graph convolutional layers
        self.conv_layers = nn.ModuleList()
        in_dim = input_dim
        
        for hidden_dim in hidden_dims:
            self.conv_layers.append(GraphConvLayer(in_dim, hidden_dim))
            in_dim = hidden_dim
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Classification head (graph-level)
        self.fc = nn.Linear(hidden_dims[-1], num_classes)
        
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def forward(self, x, adj):
        """
        Forward pass.
        
        Args:
            x: Node features (batch_size, num_nodes, input_dim)
            adj: Adjacency matrix (batch_size, num_nodes, num_nodes)
            
        Returns:
            Output logits (batch_size, num_classes)
        """
        # Apply graph convolutions
        for i, conv in enumerate(self.conv_layers):
            x = conv(x, adj)
            if i < len(self.conv_layers) - 1:
                x = F.relu(x)
                x = self.dropout(x)
        
        # Graph-level pooling (mean)
        x = torch.mean(x, dim=1)
        
        # Classification
        x = self.fc(x)
        
        return x
    
    def forward_node_classification(self, x, adj):
        """
        Forward pass for node-level classification.
        
        Args:
            x: Node features
            adj: Adjacency matrix
            
        Returns:
            Node-level logits (batch_size, num_nodes, num_classes)
        """
        # Apply graph convolutions
        for i, conv in enumerate(self.conv_layers):
            x = conv(x, adj)
            if i < len(self.conv_layers) - 1:
                x = F.relu(x)
                x = self.dropout(x)
        
        # Per-node classification
        x = self.fc(x)
        
        return x


def build_adjacency_matrix(positions: torch.Tensor,
                          k_neighbors: int = 5,
                          distance_threshold: Optional[float] = None) -> torch.Tensor:
    """
    Build adjacency matrix from node positions.
    
    Args:
        positions: Node positions (batch_size, num_nodes, position_dim)
        k_neighbors: Number of nearest neighbors
        distance_threshold: Optional distance threshold for edges
        
    Returns:
        Adjacency matrix (batch_size, num_nodes, num_nodes)
    """
    batch_size, num_nodes, _ = positions.shape
    
    # Compute pairwise distances
    diff = positions.unsqueeze(2) - positions.unsqueeze(1)
    distances = torch.norm(diff, dim=-1)
    
    # Build adjacency
    if distance_threshold is not None:
        # Threshold-based
        adj = (distances < distance_threshold).float()
    else:
        # K-nearest neighbors
        _, indices = torch.topk(distances, k=k_neighbors + 1, largest=False, dim=-1)
        adj = torch.zeros_like(distances)
        adj.scatter_(2, indices, 1.0)
    
    # Remove self-loops
    eye = torch.eye(num_nodes).unsqueeze(0).expand(batch_size, -1, -1).to(positions.device)
    adj = adj * (1 - eye)
    
    # Normalize adjacency matrix (symmetric normalization)
    degree = torch.sum(adj, dim=-1, keepdim=True).clamp(min=1)
    adj = adj / torch.sqrt(degree * degree.transpose(-1, -2))
    
    return adj
