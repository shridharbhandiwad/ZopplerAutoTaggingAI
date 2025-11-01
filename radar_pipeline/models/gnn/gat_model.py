"""
Graph Attention Network for radar data.

Uses attention mechanism to weigh neighbor importance.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class GraphAttentionLayer(nn.Module):
    """Single graph attention layer."""
    
    def __init__(self, in_features: int, out_features: int, num_heads: int = 4, dropout: float = 0.1):
        super(GraphAttentionLayer, self).__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.dropout = dropout
        
        # Multi-head attention
        self.W = nn.Linear(in_features, out_features * num_heads, bias=False)
        self.a = nn.Parameter(torch.zeros(size=(num_heads, 2 * out_features, 1)))
        
        self.leakyrelu = nn.LeakyReLU(0.2)
        self.dropout_layer = nn.Dropout(dropout)
        
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
    
    def forward(self, x, adj):
        """
        Forward pass.
        
        Args:
            x: Node features (batch_size, num_nodes, in_features)
            adj: Adjacency matrix (batch_size, num_nodes, num_nodes)
            
        Returns:
            Updated node features
        """
        batch_size, num_nodes, _ = x.shape
        
        # Linear transformation
        h = self.W(x)  # (batch, nodes, out_features * num_heads)
        h = h.view(batch_size, num_nodes, self.num_heads, self.out_features)
        h = h.permute(0, 2, 1, 3)  # (batch, heads, nodes, out_features)
        
        # Attention mechanism
        h_i = h.unsqueeze(3).expand(-1, -1, -1, num_nodes, -1)  # (batch, heads, nodes, nodes, out)
        h_j = h.unsqueeze(2).expand(-1, -1, num_nodes, -1, -1)  # (batch, heads, nodes, nodes, out)
        
        # Concatenate and compute attention scores
        h_cat = torch.cat([h_i, h_j], dim=-1)  # (batch, heads, nodes, nodes, 2*out)
        
        # Attention coefficients
        e = torch.matmul(h_cat, self.a.unsqueeze(0))  # (batch, heads, nodes, nodes, 1)
        e = e.squeeze(-1)  # (batch, heads, nodes, nodes)
        e = self.leakyrelu(e)
        
        # Mask attention based on adjacency
        adj_expanded = adj.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
        e = torch.where(adj_expanded > 0, e, torch.tensor(-1e9).to(x.device))
        
        # Softmax
        attention = F.softmax(e, dim=-1)
        attention = self.dropout_layer(attention)
        
        # Aggregate
        h_prime = torch.matmul(attention, h)  # (batch, heads, nodes, out_features)
        h_prime = h_prime.permute(0, 2, 1, 3)  # (batch, nodes, heads, out_features)
        h_prime = h_prime.reshape(batch_size, num_nodes, -1)  # (batch, nodes, heads * out_features)
        
        return h_prime


class GAT(nn.Module):
    """
    Graph Attention Network for track/clutter fusion.
    
    Learns to attend to relevant neighbors dynamically.
    """
    
    def __init__(self,
                 input_dim: int,
                 hidden_dim: int = 64,
                 num_heads: int = 4,
                 num_layers: int = 3,
                 num_classes: int = 8,
                 dropout: float = 0.5):
        """
        Initialize GAT.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension per attention head
            num_heads: Number of attention heads
            num_layers: Number of GAT layers
            num_classes: Number of target classes
            dropout: Dropout rate
        """
        super(GAT, self).__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        
        # GAT layers
        self.gat_layers = nn.ModuleList()
        
        # First layer
        self.gat_layers.append(
            GraphAttentionLayer(input_dim, hidden_dim, num_heads, dropout)
        )
        
        # Hidden layers
        for _ in range(num_layers - 1):
            self.gat_layers.append(
                GraphAttentionLayer(hidden_dim * num_heads, hidden_dim, num_heads, dropout)
            )
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Classification head
        self.fc = nn.Linear(hidden_dim * num_heads, num_classes)
        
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
        # Apply GAT layers
        for i, gat in enumerate(self.gat_layers):
            x = gat(x, adj)
            if i < len(self.gat_layers) - 1:
                x = F.elu(x)
                x = self.dropout(x)
        
        # Graph-level pooling
        x = torch.mean(x, dim=1)
        
        # Classification
        x = self.fc(x)
        
        return x
    
    def forward_with_attention(self, x, adj):
        """
        Forward pass returning attention weights.
        
        Args:
            x: Node features
            adj: Adjacency matrix
            
        Returns:
            Tuple of (logits, attention_weights)
        """
        attention_weights = []
        
        for i, gat in enumerate(self.gat_layers):
            x = gat(x, adj)
            # Note: Would need to modify GAT layer to return attention
            if i < len(self.gat_layers) - 1:
                x = F.elu(x)
                x = self.dropout(x)
        
        x = torch.mean(x, dim=1)
        logits = self.fc(x)
        
        return logits, attention_weights
