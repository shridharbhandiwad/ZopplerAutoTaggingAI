"""
Model training pipeline for classical and deep learning models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Dict, Any, Optional, Callable
from pathlib import Path
import logging
import json
from tqdm import tqdm

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Universal model trainer for classical ML and deep learning models.
    
    Handles:
    - Training loop with validation
    - Early stopping
    - Checkpointing
    - Metrics tracking
    - Learning rate scheduling
    """
    
    def __init__(self,
                 model: Any,
                 device: str = 'cpu',
                 checkpoint_dir: Optional[Path] = None):
        """
        Initialize trainer.
        
        Args:
            model: Model to train (PyTorch or sklearn)
            device: Device for PyTorch models
            checkpoint_dir: Directory for checkpoints
        """
        self.model = model
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        
        if self.checkpoint_dir:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.is_pytorch = isinstance(model, nn.Module)
        
        if self.is_pytorch:
            self.model.to(device)
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }
        
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def train_sklearn(self,
                     X_train: np.ndarray,
                     y_train: np.ndarray,
                     X_val: Optional[np.ndarray] = None,
                     y_val: Optional[np.ndarray] = None,
                     feature_names: Optional[list] = None):
        """
        Train sklearn model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            feature_names: Feature names
        """
        self.logger.info("Training sklearn model...")
        
        # Train model
        if hasattr(self.model, 'fit'):
            if X_val is not None and hasattr(self.model, 'fit') and 'eval_set' in self.model.fit.__code__.co_varnames:
                # XGBoost with validation
                self.model.fit(
                    X_train, y_train,
                    eval_set=(X_val, y_val),
                    feature_names=feature_names
                )
            else:
                # Standard fit
                self.model.fit(X_train, y_train, feature_names=feature_names)
        else:
            raise ValueError("Model does not have a fit method")
        
        # Evaluate
        train_acc = self.model.model.score(X_train, y_train) if hasattr(self.model, 'model') else 0
        val_acc = self.model.model.score(X_val, y_val) if X_val is not None and hasattr(self.model, 'model') else 0
        
        self.logger.info(f"Training complete. Train acc: {train_acc:.4f}, Val acc: {val_acc:.4f}")
        
        return {
            'train_acc': train_acc,
            'val_acc': val_acc
        }
    
    def train_pytorch(self,
                     train_loader: DataLoader,
                     val_loader: Optional[DataLoader] = None,
                     num_epochs: int = 50,
                     learning_rate: float = 0.001,
                     optimizer_type: str = 'adam',
                     early_stopping_patience: int = 10,
                     save_best: bool = True):
        """
        Train PyTorch model.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs
            learning_rate: Learning rate
            optimizer_type: Optimizer type ('adam', 'sgd', 'adamw')
            early_stopping_patience: Early stopping patience
            save_best: Save best model checkpoint
            
        Returns:
            Training history
        """
        self.logger.info(f"Training PyTorch model for {num_epochs} epochs...")
        
        # Setup optimizer
        if optimizer_type == 'adam':
            optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        elif optimizer_type == 'sgd':
            optimizer = optim.SGD(self.model.parameters(), lr=learning_rate, momentum=0.9)
        elif optimizer_type == 'adamw':
            optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")
        
        # Loss function
        criterion = nn.CrossEntropyLoss()
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(num_epochs):
            # Train
            train_loss, train_acc = self._train_epoch(train_loader, criterion, optimizer)
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            
            # Validate
            if val_loader:
                val_loss, val_acc = self._validate_epoch(val_loader, criterion)
                self.history['val_loss'].append(val_loss)
                self.history['val_acc'].append(val_acc)
                
                # Learning rate scheduling
                scheduler.step(val_loss)
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    
                    if save_best and self.checkpoint_dir:
                        self._save_checkpoint(epoch, val_loss, 'best_model.pth')
                else:
                    patience_counter += 1
                
                self.logger.info(
                    f"Epoch {epoch+1}/{num_epochs} - "
                    f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                    f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
                )
                
                if patience_counter >= early_stopping_patience:
                    self.logger.info(f"Early stopping triggered at epoch {epoch+1}")
                    break
            else:
                self.logger.info(
                    f"Epoch {epoch+1}/{num_epochs} - "
                    f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}"
                )
        
        # Save final model
        if self.checkpoint_dir:
            self._save_checkpoint(epoch, train_loss, 'final_model.pth')
            self._save_history()
        
        return self.history
    
    def _train_epoch(self, train_loader: DataLoader, criterion, optimizer) -> tuple:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            optimizer.zero_grad()
            output = self.model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
        
        avg_loss = total_loss / len(train_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def _validate_epoch(self, val_loader: DataLoader, criterion) -> tuple:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                output = self.model(data)
                loss = criterion(output, target)
                
                total_loss += loss.item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        
        avg_loss = total_loss / len(val_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def _save_checkpoint(self, epoch: int, loss: float, filename: str):
        """Save model checkpoint."""
        checkpoint_path = self.checkpoint_dir / filename
        
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'loss': loss,
            'history': self.history
        }, checkpoint_path)
        
        self.logger.debug(f"Saved checkpoint: {checkpoint_path}")
    
    def _save_history(self):
        """Save training history."""
        history_path = self.checkpoint_dir / 'training_history.json'
        
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def load_checkpoint(self, checkpoint_path: Path):
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.history = checkpoint.get('history', self.history)
        
        self.logger.info(f"Loaded checkpoint from {checkpoint_path}")
