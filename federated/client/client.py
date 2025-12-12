"""
Federated Learning Client Implementation
Handles local training and model updates
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Optional, Tuple, Any
import copy
import logging
from torch.utils.data import DataLoader

from models.base import BaseModel
from evaluation.metrics import MetricsCalculator


logger = logging.getLogger(__name__)


class FederatedClient:
    """
    Federated Learning Client that performs local training.
    
    Features:
    - Local model training
    - Support for FedProx (proximal term)
    - Differential privacy
    - Model compression
    """
    
    def __init__(
        self,
        client_id: int,
        model: BaseModel,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        config: Dict[str, Any],
        device: torch.device
    ):
        """
        Initialize federated client.
        
        Args:
            client_id: Unique client identifier
            model: Local model (copy of global model)
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Configuration dictionary
            device: Computing device (CPU/GPU)
        """
        self.client_id = client_id
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Training configuration
        self.local_epochs = config.get('federated', {}).get('local_epochs', 1)
        self.learning_rate = config.get('training', {}).get('optimizer', {}).get('learning_rate', 0.01)
        
        # FedProx configuration
        self.use_fedprox = config.get('federated', {}).get('aggregation', {}).get('algorithm', '') == 'fedprox'
        self.mu = config.get('federated', {}).get('aggregation', {}).get('mu', 0.01)
        self.global_model = None
        
        # Privacy configuration
        self.privacy_enabled = config.get('privacy', {}).get('enabled', False)
        self.clip_norm = config.get('privacy', {}).get('differential_privacy', {}).get('clipping_norm', 1.0)
        
        # Personalization configuration
        self.personalization_enabled = config.get('personalization', {}).get('enabled', False)
        self.personal_model = None
        
        # Metrics
        self.metrics_calculator = MetricsCalculator()
        self.training_history = {'train_loss': [], 'train_accuracy': []}
        
        # Initialize optimizer
        self._initialize_optimizer()
        
        logger.info(f"Initialized Client {client_id} with {len(train_loader.dataset)} samples")
    
    def _initialize_optimizer(self):
        """Initialize optimizer based on configuration."""
        optimizer_config = self.config.get('training', {}).get('optimizer', {})
        optimizer_name = optimizer_config.get('name', 'sgd').lower()
        
        if optimizer_name == 'sgd':
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.learning_rate,
                momentum=float(optimizer_config.get('momentum', 0.9)),
                weight_decay=float(optimizer_config.get('weight_decay', 1e-4)),
                nesterov=optimizer_config.get('nesterov', True)
            )
        elif optimizer_name == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=float(optimizer_config.get('weight_decay', 1e-4))
            )
        elif optimizer_name == 'adamw':
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=float(optimizer_config.get('weight_decay', 1e-4))
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
        
        # Initialize scheduler if enabled
        scheduler_config = self.config.get('training', {}).get('lr_scheduler', {})
        if scheduler_config.get('enabled', True):
            self._initialize_scheduler(scheduler_config)
        else:
            self.scheduler = None
    
    def _initialize_scheduler(self, scheduler_config: Dict[str, Any]):
        """Initialize learning rate scheduler."""
        scheduler_name = scheduler_config.get('name', 'cosine').lower()
        
        if scheduler_name == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=10,
                gamma=0.1
            )
        elif scheduler_name == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.local_epochs,
                eta_min=scheduler_config.get('min_lr', 1e-6)
            )
        elif scheduler_name == 'exponential':
            self.scheduler = optim.lr_scheduler.ExponentialLR(
                self.optimizer,
                gamma=0.95
            )
        else:
            self.scheduler = None
    
    def set_global_model(self, global_parameters: Dict[str, torch.Tensor]):
        """
        Set global model parameters (received from server).
        
        Args:
            global_parameters: Global model parameters
        """
        self.model.set_parameters(global_parameters)
        
        # Store copy for FedProx
        if self.use_fedprox:
            self.global_model = copy.deepcopy(self.model)
            self.global_model.eval()
    
    def train(self, num_epochs: Optional[int] = None) -> Tuple[Dict[str, torch.Tensor], int, Dict[str, float]]:
        """
        Perform local training.
        
        Args:
            num_epochs: Number of local epochs (overrides config if provided)
            
        Returns:
            Tuple of (model updates, number of samples, training metrics)
        """
        if num_epochs is None:
            num_epochs = self.local_epochs
        
        # Move model to device for training
        self.model.to(self.device)
        if self.global_model is not None:
            self.global_model.to(self.device)
            
        if self.device.type == 'cuda':
            logger.debug(f"Client {self.client_id} moved model to CUDA")

        # Re-initialize optimizer to ensure it tracks parameters on the correct device
        self._initialize_optimizer()
        
        self.model.train()

        # Get initial parameters for computing delta
        initial_parameters = self.model.get_parameters()
        
        # Loss function
        criterion = self._get_loss_function()
        
        # Training metrics
        epoch_losses = []
        epoch_accuracies = []
        
        try:
            for epoch in range(num_epochs):
                running_loss = 0.0
                correct = 0
                total = 0
                
                for batch_idx, batch in enumerate(self.train_loader):
                    inputs, labels = batch[0].to(self.device), batch[1].to(self.device)
                    
                    self.optimizer.zero_grad()
                    
                    # Forward pass
                    outputs = self.model(inputs)
                    loss = criterion(outputs, labels)
                    
                    # Add FedProx proximal term
                    if self.use_fedprox and self.global_model is not None:
                        proximal_term = self._compute_proximal_term()
                        loss += proximal_term
                    
                    # Backward pass
                    loss.backward()
                    
                    # Gradient clipping for privacy
                    if self.privacy_enabled:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_norm)
                    
                    self.optimizer.step()
                    
                    # Statistics
                    running_loss += loss.item() * inputs.size(0)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
                
                # Epoch statistics
                epoch_loss = running_loss / len(self.train_loader.dataset)
                epoch_accuracy = 100.0 * correct / total
                
                epoch_losses.append(epoch_loss)
                epoch_accuracies.append(epoch_accuracy)
                
                # Learning rate scheduling
                if self.scheduler is not None:
                    self.scheduler.step()
                
                logger.debug(
                    f"Client {self.client_id} | Epoch {epoch + 1}/{num_epochs} | "
                    f"Loss: {epoch_loss:.4f} | Accuracy: {epoch_accuracy:.2f}%"
                )
            
            # Compute model update (delta)
            final_parameters = self.model.get_parameters()
            model_update = {}
            for key in final_parameters:
                model_update[key] = final_parameters[key] - initial_parameters[key]
            
            # Training metrics
            metrics = {
                'train_loss': sum(epoch_losses) / len(epoch_losses),
                'train_accuracy': sum(epoch_accuracies) / len(epoch_accuracies),
                'num_samples': len(self.train_loader.dataset),
            }
            
            # Validation if available
            if self.val_loader is not None:
                val_metrics = self.evaluate(self.val_loader)
                metrics.update(val_metrics)
            
            # Update history
            self.training_history['train_loss'].append(metrics['train_loss'])
            self.training_history['train_accuracy'].append(metrics['train_accuracy'])
            
            num_samples = len(self.train_loader.dataset)
            
            return model_update, num_samples, metrics
            
        finally:
            # Move model back to CPU to free GPU memory
            self.model.to('cpu')
            if self.global_model is not None:
                self.global_model.to('cpu')
            torch.cuda.empty_cache()
    
    def _get_loss_function(self) -> nn.Module:
        """Get loss function based on configuration."""
        loss_config = self.config.get('training', {}).get('loss', {})
        loss_name = loss_config.get('name', 'cross_entropy').lower()
        
        if loss_name == 'cross_entropy':
            label_smoothing = loss_config.get('label_smoothing', 0.0)
            return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        elif loss_name == 'focal_loss':
            # Custom focal loss implementation would go here
            return nn.CrossEntropyLoss()
        else:
            return nn.CrossEntropyLoss()
    
    def _compute_proximal_term(self) -> torch.Tensor:
        """
        Compute FedProx proximal term.
        
        Returns:
            Proximal term value
        """
        proximal_term = 0.0
        
        for w, w_t in zip(self.model.parameters(), self.global_model.parameters()):
            proximal_term += (w - w_t).norm(2) ** 2
        
        return (self.mu / 2) * proximal_term
    
    def evaluate(self, data_loader: DataLoader) -> Dict[str, float]:
        """
        Evaluate model on given data.
        
        Args:
            data_loader: Data loader for evaluation
            
        Returns:
            Dictionary of evaluation metrics
        """
        # Move model to device
        self.model.to(self.device)
        self.model.eval()
        
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        
        criterion = self._get_loss_function()
        
        try:
            with torch.no_grad():
                for batch in data_loader:
                    inputs, labels = batch[0].to(self.device), batch[1].to(self.device)
                    
                    outputs = self.model(inputs)
                    loss = criterion(outputs, labels)
                    
                    total_loss += loss.item() * inputs.size(0)
                    
                    _, predicted = torch.max(outputs, 1)
                    all_predictions.extend(predicted.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
            
            # Calculate metrics
            metrics = self.metrics_calculator.calculate_metrics(
                all_labels,
                all_predictions,
                prefix='val_'
            )
            
            metrics['val_loss'] = total_loss / len(data_loader.dataset)
            
            return metrics
            
        finally:
            # Move model back to CPU
            self.model.to('cpu')
            torch.cuda.empty_cache()
    
    def personalize(self, num_epochs: int = 3):
        """
        Perform personalization (local fine-tuning) after federated training.
        
        Args:
            num_epochs: Number of personalization epochs
        """
        if not self.personalization_enabled:
            return
        
        logger.info(f"Client {self.client_id}: Starting personalization")
        
        # Create personal model as copy of current model
        self.personal_model = copy.deepcopy(self.model)
        
        # Fine-tune on local data with lower learning rate
        personalization_lr = self.config.get('personalization', {}).get('local_finetuning', {}).get('learning_rate', 0.001)
        
        personal_optimizer = optim.SGD(
            self.personal_model.parameters(),
            lr=personalization_lr,
            momentum=0.9
        )
        
        self.personal_model.to(self.device)
        self.personal_model.train()
        criterion = self._get_loss_function()
        
        try:
            for epoch in range(num_epochs):
                for batch in self.train_loader:
                    inputs, labels = batch[0].to(self.device), batch[1].to(self.device)
                    
                    personal_optimizer.zero_grad()
                    outputs = self.personal_model(inputs)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    personal_optimizer.step()
        finally:
            self.personal_model.to('cpu')
            torch.cuda.empty_cache()
        
        logger.info(f"Client {self.client_id}: Personalization complete")
    
    def get_model_update(self) -> Dict[str, torch.Tensor]:
        """
        Get current model parameters.
        
        Returns:
            Model parameters
        """
        return self.model.get_parameters()
    
    def get_num_samples(self) -> int:
        """
        Get number of training samples.
        
        Returns:
            Number of samples
        """
        return len(self.train_loader.dataset)
    
    def save_checkpoint(self, filepath: str):
        """
        Save client checkpoint.
        
        Args:
            filepath: Path to save checkpoint
        """
        checkpoint = {
            'client_id': self.client_id,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'training_history': self.training_history,
        }
        
        torch.save(checkpoint, filepath)
        logger.info(f"Client {self.client_id}: Saved checkpoint to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """
        Load client checkpoint.
        
        Args:
            filepath: Path to checkpoint
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.training_history = checkpoint['training_history']
        
        logger.info(f"Client {self.client_id}: Loaded checkpoint from {filepath}")