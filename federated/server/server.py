"""
Federated Learning Server Implementation
Handles client coordination, model aggregation, and global model updates
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Any
import copy
import numpy as np
from collections import OrderedDict
import time
import logging
from pathlib import Path

from models.base import BaseModel
from federated.aggregators.base import BaseAggregator
from federated.aggregators.fedavg import FedAvgAggregator
from federated.aggregators.fedprox import FedProxAggregator
from federated.aggregators.fedadam import FedAdamAggregator
from evaluation.metrics import MetricsCalculator


logger = logging.getLogger(__name__)


class FederatedServer:
    """
    Federated Learning Server that coordinates training across clients.
    
    Features:
    - Multiple aggregation algorithms
    - Client selection strategies
    - Privacy mechanisms
    - Byzantine defense
    - Asynchronous updates
    """
    
    def __init__(
        self,
        model: BaseModel,
        aggregator: BaseAggregator,
        num_clients: int,
        clients_per_round: int,
        config: Dict[str, Any]
    ):
        """
        Initialize federated server.
        
        Args:
            model: Global model
            aggregator: Aggregation algorithm
            num_clients: Total number of clients
            clients_per_round: Number of clients selected per round
            config: Server configuration
        """
        self.model = model
        self.aggregator = aggregator
        self.num_clients = num_clients
        self.clients_per_round = clients_per_round
        self.config = config
        
        # Training state
        self.current_round = 0
        self.global_parameters = model.get_parameters()
        
        # Client management
        self.client_ids = list(range(num_clients))
        self.client_selection_strategy = config.get('client_selection', {}).get('strategy', 'random')
        self.client_metadata = {}  # Store client info
        
        # Metrics tracking
        self.metrics_calculator = MetricsCalculator()
        self.training_history = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': [],
            'round_time': [],
            'communication_cost': [],
        }
        
        # Privacy and security
        self.privacy_enabled = config.get('privacy', {}).get('enabled', False)
        self.byzantine_defense = config.get('security', {}).get('byzantine_defense', {}).get('enabled', False)
        
        # Checkpointing
        self.checkpoint_dir = Path(config.get('logging', {}).get('checkpointing', {}).get('save_dir', './checkpoints'))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized Federated Server with {num_clients} clients")
        logger.info(f"Aggregation algorithm: {aggregator.__class__.__name__}")
        logger.info(f"Client selection strategy: {self.client_selection_strategy}")
    
    def select_clients(self, round_num: int) -> List[int]:
        """
        Select clients for the current round.
        
        Args:
            round_num: Current round number
            
        Returns:
            List of selected client IDs
        """
        if self.client_selection_strategy == 'random':
            return self._random_selection()
        elif self.client_selection_strategy == 'importance_sampling':
            return self._importance_sampling()
        elif self.client_selection_strategy == 'clustered':
            return self._clustered_selection(round_num)
        else:
            raise ValueError(f"Unknown selection strategy: {self.client_selection_strategy}")
    
    def _random_selection(self) -> List[int]:
        """Random client selection."""
        return np.random.choice(
            self.client_ids,
            size=min(self.clients_per_round, self.num_clients),
            replace=False
        ).tolist()
    
    def _importance_sampling(self) -> List[int]:
        """
        Importance sampling based on client data size or loss.
        Clients with more data or higher loss are more likely to be selected.
        """
        # Get client weights (based on data size or performance)
        weights = np.array([
            self.client_metadata.get(cid, {}).get('num_samples', 1)
            for cid in self.client_ids
        ])
        
        # Normalize to probabilities
        probabilities = weights / weights.sum()
        
        return np.random.choice(
            self.client_ids,
            size=min(self.clients_per_round, self.num_clients),
            replace=False,
            p=probabilities
        ).tolist()
    
    def _clustered_selection(self, round_num: int) -> List[int]:
        """
        Clustered client selection - select from different clusters.
        Useful for heterogeneous data distributions.
        """
        # Simple round-robin across clusters for now
        # In practice, use actual clustering based on model updates
        num_clusters = 3
        cluster_size = self.num_clients // num_clusters
        
        selected = []
        for i in range(num_clusters):
            cluster_clients = list(range(i * cluster_size, (i + 1) * cluster_size))
            if cluster_clients:
                selected.extend(
                    np.random.choice(
                        cluster_clients,
                        size=min(self.clients_per_round // num_clusters, len(cluster_clients)),
                        replace=False
                    ).tolist()
                )
        
        return selected[:self.clients_per_round]
    
    def train_round(
        self,
        client_updates: Dict[int, Dict[str, torch.Tensor]],
        client_num_samples: Dict[int, int],
        round_num: int
    ) -> Dict[str, float]:
        """
        Execute one round of federated training.
        
        Args:
            client_updates: Dictionary mapping client IDs to parameter updates
            client_num_samples: Dictionary mapping client IDs to number of samples
            round_num: Current round number
            
        Returns:
            Dictionary of round metrics
        """
        round_start_time = time.time()
        
        # Apply Byzantine defense if enabled
        if self.byzantine_defense:
            client_updates = self._apply_byzantine_defense(
                client_updates, client_num_samples
            )
        
        # Apply privacy mechanism if enabled
        if self.privacy_enabled:
            client_updates = self._apply_privacy_mechanism(client_updates)
        
        # Aggregate client updates
        aggregated_update = self.aggregator.aggregate(
            client_updates,
            client_num_samples,
            self.global_parameters
        )
        
        # Update global model
        self.global_parameters = aggregated_update
        self.model.set_parameters(self.global_parameters)
        
        # Calculate metrics
        round_time = time.time() - round_start_time
        communication_cost = self._calculate_communication_cost(client_updates)
        
        metrics = {
            'round': round_num,
            'round_time': round_time,
            'communication_cost': communication_cost,
            'num_clients_participated': len(client_updates),
        }
        
        # Update training history
        self.training_history['round_time'].append(round_time)
        self.training_history['communication_cost'].append(communication_cost)
        
        self.current_round = round_num
        
        logger.info(f"Round {round_num} completed in {round_time:.2f}s")
        
        return metrics
    
    def _apply_byzantine_defense(
        self,
        client_updates: Dict[int, Dict[str, torch.Tensor]],
        client_num_samples: Dict[int, int]
    ) -> Dict[int, Dict[str, torch.Tensor]]:
        """
        Apply Byzantine defense mechanism to filter malicious updates.
        
        Args:
            client_updates: Client parameter updates
            client_num_samples: Number of samples per client
            
        Returns:
            Filtered client updates
        """
        defense_method = self.config.get('security', {}).get('byzantine_defense', {}).get('method', 'krum')
        
        if defense_method == 'krum':
            return self._krum_defense(client_updates, client_num_samples)
        elif defense_method == 'median':
            return self._coordinate_median_defense(client_updates)
        elif defense_method == 'trimmed_mean':
            return self._trimmed_mean_defense(client_updates)
        else:
            logger.warning(f"Unknown Byzantine defense method: {defense_method}")
            return client_updates
    
    def _krum_defense(
        self,
        client_updates: Dict[int, Dict[str, torch.Tensor]],
        client_num_samples: Dict[int, int]
    ) -> Dict[int, Dict[str, torch.Tensor]]:
        """
        Krum Byzantine defense: Select the update closest to others.
        """
        num_byzantine = self.config.get('security', {}).get('byzantine_defense', {}).get('num_byzantine', 2)
        n = len(client_updates)
        f = min(num_byzantine, n // 3)  # Maximum tolerable Byzantine clients
        
        if n <= f + 2:
            logger.warning("Too few clients for Krum defense")
            return client_updates
        
        # Calculate pairwise distances
        client_ids = list(client_updates.keys())
        distances = np.zeros((n, n))
        
        for i, id1 in enumerate(client_ids):
            for j, id2 in enumerate(client_ids):
                if i != j:
                    dist = 0.0
                    for key in client_updates[id1]:
                        diff = client_updates[id1][key] - client_updates[id2][key]
                        dist += torch.sum(diff ** 2).item()
                    distances[i, j] = dist
        
        # For each client, sum distances to n-f-2 nearest neighbors
        scores = np.zeros(n)
        for i in range(n):
            sorted_distances = np.sort(distances[i])
            scores[i] = np.sum(sorted_distances[:n - f - 2])
        
        # Select client with minimum score
        selected_idx = np.argmin(scores)
        selected_id = client_ids[selected_idx]
        
        logger.info(f"Krum selected client {selected_id}")
        
        return {selected_id: client_updates[selected_id]}
    
    def _coordinate_median_defense(
        self,
        client_updates: Dict[int, Dict[str, torch.Tensor]]
    ) -> Dict[int, Dict[str, torch.Tensor]]:
        """
        Coordinate-wise median Byzantine defense.
        """
        # Stack all updates
        all_updates = list(client_updates.values())
        median_update = {}
        
        for key in all_updates[0]:
            # Stack updates for this parameter across all clients
            stacked = torch.stack([update[key] for update in all_updates])
            # Compute coordinate-wise median
            median_update[key] = torch.median(stacked, dim=0)[0]
        
        return {-1: median_update}  # Return as pseudo-client
    
    def _trimmed_mean_defense(
        self,
        client_updates: Dict[int, Dict[str, torch.Tensor]]
    ) -> Dict[int, Dict[str, torch.Tensor]]:
        """
        Trimmed mean Byzantine defense: Remove outliers and average.
        """
        trim_ratio = 0.2  # Trim top and bottom 20%
        all_updates = list(client_updates.values())
        trimmed_update = {}
        
        for key in all_updates[0]:
            stacked = torch.stack([update[key] for update in all_updates])
            
            # Sort along client dimension
            sorted_updates, _ = torch.sort(stacked, dim=0)
            
            # Calculate trim indices
            n = len(all_updates)
            trim_count = int(n * trim_ratio)
            
            # Take mean of middle values
            if trim_count > 0:
                trimmed_update[key] = torch.mean(sorted_updates[trim_count:-trim_count], dim=0)
            else:
                trimmed_update[key] = torch.mean(sorted_updates, dim=0)
        
        return {-1: trimmed_update}  # Return as pseudo-client
    
    def _apply_privacy_mechanism(
        self,
        client_updates: Dict[int, Dict[str, torch.Tensor]]
    ) -> Dict[int, Dict[str, torch.Tensor]]:
        """
        Apply differential privacy to client updates.
        
        Args:
            client_updates: Client parameter updates
            
        Returns:
            Privacy-preserving client updates
        """
        privacy_config = self.config.get('privacy', {}).get('differential_privacy', {})
        epsilon = privacy_config.get('epsilon', 1.0)
        clipping_norm = privacy_config.get('clipping_norm', 1.0)
        
        # Clip gradients
        for client_id in client_updates:
            total_norm = 0.0
            for key in client_updates[client_id]:
                param_norm = torch.norm(client_updates[client_id][key])
                total_norm += param_norm.item() ** 2
            total_norm = np.sqrt(total_norm)
            
            # Clip if necessary
            clip_factor = min(1.0, clipping_norm / (total_norm + 1e-10))
            if clip_factor < 1.0:
                for key in client_updates[client_id]:
                    client_updates[client_id][key] *= clip_factor
        
        # Add Gaussian noise
        sensitivity = clipping_norm
        noise_scale = sensitivity * np.sqrt(2 * np.log(1.25 / privacy_config.get('delta', 1e-5))) / epsilon
        
        for client_id in client_updates:
            for key in client_updates[client_id]:
                noise = torch.randn_like(client_updates[client_id][key]) * noise_scale
                client_updates[client_id][key] += noise
        
        return client_updates
    
    def _calculate_communication_cost(
        self,
        client_updates: Dict[int, Dict[str, torch.Tensor]]
    ) -> float:
        """
        Calculate communication cost in MB.
        
        Args:
            client_updates: Client parameter updates
            
        Returns:
            Communication cost in megabytes
        """
        total_bytes = 0
        for client_id in client_updates:
            for key in client_updates[client_id]:
                param = client_updates[client_id][key]
                total_bytes += param.nelement() * param.element_size()
        
        # Convert to MB and multiply by 2 (upload + download)
        return (total_bytes / (1024 ** 2)) * 2
    
    def evaluate(
        self,
        test_loader: torch.utils.data.DataLoader,
        device: torch.device
    ) -> Dict[str, float]:
        """
        Evaluate global model on test data.
        
        Args:
            test_loader: Test data loader
            device: Device to run evaluation on
            
        Returns:
            Dictionary of evaluation metrics
        """
        self.model.eval()
        self.model.to(device)
        
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for batch in test_loader:
                inputs, labels = batch[0].to(device), batch[1].to(device)
                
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
            prefix='test_'
        )
        
        metrics['test_loss'] = total_loss / len(test_loader.dataset)
        
        return metrics
    
    def save_checkpoint(self, filepath: Optional[str] = None, **kwargs):
        """
        Save server checkpoint.
        
        Args:
            filepath: Path to save checkpoint
            **kwargs: Additional data to save
        """
        if filepath is None:
            filepath = self.checkpoint_dir / f"server_round_{self.current_round}.pt"
        
        checkpoint = {
            'round': self.current_round,
            'model_state_dict': self.model.state_dict(),
            'global_parameters': self.global_parameters,
            'training_history': self.training_history,
            'config': self.config,
            **kwargs
        }
        
        torch.save(checkpoint, filepath)
        logger.info(f"Saved checkpoint to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """
        Load server checkpoint.
        
        Args:
            filepath: Path to checkpoint
        """
        checkpoint = torch.load(filepath)
        
        self.current_round = checkpoint['round']
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.global_parameters = checkpoint['global_parameters']
        self.training_history = checkpoint['training_history']
        
        logger.info(f"Loaded checkpoint from {filepath}")
    
    def get_global_model(self) -> BaseModel:
        """
        Get a copy of the global model.
        
        Returns:
            Copy of global model
        """
        model_copy = copy.deepcopy(self.model)
        model_copy.set_parameters(self.global_parameters)
        return model_copy