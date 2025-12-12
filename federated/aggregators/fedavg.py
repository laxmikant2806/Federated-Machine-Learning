"""
Base Aggregator and FedAvg Implementation
"""

import torch
from typing import Dict
import logging
from federated.aggregators.base import BaseAggregator

logger = logging.getLogger(__name__)


class FedAvgAggregator(BaseAggregator):
    """
    Federated Averaging (FedAvg) Algorithm
    McMahan et al., 2017
    
    Aggregates client updates using weighted averaging based on dataset sizes.
    """
    
    def __init__(self, config: Dict = None):
        super().__init__(config)
        self.weighted = config.get('weighted', True) if config else True
    
    def aggregate(
        self,
        client_updates: Dict[int, Dict[str, torch.Tensor]],
        client_num_samples: Dict[int, int],
        global_parameters: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate client models using weighted averaging.
        
        Args:
            client_updates: Client parameter updates (deltas from clients)
            client_num_samples: Number of samples per client
            global_parameters: Current global model parameters
            
        Returns:
            Aggregated global parameters
        """
        if not client_updates:
            return global_parameters
        
        # Calculate weights
        if self.weighted:
            total_samples = sum(client_num_samples.values())
            weights = {
                client_id: num_samples / total_samples
                for client_id, num_samples in client_num_samples.items()
            }
        else:
            # Uniform weights
            num_clients = len(client_updates)
            weights = {client_id: 1.0 / num_clients for client_id in client_updates}
        
        # Initialize aggregated parameters
        aggregated_params = {}
        
        # Get first client's parameter keys
        first_client = list(client_updates.keys())[0]
        param_keys = client_updates[first_client].keys()
        
        # Weighted sum of deltas from clients
        for key in param_keys:
            # Check if this parameter should be aggregated (skip Long type buffers)
            first_update = client_updates[first_client][key]
            if first_update.dtype == torch.long or first_update.dtype == torch.int64:
                # Skip BatchNorm num_batches_tracked and other integer buffers
                continue
            
            aggregated_params[key] = torch.zeros_like(global_parameters[key])
            
            for client_id, update in client_updates.items():
                # Add weighted delta (update is already a delta from client)
                # Ensure update is on the same device as aggregated_params
                aggregated_params[key] += weights[client_id] * update[key].to(aggregated_params[key].device)
        
        # Apply aggregated deltas to global parameters
        new_global_params = {}
        for key in global_parameters:
            if key in aggregated_params:
                new_global_params[key] = global_parameters[key] + aggregated_params[key]
            else:
                # Keep original value for skipped parameters (e.g., BatchNorm buffers)
                new_global_params[key] = global_parameters[key]
        
        logger.info(f"FedAvg: Aggregated {len(client_updates)} client updates")
        
        return new_global_params