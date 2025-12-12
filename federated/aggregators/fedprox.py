"""
FedProx Aggregator Implementation
Li et al., "Federated Optimization in Heterogeneous Networks", 2020
"""

import torch
from typing import Dict
import logging
from federated.aggregators.fedavg import FedAvgAggregator

logger = logging.getLogger(__name__)


class FedProxAggregator(FedAvgAggregator):
    """
    FedProx Aggregator with proximal term.
    
    FedProx addresses system heterogeneity by adding a proximal term
    to the local objective, keeping local models close to the global model.
    
    The proximal term is handled during client training, so aggregation
    is the same as FedAvg.
    """
    
    def __init__(self, config: Dict = None):
        super().__init__(config)
        self.mu = config.get('mu', 0.01) if config else 0.01
        logger.info(f"FedProx initialized with mu={self.mu}")
    
    def aggregate(
        self,
        client_updates: Dict[int, Dict[str, torch.Tensor]],
        client_num_samples: Dict[int, int],
        global_parameters: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate using FedAvg (proximal term applied during training).
        
        Args:
            client_updates: Client parameter updates
            client_num_samples: Number of samples per client
            global_parameters: Current global model parameters
            
        Returns:
            Aggregated global parameters
        """
        return super().aggregate(client_updates, client_num_samples, global_parameters)