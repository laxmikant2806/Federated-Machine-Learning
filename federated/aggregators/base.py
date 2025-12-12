"""
Base Aggregator Implementation
"""

import torch
from typing import Dict
from abc import ABC, abstractmethod

class BaseAggregator(ABC):
    """Abstract base class for federated aggregation algorithms."""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
    
    @abstractmethod
    def aggregate(
        self,
        client_updates: Dict[int, Dict[str, torch.Tensor]],
        client_num_samples: Dict[int, int],
        global_parameters: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Aggregate client updates into global model."""
        pass
