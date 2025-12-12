"""
FedAdam Aggregator Implementation
Reddi et al., "Adaptive Federated Optimization", 2021
"""

import torch
from typing import Dict
import logging

logger = logging.getLogger(__name__)


class FedAdamAggregator:
    """
    FedAdam: Adaptive server-side optimization.
    
    Uses adaptive learning rates (like Adam) on the server side
    for better convergence in heterogeneous settings.
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.beta1 = self.config.get('beta1', 0.9)
        self.beta2 = self.config.get('beta2', 0.99)
        self.tau = self.config.get('tau', 1e-3)  # Server learning rate
        self.epsilon = 1e-8
        
        # Server-side optimizer state
        self.m = {}  # First moment
        self.v = {}  # Second moment
        self.t = 0   # Time step
        
        logger.info(f"FedAdam initialized with beta1={self.beta1}, beta2={self.beta2}, tau={self.tau}")
    
    def aggregate(
        self,
        client_updates: Dict[int, Dict[str, torch.Tensor]],
        client_num_samples: Dict[int, int],
        global_parameters: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate using adaptive server optimization.
        
        Args:
            client_updates: Client parameter updates (deltas)
            client_num_samples: Number of samples per client
            global_parameters: Current global model parameters
            
        Returns:
            Updated global parameters
        """
        if not client_updates:
            return global_parameters
        
        # Calculate weighted average of deltas
        total_samples = sum(client_num_samples.values())
        weights = {
            client_id: num_samples / total_samples
            for client_id, num_samples in client_num_samples.items()
        }
        
        # Get parameter keys from first client
        first_client = list(client_updates.keys())[0]
        param_keys = client_updates[first_client].keys()
        
        # Compute pseudo-gradient (negative of weighted delta)
        pseudo_gradient = {}
        for key in param_keys:
            pseudo_gradient[key] = torch.zeros_like(global_parameters[key])
            for client_id, update in client_updates.items():
                # Ensure update is on same device as pseudo_gradient
                pseudo_gradient[key] += weights[client_id] * update[key].to(pseudo_gradient[key].device)
            pseudo_gradient[key] = -pseudo_gradient[key]  # Negative for gradient ascent
        
        # Update time step
        self.t += 1
        
        # Initialize moments if first round
        if not self.m:
            for key in param_keys:
                self.m[key] = torch.zeros_like(global_parameters[key])
                self.v[key] = torch.zeros_like(global_parameters[key])
        
        # Update moments and parameters (Adam-style)
        new_global_params = {}
        for key in param_keys:
            # Update first moment
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * pseudo_gradient[key]
            
            # Update second moment
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * (pseudo_gradient[key] ** 2)
            
            # Bias correction
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)
            
            # Update parameters
            new_global_params[key] = global_parameters[key] - self.tau * m_hat / (torch.sqrt(v_hat) + self.epsilon)
        
        logger.info(f"FedAdam: Aggregated {len(client_updates)} client updates (t={self.t})")
        
        return new_global_params