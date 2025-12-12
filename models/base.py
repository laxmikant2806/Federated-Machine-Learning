"""
Base Model Class for Federated Learning
Provides abstract interface for all model architectures
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple
import copy


class BaseModel(nn.Module, ABC):
    """
    Abstract base class for all federated learning models.
    
    All models should inherit from this class and implement
    the required methods.
    """
    
    def __init__(self, num_classes: int = 10):
        super(BaseModel, self).__init__()
        self.num_classes = num_classes
        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the model.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor
        """
        pass
    
    def get_parameters(self) -> Dict[str, torch.Tensor]:
        """
        Get model parameters as a dictionary.
        
        Returns:
            Dictionary of parameter names to tensors
        """
        # Include both parameters and buffers (e.g. BatchNorm stats)
        params = {name: param.data.clone() for name, param in self.named_parameters()}
        for name, buf in self.named_buffers():
            params[name] = buf.data.clone()
        return params

    def set_parameters(self, parameters: Dict[str, torch.Tensor]):
        """
        Set model parameters from a dictionary.
        
        Args:
            parameters: Dictionary of parameter names to tensors
        """
        self.load_state_dict(parameters, strict=False)

    def get_num_parameters(self) -> int:
        """
        Get total number of trainable parameters.
        
        Returns:
            Number of parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_parameter_size_mb(self) -> float:
        """
        Get size of model parameters in MB.
        
        Returns:
            Parameter size in megabytes
        """
        param_size = 0
        for param in self.parameters():
            param_size += param.nelement() * param.element_size()
        return param_size / (1024 ** 2)
    
    def freeze_backbone(self):
        """
        Freeze backbone layers (useful for transfer learning).
        """
        # Override in specific models
        pass
    
    def unfreeze_backbone(self):
        """
        Unfreeze backbone layers.
        """
        for param in self.parameters():
            param.requires_grad = True
    
    def to_device(self, device: torch.device):
        """
        Move model to specified device.
        
        Args:
            device: Target device
        """
        self._device = device
        return self.to(device)
    
    def clone(self) -> 'BaseModel':
        """
        Create a deep copy of the model.
        
        Returns:
            Cloned model
        """
        return copy.deepcopy(self)
    
    def compute_delta(self, other_model: 'BaseModel') -> Dict[str, torch.Tensor]:
        """
        Compute parameter difference between this model and another.
        
        Args:
            other_model: Model to compare with
            
        Returns:
            Dictionary of parameter deltas
        """
        delta = {}
        self_params = self.get_parameters()
        other_params = other_model.get_parameters()
        
        for name in self_params:
            if name in other_params:
                delta[name] = self_params[name] - other_params[name]
        
        return delta
    
    def apply_delta(self, delta: Dict[str, torch.Tensor], alpha: float = 1.0):
        """
        Apply parameter delta to the model.
        
        Args:
            delta: Parameter updates
            alpha: Scaling factor for delta
        """
        with torch.no_grad():
            for name, param in self.named_parameters():
                if name in delta:
                    param.data.add_(delta[name], alpha=alpha)
            # Also apply to buffers if present in delta
            for name, buf in self.named_buffers():
                if name in delta:
                    buf.data.add_(delta[name], alpha=alpha)
    
    def get_layer_names(self) -> list:
        """
        Get names of all layers.
        
        Returns:
            List of layer names
        """
        return [name for name, _ in self.named_parameters()]
    
    def get_feature_extractor(self) -> nn.Module:
        """
        Get the feature extraction part of the model.
        Override in specific models.
        
        Returns:
            Feature extractor module
        """
        return self
    
    def get_classifier(self) -> nn.Module:
        """
        Get the classification head of the model.
        Override in specific models.
        
        Returns:
            Classifier module
        """
        return self
    
    def initialize_weights(self):
        """
        Initialize model weights using common initialization strategies.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def save_checkpoint(self, path: str, **kwargs):
        """
        Save model checkpoint.
        
        Args:
            path: Path to save checkpoint
            **kwargs: Additional data to save
        """
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'num_classes': self.num_classes,
            **kwargs
        }
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: str) -> Dict[str, Any]:
        """
        Load model checkpoint.
        
        Args:
            path: Path to checkpoint
            
        Returns:
            Additional checkpoint data
        """
        checkpoint = torch.load(path, map_location=self._device)
        self.load_state_dict(checkpoint['model_state_dict'])
        return {k: v for k, v in checkpoint.items() if k != 'model_state_dict'}
    
    def summary(self) -> str:
        """
        Get model summary.
        
        Returns:
            Model summary string
        """
        summary = f"Model: {self.__class__.__name__}\n"
        summary += f"Number of parameters: {self.get_num_parameters():,}\n"
        summary += f"Model size: {self.get_parameter_size_mb():.2f} MB\n"
        summary += f"Number of classes: {self.num_classes}\n"
        return summary
    
    def __str__(self) -> str:
        return self.summary()


class ModelRegistry:
    """
    Registry for managing different model architectures.
    """
    
    _models = {}
    
    @classmethod
    def register(cls, name: str):
        """
        Decorator to register a model class.
        
        Args:
            name: Model name for registry
        """
        def decorator(model_class):
            cls._models[name] = model_class
            return model_class
        return decorator
    
    @classmethod
    def get_model(cls, name: str, **kwargs) -> BaseModel:
        """
        Get model instance by name.
        
        Args:
            name: Registered model name
            **kwargs: Model initialization arguments
            
        Returns:
            Model instance
        """
        if name not in cls._models:
            raise ValueError(f"Model {name} not found in registry. "
                           f"Available models: {list(cls._models.keys())}")
        
        model_class = cls._models[name]
        print(f"DEBUG: ModelRegistry getting '{name}' -> {model_class}")
        try:
            print(f"DEBUG: ModelClass MRO: {model_class.mro()}")
        except:
            pass
        return model_class(**kwargs)
    
    @classmethod
    def list_models(cls) -> list:
        """
        List all registered models.
        
        Returns:
            List of model names
        """
        return list(cls._models.keys())


def get_activation(name: str) -> nn.Module:
    """
    Get activation function by name.
    
    Args:
        name: Activation function name
        
    Returns:
        Activation module
    """
    activations = {
        'relu': nn.ReLU(inplace=True),
        'leaky_relu': nn.LeakyReLU(inplace=True),
        'elu': nn.ELU(inplace=True),
        'selu': nn.SELU(inplace=True),
        'gelu': nn.GELU(),
        'swish': nn.SiLU(inplace=True),
        'mish': nn.Mish(inplace=True),
        'sigmoid': nn.Sigmoid(),
        'tanh': nn.Tanh(),
    }
    
    if name not in activations:
        raise ValueError(f"Activation {name} not supported. "
                        f"Available: {list(activations.keys())}")
    
    return activations[name]


def get_normalization(name: str, num_features: int) -> nn.Module:
    """
    Get normalization layer by name.
    
    Args:
        name: Normalization layer name
        num_features: Number of features
        
    Returns:
        Normalization module
    """
    normalizations = {
        'batch_norm': nn.BatchNorm2d(num_features),
        'instance_norm': nn.InstanceNorm2d(num_features),
        'group_norm': nn.GroupNorm(32, num_features),
        'layer_norm': nn.LayerNorm(num_features),
    }
    
    if name not in normalizations:
        raise ValueError(f"Normalization {name} not supported. "
                        f"Available: {list(normalizations.keys())}")
    
    return normalizations[name]