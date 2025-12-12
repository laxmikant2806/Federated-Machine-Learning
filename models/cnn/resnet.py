"""
ResNet Implementation for Federated Learning
Supports ResNet18, ResNet34, ResNet50, ResNet101, ResNet152
"""

import torch
import torch.nn as nn
from typing import Optional, List
from models.base import BaseModel, ModelRegistry, get_activation


class BasicBlock(nn.Module):
    """
    Basic residual block for ResNet18 and ResNet34.
    """
    expansion = 1
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 downsample: Optional[nn.Module] = None, dropout: float = 0.0):
        super(BasicBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        if self.dropout:
            out = self.dropout(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


class Bottleneck(nn.Module):
    """
    Bottleneck residual block for ResNet50, ResNet101, ResNet152.
    """
    expansion = 4
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 downsample: Optional[nn.Module] = None, dropout: float = 0.0):
        super(Bottleneck, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion,
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        if self.dropout:
            out = self.dropout(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


class ResNet(BaseModel):
    """
    ResNet architecture for federated learning.
    """
    
    def __init__(self, block: nn.Module, layers: List[int], num_classes: int = 10,
                 dropout: float = 0.3, in_channels: int = 3):
        super(ResNet, self).__init__(num_classes)
        
        self.in_channels = 64
        self.dropout = dropout
        
        # Initial convolution
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2,
                               padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Residual layers
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        
        # Classification head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        
        # Initialize weights
        self.initialize_weights()
        
    def get_parameter_size_mb(self) -> float:
        """Get size of model parameters in MB."""
        param_size = 0
        for param in self.parameters():
            param_size += param.nelement() * param.element_size()
        return param_size / (1024 ** 2)
        
    def _make_layer(self, block: nn.Module, out_channels: int,
                    blocks: int, stride: int = 1) -> nn.Sequential:
        """Create a residual layer."""
        downsample = None
        
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion,
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )
        
        layers = []
        layers.append(block(self.in_channels, out_channels, stride,
                           downsample, self.dropout))
        self.in_channels = out_channels * block.expansion
        
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels,
                               dropout=self.dropout))
        
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Initial layers
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # Residual layers
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Classification head
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x
    
    def get_feature_extractor(self) -> nn.Module:
        """Get feature extraction layers (everything except fc)."""
        return nn.Sequential(
            self.conv1, self.bn1, self.relu, self.maxpool,
            self.layer1, self.layer2, self.layer3, self.layer4,
            self.avgpool
        )
    
    def get_classifier(self) -> nn.Module:
        """Get classification head."""
        return self.fc
    
    def freeze_backbone(self):
        """Freeze all layers except the classification head."""
        for param in self.conv1.parameters():
            param.requires_grad = False
        for param in self.bn1.parameters():
            param.requires_grad = False
        for param in self.layer1.parameters():
            param.requires_grad = False
        for param in self.layer2.parameters():
            param.requires_grad = False
        for param in self.layer3.parameters():
            param.requires_grad = False
        for param in self.layer4.parameters():
            param.requires_grad = False


@ModelRegistry.register('resnet18')
class ResNet18(ResNet):
    """ResNet-18 architecture."""
    
    def __init__(self, num_classes: int = 10, dropout: float = 0.3,
                 in_channels: int = 3, pretrained: bool = False):
        super(ResNet18, self).__init__(BasicBlock, [2, 2, 2, 2],
                                       num_classes, dropout, in_channels)
        
        print(f"DEBUG: ResNet18 MRO: {ResNet18.mro()}")
        print(f"DEBUG: ResNet18 dir: {dir(self)}")
        
        if pretrained:
            self._load_pretrained()
    
    def _load_pretrained(self):
        """Load pretrained ImageNet weights."""
        try:
            from torchvision.models import resnet18, ResNet18_Weights
            pretrained_model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            
            # Load all layers except the final fc layer
            pretrained_dict = pretrained_model.state_dict()
            model_dict = self.state_dict()
            
            # Filter out fc layer
            pretrained_dict = {k: v for k, v in pretrained_dict.items()
                             if k in model_dict and 'fc' not in k}
            
            model_dict.update(pretrained_dict)
            self.load_state_dict(model_dict)
            
            print("Loaded pretrained ImageNet weights for ResNet18")
        except Exception as e:
            print(f"Could not load pretrained weights: {e}")


@ModelRegistry.register('resnet34')
class ResNet34(ResNet):
    """ResNet-34 architecture."""
    
    def __init__(self, num_classes: int = 10, dropout: float = 0.3,
                 in_channels: int = 3, pretrained: bool = False):
        super(ResNet34, self).__init__(BasicBlock, [3, 4, 6, 3],
                                       num_classes, dropout, in_channels)
        
        if pretrained:
            self._load_pretrained()
    
    def _load_pretrained(self):
        """Load pretrained ImageNet weights."""
        try:
            from torchvision.models import resnet34, ResNet34_Weights
            pretrained_model = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
            
            pretrained_dict = pretrained_model.state_dict()
            model_dict = self.state_dict()
            pretrained_dict = {k: v for k, v in pretrained_dict.items()
                             if k in model_dict and 'fc' not in k}
            
            model_dict.update(pretrained_dict)
            self.load_state_dict(model_dict)
            
            print("Loaded pretrained ImageNet weights for ResNet34")
        except Exception as e:
            print(f"Could not load pretrained weights: {e}")


@ModelRegistry.register('resnet50')
class ResNet50(ResNet):
    """ResNet-50 architecture."""
    
    def __init__(self, num_classes: int = 10, dropout: float = 0.3,
                 in_channels: int = 3, pretrained: bool = False):
        super(ResNet50, self).__init__(Bottleneck, [3, 4, 6, 3],
                                       num_classes, dropout, in_channels)
        
        if pretrained:
            self._load_pretrained()
    
    def _load_pretrained(self):
        """Load pretrained ImageNet weights."""
        try:
            from torchvision.models import resnet50, ResNet50_Weights
            pretrained_model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            
            pretrained_dict = pretrained_model.state_dict()
            model_dict = self.state_dict()
            pretrained_dict = {k: v for k, v in pretrained_dict.items()
                             if k in model_dict and 'fc' not in k}
            
            model_dict.update(pretrained_dict)
            self.load_state_dict(model_dict)
            
            print("Loaded pretrained ImageNet weights for ResNet50")
        except Exception as e:
            print(f"Could not load pretrained weights: {e}")


@ModelRegistry.register('resnet101')
class ResNet101(ResNet):
    """ResNet-101 architecture."""
    
    def __init__(self, num_classes: int = 10, dropout: float = 0.3,
                 in_channels: int = 3, pretrained: bool = False):
        super(ResNet101, self).__init__(Bottleneck, [3, 4, 23, 3],
                                        num_classes, dropout, in_channels)
        
        if pretrained:
            self._load_pretrained()
    
    def _load_pretrained(self):
        """Load pretrained ImageNet weights."""
        try:
            from torchvision.models import resnet101, ResNet101_Weights
            pretrained_model = resnet101(weights=ResNet101_Weights.IMAGENET1K_V2)
            
            pretrained_dict = pretrained_model.state_dict()
            model_dict = self.state_dict()
            pretrained_dict = {k: v for k, v in pretrained_dict.items()
                             if k in model_dict and 'fc' not in k}
            
            model_dict.update(pretrained_dict)
            self.load_state_dict(model_dict)
            
            print("Loaded pretrained ImageNet weights for ResNet101")
        except Exception as e:
            print(f"Could not load pretrained weights: {e}")