"""
MedMNIST Dataset Loader for Federated Learning
Supports multiple medical imaging datasets
"""

import torch
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np
from typing import Tuple, Optional
import medmnist
from medmnist import INFO
import logging

logger = logging.getLogger(__name__)


class MedMNISTDataset(Dataset):
    """
    MedMNIST dataset wrapper for federated learning.
    
    Supports: PathMNIST, ChestMNIST, DermaMNIST, OCTMNIST, PneumoniaMNIST,
             RetinaMNIST, BreastMNIST, OrganAMNIST, OrganCMNIST, OrganSMNIST
    """
    
    def __init__(
        self,
        subset: str = 'pathmnist',
        split: str = 'train',
        transform: Optional[transforms.Compose] = None,
        data_dir: str = './data/raw',
        download: bool = True
    ):
        """
        Initialize MedMNIST dataset.
        
        Args:
            subset: MedMNIST subset name
            split: 'train', 'val', or 'test'
            transform: Data transformations
            data_dir: Directory to store data
            download: Whether to download if not present
        """
        self.subset = subset.lower()
        self.split = split
        self.transform = transform
        
        # Get dataset info
        info = INFO[self.subset]
        self.num_classes = len(info['label'])
        self.task = info['task']
        
        # Load dataset
        DataClass = getattr(medmnist, info['python_class'])
        self.dataset = DataClass(
            split=split,
            transform=None,  # We'll apply transform later
            download=download,
            root=data_dir
        )
        
        logger.info(f"Loaded {subset} ({split}): {len(self.dataset)} samples, "
                   f"{self.num_classes} classes")
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img, label = self.dataset[idx]
        
        # Convert to PIL Image if needed
        if not hasattr(img, 'mode'):
            img = transforms.ToPILImage()(img)
        
        # Apply transforms
        if self.transform:
            img = self.transform(img)
        else:
            # Default transform
            img = transforms.ToTensor()(img)
        
        # Handle multi-label case
        if isinstance(label, np.ndarray):
            label = label[0]  # Take first label for classification
        
        return img, int(label)


def get_medmnist_transforms(
    split: str = 'train',
    input_size: int = 224,
    augmentation: bool = True
) -> transforms.Compose:
    """
    Get standard transforms for MedMNIST.
    
    Args:
        split: 'train', 'val', or 'test'
        input_size: Target image size
        augmentation: Whether to apply data augmentation
        
    Returns:
        Composed transforms
    """
    if split == 'train' and augmentation:
        return transforms.Compose([
            transforms.Resize(input_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])


def load_medmnist(
    subset: str = 'pathmnist',
    data_dir: str = './data/raw',
    transform: Optional[transforms.Compose] = None,
    input_size: int = 224,
    augmentation: bool = True,
    download: bool = True
) -> Tuple[MedMNISTDataset, MedMNISTDataset, int]:
    """
    Load MedMNIST train and test datasets.
    
    Args:
        subset: MedMNIST subset name
        data_dir: Data directory
        transform: Custom transform (overrides default)
        input_size: Image size
        augmentation: Enable augmentation for training
        download: Download if not present
        
    Returns:
        Tuple of (train_dataset, test_dataset, num_classes)
    """
    # Get transforms
    if transform is None:
        train_transform = get_medmnist_transforms('train', input_size, augmentation)
        test_transform = get_medmnist_transforms('test', input_size, False)
    else:
        train_transform = test_transform = transform
    
    # Load datasets
    train_dataset = MedMNISTDataset(
        subset=subset,
        split='train',
        transform=train_transform,
        data_dir=data_dir,
        download=download
    )
    
    test_dataset = MedMNISTDataset(
        subset=subset,
        split='test',
        transform=test_transform,
        data_dir=data_dir,
        download=download
    )
    
    num_classes = train_dataset.num_classes
    
    return train_dataset, test_dataset, num_classes


# Preset configurations for different MedMNIST subsets
MEDMNIST_CONFIGS = {
    'pathmnist': {'num_classes': 9, 'channels': 3, 'size': 28},
    'chestmnist': {'num_classes': 14, 'channels': 1, 'size': 28},
    'dermamnist': {'num_classes': 7, 'channels': 3, 'size': 28},
    'octmnist': {'num_classes': 4, 'channels': 1, 'size': 28},
    'pneumoniamnist': {'num_classes': 2, 'channels': 1, 'size': 28},
    'retinamnist': {'num_classes': 5, 'channels': 3, 'size': 28},
    'breastmnist': {'num_classes': 2, 'channels': 1, 'size': 28},
    'organamnist': {'num_classes': 11, 'channels': 1, 'size': 28},
    'organcmnist': {'num_classes': 11, 'channels': 1, 'size': 28},
    'organsmnist': {'num_classes': 11, 'channels': 1, 'size': 28},
}