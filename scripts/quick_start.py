#!/usr/bin/env python3
"""
Quick Start Script for Federated Learning Research Project
Runs a basic federated learning experiment with minimal configuration
"""

import torch
import sys
from pathlib import Path

# Add project to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import after adding to path
from experiments.baseline.fedavg_experiment import run_federated_experiment

def main():
    print("=" * 80)
    print("Federated Learning Research - Quick Start")
    print("=" * 80)
    print()

    # Check PyTorch and CUDA
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()

    # Run simple experiment
    print("Running a simple federated learning experiment...")
    print("Configuration:")
    print("  - 5 clients (participating: 3 per round)")
    print("  - 5 training rounds")
    print("  - Dataset: PathMNIST (medical imaging)")
    print("  - Model: ResNet18")
    print("  - Algorithm: FedAvg")
    print()

    # Minimal configuration
    config = {
        'system': {
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'seed': 42,
            'num_workers': 0 if sys.platform == 'win32' else 2,
        },
        'federated': {
            'num_clients': 5,
            'clients_per_round': 3,
            'num_rounds': 5,
            'local_epochs': 3,
            'client_selection': {'strategy': 'random'},
            'aggregation': {
                'algorithm': 'fedavg',
                'weighted': True,
            },
        },
        'model': {
            'architecture': 'resnet18',
            'num_classes': 9,
            'pretrained': False,
            'dropout': 0.3,
        },
        'dataset': {
            'name': 'medmnist',
            'subset': 'pathmnist',
            'data_dir': './data/raw',
            'partitioning': {
                'method': 'dirichlet',
                'alpha': 0.5,
                'min_samples_per_client': 50,
            },
        },
        'training': {
            'batch_size': 32,
            'optimizer': {
                'name': 'sgd',
                'learning_rate': 0.01,
                'momentum': 0.9,
                'weight_decay': 1e-4,
            },
            'lr_scheduler': {
                'enabled': False,
            },
            'loss': {
                'name': 'cross_entropy',
            },
        },
        'privacy': {
            'enabled': False,
        },
        'security': {
            'byzantine_defense': {
                'enabled': False,
            },
        },
        'evaluation': {
            'eval_every_n_rounds': 5,
            'metrics': ['accuracy', 'f1_score'],
        },
        'logging': {
            'log_level': 'INFO',
            'tensorboard': {'enabled': False},
            'wandb': {'enabled': False},
            'checkpointing': {
                'enabled': True,
                'save_dir': './checkpoints',
                'save_every_n_rounds': 10,
            },
        },
    }

    # Create directories
    Path('./checkpoints').mkdir(exist_ok=True)
    Path('./data/raw').mkdir(parents=True, exist_ok=True)

    # Run experiment
    try:
        print("Starting training...")
        print("=" * 80)
        run_federated_experiment(config)
        print()
        print("=" * 80)
        print("[SUCCESS] Quick start completed successfully!")
        print("Check ./checkpoints/ for saved models")
        print("=" * 80)
    except Exception as e:
        print(f"\n[ERROR] Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()