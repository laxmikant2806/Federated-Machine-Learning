"""
Main Federated Learning Experiment Script
Run complete FL experiments with different configurations
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import numpy as np
import yaml
import argparse
import logging
from pathlib import Path
from typing import Dict, List
import time
from tqdm import tqdm
import sys
import os

# Add project root to path
project_root = str(Path(__file__).resolve().parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def partition_data_dirichlet(
    dataset,
    num_clients: int,
    alpha: float,
    min_samples: int = 10
) -> List[Subset]:
    """
    Partition dataset using Dirichlet distribution (non-IID).
    
    Args:
        dataset: PyTorch dataset
        num_clients: Number of clients
        alpha: Dirichlet concentration parameter (lower = more non-IID)
        min_samples: Minimum samples per client
        
    Returns:
        List of client datasets
    """
    # Get labels
    if hasattr(dataset, 'dataset') and hasattr(dataset.dataset, 'labels'):
        # Optimization for MedMNISTDataset
        labels = dataset.dataset.labels.squeeze()
    else:
        # Fallback: iterate (slow)
        labels = np.array([dataset[i][1] for i in range(len(dataset))])
    num_classes = len(np.unique(labels))
    
    # Client data indices
    client_indices = [[] for _ in range(num_clients)]
    
    # For each class, distribute samples to clients according to Dirichlet
    for k in range(num_classes):
        class_indices = np.where(labels == k)[0]
        np.random.shuffle(class_indices)
        
        # Sample from Dirichlet distribution
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        
        # Distribute indices
        proportions = (np.cumsum(proportions) * len(class_indices)).astype(int)[:-1]
        class_splits = np.split(class_indices, proportions)
        
        for client_id, indices in enumerate(class_splits):
            client_indices[client_id].extend(indices.tolist())
    
    # Ensure minimum samples per client
    for client_id in range(num_clients):
        if len(client_indices[client_id]) < min_samples:
            # Sample additional indices from other clients
            needed = min_samples - len(client_indices[client_id])
            for other_client in range(num_clients):
                if len(client_indices[other_client]) > min_samples + needed:
                    transfer = client_indices[other_client][:needed]
                    client_indices[client_id].extend(transfer)
                    client_indices[other_client] = client_indices[other_client][needed:]
                    break
    
    # Create subsets
    client_datasets = [Subset(dataset, indices) for indices in client_indices]
    
    logger.info(f"Created {num_clients} client datasets with Dirichlet(α={alpha})")
    logger.info(f"Client data sizes: {[len(ds) for ds in client_datasets]}")
    
    return client_datasets


def partition_data_iid(dataset, num_clients: int) -> List[Subset]:
    """
    Partition dataset in IID manner.
    
    Args:
        dataset: PyTorch dataset
        num_clients: Number of clients
        
    Returns:
        List of client datasets
    """
    # Shuffle indices
    indices = np.arange(len(dataset))
    np.random.shuffle(indices)
    
    # Split evenly
    splits = np.array_split(indices, num_clients)
    client_datasets = [Subset(dataset, split.tolist()) for split in splits]
    
    logger.info(f"Created {num_clients} IID client datasets")
    logger.info(f"Client data sizes: {[len(ds) for ds in client_datasets]}")
    
    return client_datasets


def create_data_loaders(
    client_datasets: List[Subset],
    test_dataset,
    batch_size: int,
    num_workers: int = 4
) -> tuple:
    """
    Create data loaders for all clients and test set.
    
    Args:
        client_datasets: List of client datasets
        test_dataset: Test dataset
        batch_size: Batch size
        num_workers: Number of data loading workers
        
    Returns:
        Tuple of (client loaders, test loader)
    """
    client_loaders = []
    for dataset in client_datasets:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=False  # Disable pin_memory to prevent shared memory errors on Windows
        )
        client_loaders.append(loader)
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False  # Disable pin_memory to prevent shared memory errors on Windows
    )
    
    return client_loaders, test_loader


def run_federated_experiment(config: Dict):
    """
    Run complete federated learning experiment.
    
    Args:
        config: Experiment configuration
    """
    logger.info("=" * 80)
    logger.info("Starting Federated Learning Experiment")
    logger.info("=" * 80)
    
    # Set seed for reproducibility
    seed = config.get('system', {}).get('seed', 42)
    set_seed(seed)
    
    # Device configuration
    if torch.cuda.is_available():
        device = torch.device('cuda')
        torch.backends.cudnn.benchmark = True
        logger.info(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        device = torch.device('cpu')
        logger.warning("CUDA not available! Running on CPU which will be slow.")
    logger.info(f"Using device: {device}")
    
    # Load dataset (MedMNIST example)
    logger.info("Loading dataset...")
    from data.datasets.medmnist_loader import load_medmnist
    
    dataset_config = config.get('dataset', {})
    train_dataset, test_dataset, num_classes = load_medmnist(
        subset=dataset_config.get('subset', 'pathmnist'),
        data_dir=dataset_config.get('data_dir', './data/raw'),
        transform=None  # Will add augmentation
    )
    
    logger.info(f"Train dataset size: {len(train_dataset)}")
    logger.info(f"Test dataset size: {len(test_dataset)}")
    logger.info(f"Number of classes: {num_classes}")
    
    # Partition data across clients
    logger.info("Partitioning data...")
    fl_config = config.get('federated', {})
    num_clients = fl_config.get('num_clients', 10)
    
    partition_config = dataset_config.get('partitioning', {})
    partition_method = partition_config.get('method', 'dirichlet')
    
    if partition_method == 'dirichlet':
        alpha = partition_config.get('alpha', 0.5)
        client_datasets = partition_data_dirichlet(
            train_dataset,
            num_clients,
            alpha,
            partition_config.get('min_samples_per_client', 50)
        )
    else:  # IID
        client_datasets = partition_data_iid(train_dataset, num_clients)
    
    # Create data loaders
    batch_size = config.get('training', {}).get('batch_size', 32)
    # Fix: Use num_workers from config, default to 0 for safety on Windows if not specified
    num_workers = config.get('system', {}).get('num_workers', 0)
    logger.info(f"Data loading with num_workers={num_workers}")
    
    client_loaders, test_loader = create_data_loaders(
        client_datasets,
        test_dataset,
        batch_size,
        num_workers=num_workers
    )
    
    # Initialize model
    logger.info("Initializing model...")
    from models.base import ModelRegistry
    from models.cnn.resnet import ResNet18  # Import to register
    
    model_config = config.get('model', {})
    model = ModelRegistry.get_model(
        model_config.get('architecture', 'resnet18'),
        num_classes=num_classes,
        dropout=model_config.get('dropout', 0.3),
        pretrained=model_config.get('pretrained', True)
    )
    
    logger.info(f"Model: {model.__class__.__name__}")
    logger.info(f"Parameters: {model.get_num_parameters():,}")
    # logger.info(f"Size: {model.get_parameter_size_mb():.2f} MB")
    
    # Initialize aggregator
    from federated.aggregators.fedavg import FedAvgAggregator
    
    aggregation_config = fl_config.get('aggregation', {})
    aggregator = FedAvgAggregator(config=aggregation_config)
    
    # Initialize server
    from federated.server.server import FederatedServer
    
    server = FederatedServer(
        model=model,
        aggregator=aggregator,
        num_clients=num_clients,
        clients_per_round=fl_config.get('clients_per_round', 5),
        config=config
    )
    
    # Initialize clients
    from federated.client.client import FederatedClient
    
    clients = []
    for client_id in range(num_clients):
        client_model = model.clone()
        client = FederatedClient(
            client_id=client_id,
            model=client_model,
            train_loader=client_loaders[client_id],
            val_loader=None,
            config=config,
            device=device
        )
        clients.append(client)
    
    logger.info(f"Initialized {len(clients)} clients")
    
    # Training loop
    num_rounds = fl_config.get('num_rounds', 100)
    best_accuracy = 0.0
    
    logger.info("=" * 80)
    logger.info(f"Starting Federated Training for {num_rounds} rounds")
    logger.info("=" * 80)
    
    for round_num in range(1, num_rounds + 1):
        round_start = time.time()
        
        logger.info(f"\n{'=' * 80}")
        logger.info(f"Round {round_num}/{num_rounds}")
        logger.info(f"{'=' * 80}")
        
        # Select clients for this round
        selected_client_ids = server.select_clients(round_num)
        logger.info(f"Selected clients: {selected_client_ids}")
        
        # Distribute global model to selected clients
        global_parameters = server.global_parameters
        for client_id in selected_client_ids:
            clients[client_id].set_global_model(global_parameters)
        
        # Client training
        client_updates = {}
        client_num_samples = {}
        
        logger.info("Client training...")
        for client_id in tqdm(selected_client_ids, desc="Clients"):
            client = clients[client_id]
            
            # Local training
            update, num_samples, metrics = client.train()
            
            client_updates[client_id] = update
            client_num_samples[client_id] = num_samples
            
            logger.info(
                f"Client {client_id}: Loss={metrics['train_loss']:.4f}, "
                f"Accuracy={metrics['train_accuracy']:.2f}%, "
                f"Samples={num_samples}"
            )
        
        # Server aggregation
        logger.info("Aggregating client updates...")
        round_metrics = server.train_round(
            client_updates,
            client_num_samples,
            round_num
        )
        
        # Evaluation
        if round_num % config.get('evaluation', {}).get('eval_every_n_rounds', 1) == 0:
            logger.info("Evaluating global model...")
            eval_metrics = server.evaluate(test_loader, device)
            
            logger.info(
                f"Global Model - Loss: {eval_metrics['test_loss']:.4f}, "
                f"Accuracy: {eval_metrics['test_accuracy']:.2f}%"
            )
            
            # Save best model
            if eval_metrics['test_accuracy'] > best_accuracy:
                best_accuracy = eval_metrics['test_accuracy']
                server.save_checkpoint(
                    filepath=config.get('logging', {}).get('checkpointing', {}).get('save_dir', './checkpoints') + f"/best_model.pt",
                    best_accuracy=best_accuracy,
                    round=round_num
                )
                logger.info(f"New best model saved! Accuracy: {best_accuracy:.2f}%")
        
        round_time = time.time() - round_start
        logger.info(f"Round {round_num} completed in {round_time:.2f}s")
        
        # Checkpointing
        if round_num % config.get('logging', {}).get('checkpointing', {}).get('save_every_n_rounds', 10) == 0:
            server.save_checkpoint()
    
    # Final evaluation
    logger.info("\n" + "=" * 80)
    logger.info("Training Complete! Final Evaluation:")
    logger.info("=" * 80)
    
    final_metrics = server.evaluate(test_loader, device)
    logger.info(f"Final Global Model - Loss: {final_metrics['test_loss']:.4f}, "
                f"Accuracy: {final_metrics['test_accuracy']:.2f}%")
    logger.info(f"Best Accuracy: {best_accuracy:.2f}%")
    
    # Save final model
    server.save_checkpoint(
        filepath=config.get('logging', {}).get('checkpointing', {}).get('save_dir', './checkpoints') + "/final_model.pt"
    )
    
    logger.info("\nExperiment completed successfully!")


def main():
    # Main entry point
    parser = argparse.ArgumentParser(description='Federated Learning Experiment')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/base_config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--num_clients',
        type=int,
        default=None,
        help='Override number of clients'
    )
    parser.add_argument(
        '--num_rounds',
        type=int,
        default=None,
        help='Override number of rounds'
    )
    parser.add_argument(
        '--experiment_name',
        type=str,
        default=None,
        help='Experiment name'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.num_clients:
        config['federated']['num_clients'] = args.num_clients
    if args.num_rounds:
        config['federated']['num_rounds'] = args.num_rounds
    if args.experiment_name:
        config['experiment']['name'] = args.experiment_name
    
    # Run experiment
    try:
        run_federated_experiment(config)
    except Exception as e:
        logger.error(f"Experiment failed with error: {e}", exc_info=True)
        raise


if __name__ == '__main__':
    main()