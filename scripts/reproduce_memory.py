import torch
import sys
import os
import psutil
import time
import threading
from pathlib import Path

# Add project to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from experiments.baseline.fedavg_experiment import run_federated_experiment

def log_memory_usage(stop_event):
    process = psutil.Process(os.getpid())
    print("Memory logging started...")
    while not stop_event.is_set():
        mem_info = process.memory_info()
        memory_mb = mem_info.rss / 1024 / 1024
        print(f"[Memory Monitor] Current Memory Usage: {memory_mb:.2f} MB")
        time.sleep(2)

def run_experiment(num_workers):
    print(f"\nRunning experiment with num_workers={num_workers}")
    
    config = {
        'system': {
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'seed': 42,
            'num_workers': num_workers,
        },
        'federated': {
            'num_clients': 2,
            'clients_per_round': 2,
            'num_rounds': 3, # Short run
            'local_epochs': 1,
            'client_selection': {'strategy': 'random'},
            'aggregation': {'algorithm': 'fedavg', 'weighted': True},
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
            'partitioning': {'method': 'dirichlet', 'alpha': 0.5, 'min_samples_per_client': 10},
        },
        'training': {
            'batch_size': 32,
            'optimizer': {'name': 'sgd', 'learning_rate': 0.01},
            'loss': {'name': 'cross_entropy'},
        },
        'privacy': {'enabled': False},
        'security': {'byzantine_defense': {'enabled': False}},
        'evaluation': {'eval_every_n_rounds': 1, 'metrics': ['accuracy']},
        'logging': {'log_level': 'INFO', 'checkpointing': {'enabled': False}},
    }

    # Create directories
    Path('./data/raw').mkdir(parents=True, exist_ok=True)

    try:
        run_federated_experiment(config)
    except Exception as e:
        print(f"Experiment failed: {e}")

if __name__ == "__main__":
    stop_event = threading.Event()
    # monitor_thread = threading.Thread(target=log_memory_usage, args=(stop_event,))
    # monitor_thread.start()

    try:
        # Run with workers=0 (fixed case)
        run_experiment(num_workers=0)
    finally:
        stop_event.set()
        # monitor_thread.join()
