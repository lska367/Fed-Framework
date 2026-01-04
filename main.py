import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import random
import argparse
import json
from datetime import datetime

from config.settings import Config
from data.data_manager import DataManager
from algorithms.ddqn_selector import DDQNClientSelector
from algorithms.shapley_aggregator import ShapleyAggregator
from core.federated_trainer import FederatedTrainer

def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False

def parse_args():
    parser = argparse.ArgumentParser(description='Federated Learning with DDQN and Shapley')
    
    parser.add_argument('--num_clients', type=int, default=10, help='Number of initial clients')
    parser.add_argument('--num_new_clients', type=int, default=3, help='Number of new clients joining later')
    parser.add_argument('--new_client_join_round', type=int, default=100, help='Round at which new clients join')
    parser.add_argument('--global_epochs', type=int, default=200, help='Total number of global rounds')
    parser.add_argument('--local_epochs', type=int, default=5, help='Number of local epochs per round')
    parser.add_argument('--local_batch_size', type=int, default=32, help='Local batch size')
    parser.add_argument('--learning_rate', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--fraction_fit', type=float, default=0.5, help='Fraction of clients to select')
    parser.add_argument('--data_path', type=str, default='./data', help='Path to store data')
    parser.add_argument('--save_path', type=str, default='./checkpoints', help='Path to save checkpoints')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--log_interval', type=int, default=10, help='Logging interval')
    parser.add_argument('--eval_interval', type=int, default=10, help='Evaluation interval')
    
    args = parser.parse_args()
    return args

def main():
    args = parse_args()
    
    config = Config()
    config.num_clients = args.num_clients
    config.num_new_clients = args.num_new_clients
    config.new_client_join_round = args.new_client_join_round
    config.global_epochs = args.global_epochs
    config.local_epochs = args.local_epochs
    config.local_batch_size = args.local_batch_size
    config.learning_rate = args.learning_rate
    config.fraction_fit = args.fraction_fit
    config.data_path = args.data_path
    config.save_path = args.save_path
    config.log_interval = args.log_interval
    config.eval_interval = args.eval_interval
    
    set_seeds(args.seed)
    
    print("="*60)
    print("Federated Learning Framework")
    print("="*60)
    print(f"Configuration:")
    print(f"  - Number of initial clients: {config.num_clients}")
    print(f"  - Number of new clients: {config.num_new_clients}")
    print(f"  - New clients join at round: {config.new_client_join_round}")
    print(f"  - Total global rounds: {config.global_epochs}")
    print(f"  - Local epochs per round: {config.local_epochs}")
    print(f"  - Local batch size: {config.local_batch_size}")
    print(f"  - Learning rate: {config.learning_rate}")
    print(f"  - Device: {config.device}")
    print("="*60)
    
    print("\n[1/5] Initializing Data Manager...")
    data_manager = DataManager(config)
    data_stats = data_manager.get_data_stats()
    print(f"  Total clients: {data_stats['total_clients']}")
    print(f"  Total samples: {data_stats['total_samples']}")
    print(f"  Avg samples per client: {data_stats['avg_samples_per_client']:.2f}")
    
    print("\n[2/5] Initializing DDQN Client Selector...")
    client_selector = DDQNClientSelector(config)
    print(f"  State dimension: {config.ddqn_state_dim}")
    print(f"  Action dimension: {config.ddqn_action_dim}")
    
    print("\n[3/5] Initializing Shapley Aggregator...")
    shapley_aggregator = ShapleyAggregator(config)
    print(f"  Sample size: {config.shapley_samples}")
    print(f"  Alpha (data weight): {config.shapley_alpha}")
    
    print("\n[4/5] Initializing Federated Trainer...")
    trainer = FederatedTrainer(
        config=config,
        data_manager=data_manager,
        client_selector=client_selector,
        shapley_aggregator=shapley_aggregator
    )
    
    print("\n[5/5] Starting Federated Training...")
    final_stats = trainer.run_federated_training()
    
    history = trainer.get_training_history()
    
    print("\n" + "="*60)
    print("Training Summary")
    print("="*60)
    print(f"Final Global Accuracy: {final_stats['final_accuracy']:.4f}")
    print(f"Final Global Loss: {final_stats['final_loss']:.4f}")
    print(f"Best Global Accuracy: {final_stats['best_accuracy']:.4f}")
    print(f"Total Rounds: {final_stats['total_rounds']}")
    
    results = {
        'config': {
            'num_clients': config.num_clients,
            'num_new_clients': config.num_new_clients,
            'new_client_join_round': config.new_client_join_round,
            'global_epochs': config.global_epochs,
            'local_epochs': config.local_epochs,
            'learning_rate': config.learning_rate
        },
        'results': {
            'final_accuracy': final_stats['final_accuracy'],
            'final_loss': final_stats['final_loss'],
            'best_accuracy': final_stats['best_accuracy'],
            'total_rounds': final_stats['total_rounds']
        },
        'history': history
    }
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = f"{config.save_path}/results_{timestamp}.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")
    
    return results

if __name__ == "__main__":
    main()
