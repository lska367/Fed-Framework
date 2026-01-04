import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Tuple
import copy

class FederatedTrainer:
    def __init__(self, config, data_manager, client_selector, shapley_aggregator):
        self.config = config
        self.data_manager = data_manager
        self.client_selector = client_selector
        self.shapley_aggregator = shapley_aggregator
        
        self.global_model = self._create_model()
        self.client_manager = self._init_client_manager()
        
        self.training_history = {
            'rounds': [],
            'global_accuracy': [],
            'global_loss': [],
            'selected_clients': [],
            'shapley_values': []
        }
        
        self.current_round = 0
    
    def _create_model(self) -> nn.Module:
        from models.simple_cnn import SimpleCNN
        model = SimpleCNN()
        model.to(self.config.device)
        return model
    
    def _init_client_manager(self):
        from clients.client_manager import ClientManager
        manager = ClientManager(self.config)
        clients = self.data_manager.get_all_clients()
        manager.add_clients(clients)
        return manager
    
    def train_round(self) -> Dict:
        self.current_round += 1
        print(f"\n{'='*50}")
        print(f"Round {self.current_round}/{self.config.global_epochs}")
        print(f"{'='*50}")
        
        all_clients = self.client_manager.get_available_clients()
        
        if self.current_round <= self.config.new_client_join_round:
            selected_clients = self.client_selector.select_clients(
                all_clients,
                self.global_model,
                self.data_manager.get_test_dataloader(),
                num_to_select=max(1, int(len(all_clients) * self.config.fraction_fit))
            )
        else:
            if self.current_round == self.config.new_client_join_round + 1:
                print("\n[Info] New clients joining the training...")
                new_clients = self.data_manager.add_new_clients(
                    self.config.num_new_clients,
                    start_id=len(all_clients)
                )
                self.client_manager.add_clients(new_clients)
            
            selected_clients = self.client_selector.select_clients(
                all_clients,
                self.global_model,
                self.data_manager.get_test_dataloader(),
                num_to_select=max(1, int(len(all_clients) * self.config.fraction_fit))
            )
        
        print(f"Selected {len(selected_clients)} clients for training")
        
        client_models = {}
        client_metrics = {}
        
        for client in selected_clients:
            print(f"  Training client {client.client_id}...")
            
            local_model = copy.deepcopy(self.global_model)
            local_model.to(self.config.device)
            
            loss, accuracy = self._local_train(local_model, client)
            
            client_models[client.client_id] = local_model
            client_metrics[client.client_id] = {
                'loss': loss,
                'accuracy': accuracy,
                'data_size': len(client)
            }
            
            client.update_metrics(loss, accuracy, accuracy)
            
            print(f"    Client {client.client_id}: Loss={loss:.4f}, Accuracy={accuracy:.4f}")
        
        shapley_values = self.shapley_aggregator.compute_shapley_values(
            selected_clients,
            self.global_model,
            self.data_manager.get_test_dataloader(),
            self.config.device
        )
        
        print(f"Shapley values: {shapley_values}")
        
        aggregation_weights = self.shapley_aggregator.get_aggregation_weights(
            shapley_values,
            selected_clients
        )
        
        self.global_model = self.shapley_aggregator.aggregate_models(
            client_models,
            aggregation_weights,
            self.global_model
        )
        
        global_loss, global_accuracy = self._evaluate_global_model()
        
        self.training_history['rounds'].append(self.current_round)
        self.training_history['global_accuracy'].append(global_accuracy)
        self.training_history['global_loss'].append(global_loss)
        self.training_history['selected_clients'].append([c.client_id for c in selected_clients])
        self.training_history['shapley_values'].append(shapley_values)
        
        print(f"\nGlobal Model: Loss={global_loss:.4f}, Accuracy={global_accuracy:.4f}")
        
        self.client_selector.reset_selection_flags(all_clients)
        
        round_stats = {
            'round': self.current_round,
            'global_loss': global_loss,
            'global_accuracy': global_accuracy,
            'num_selected_clients': len(selected_clients),
            'selected_client_ids': [c.client_id for c in selected_clients],
            'shapley_values': shapley_values,
            'aggregation_weights': aggregation_weights
        }
        
        return round_stats
    
    def _local_train(self, model: nn.Module, client) -> Tuple[float, float]:
        model.train()
        
        dataloader = client.get_dataloader(
            batch_size=self.config.local_batch_size,
            shuffle=True
        )
        
        optimizer = optim.SGD(
            model.parameters(),
            lr=self.config.learning_rate,
            momentum=0.9,
            weight_decay=5e-4
        )
        
        criterion = nn.CrossEntropyLoss()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        for epoch in range(self.config.local_epochs):
            for batch_idx, (data, target) in enumerate(dataloader):
                data, target = data.to(self.config.device), target.to(self.config.device)
                
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item() * len(data)
                _, predicted = torch.max(output.data, 1)
                total_correct += (predicted == target).sum().item()
                total_samples += len(data)
        
        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        accuracy = total_correct / total_samples if total_samples > 0 else 0.0
        
        return avg_loss, accuracy
    
    def _evaluate_global_model(self) -> Tuple[float, float]:
        self.global_model.eval()
        
        dataloader = self.data_manager.get_test_dataloader()
        
        criterion = nn.CrossEntropyLoss()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for data, target in dataloader:
                data, target = data.to(self.config.device), target.to(self.config.device)
                output = self.global_model(data)
                
                loss = criterion(output, target)
                total_loss += loss.item() * len(data)
                
                _, predicted = torch.max(output.data, 1)
                total_correct += (predicted == target).sum().item()
                total_samples += len(data)
        
        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        accuracy = total_correct / total_samples if total_samples > 0 else 0.0
        
        return avg_loss, accuracy
    
    def run_federated_training(self) -> Dict:
        print("Starting Federated Training...")
        print(f"Total rounds: {self.config.global_epochs}")
        print(f"Number of clients: {self.config.num_clients}")
        print(f"Local epochs per round: {self.config.local_epochs}")
        print(f"New clients join at round: {self.config.new_client_join_round}")
        
        for round_idx in range(self.config.global_epochs):
            self.train_round()
            
            if (round_idx + 1) % self.config.log_interval == 0:
                self._save_checkpoint()
        
        final_stats = {
            'final_accuracy': self.training_history['global_accuracy'][-1],
            'final_loss': self.training_history['global_loss'][-1],
            'best_accuracy': max(self.training_history['global_accuracy']),
            'total_rounds': self.current_round,
            'history': self.training_history
        }
        
        print("\n" + "="*50)
        print("Training Complete!")
        print(f"Final Accuracy: {final_stats['final_accuracy']:.4f}")
        print(f"Best Accuracy: {final_stats['best_accuracy']:.4f}")
        print("="*50)
        
        return final_stats
    
    def _save_checkpoint(self):
        checkpoint_path = f"{self.config.save_path}/checkpoint_round_{self.current_round}.pth"
        torch.save({
            'round': self.current_round,
            'model_state_dict': self.global_model.state_dict(),
            'training_history': self.training_history
        }, checkpoint_path)
        print(f"Checkpoint saved to {checkpoint_path}")
    
    def get_training_history(self) -> Dict:
        return self.training_history
    
    def load_checkpoint(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.config.device)
        self.current_round = checkpoint['round']
        self.global_model.load_state_dict(checkpoint['model_state_dict'])
        self.training_history = checkpoint['training_history']
        print(f"Loaded checkpoint from round {self.current_round}")
