import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Dict, Tuple
import random

class ShapleyAggregator:
    def __init__(self, config):
        self.config = config
        self.shapley_values: Dict[int, float] = {}
        self.sample_size = config.shapley_samples
        self.alpha = config.shapley_alpha
    
    def compute_shapley_values(self, 
                               clients: List,
                               global_model: nn.Module,
                               test_dataloader,
                               device: torch.device) -> Dict[int, float]:
        if len(clients) == 0:
            return {}
        
        baseline_model = type(global_model)()
        baseline_model.load_state_dict(global_model.state_dict())
        baseline_accuracy = self._evaluate_model(baseline_model, test_dataloader, device)
        
        shapley_values = {}
        total_data = sum(len(client) for client in clients)
        
        for client in clients:
            contribution = self._estimate_client_contribution(
                client, clients, global_model, 
                baseline_accuracy, test_dataloader, device
            )
            data_weight = len(client) / total_data
            shapley_values[client.client_id] = contribution * (1 - self.alpha) + data_weight * self.alpha
            self.shapley_values[client.client_id] = shapley_values[client.client_id]
        
        return shapley_values
    
    def _estimate_client_contribution(self, 
                                      target_client,
                                      all_clients: List,
                                      global_model: nn.Module,
                                      baseline_accuracy: float,
                                      test_dataloader,
                                      device: torch.device) -> float:
        subset_without = [c for c in all_clients if c.client_id != target_client.client_id]
        
        if len(subset_without) == 0:
            return baseline_accuracy
        
        random.shuffle(subset_without)
        subset_size = min(len(subset_without), 5)
        subset = subset_without[:subset_size]
        
        temp_model = type(global_model)()
        temp_model.load_state_dict(global_model.state_dict())
        
        weighted_sum = 0
        
        for i, other_client in enumerate(subset):
            if i == 0:
                marginal_contribution = 0
            else:
                prev_subset = subset[:i]
                models_to_aggregate = [temp_model]
                for client in prev_subset:
                    client_model = self._train_client_model(
                        client, temp_model, device
                    )
                    models_to_aggregate.append(client_model)
                
                model_prev = self._aggregate_models(models_to_aggregate)
                accuracy_prev = self._evaluate_model(model_prev, test_dataloader, device)
                marginal_contribution = accuracy_prev - baseline_accuracy
            
            weight = 1.0 / len(subset)
            weighted_sum += marginal_contribution * weight
        
        return max(0, weighted_sum)
    
    def _train_client_model(self, client, base_model, device) -> nn.Module:
        client_model = type(base_model)()
        client_model.load_state_dict(base_model.state_dict())
        client_model.to(device)
        
        client_model.train()
        
        dataloader = client.get_dataloader(
            batch_size=self.config.local_batch_size,
            shuffle=True
        )
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(
            client_model.parameters(),
            lr=self.config.learning_rate,
            momentum=0.9
        )
        
        for epoch in range(1):
            for data, target in dataloader:
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = client_model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
        
        return client_model
    
    def _aggregate_models(self, models: List[nn.Module]) -> nn.Module:
        if not models:
            return None
        
        from models.simple_cnn import federal_average
        if len(models) == 1:
            return models[0]
        
        return federal_average(models)
    
    def _evaluate_model(self, model: nn.Module, 
                        dataloader, device: torch.device) -> float:
        model.eval()
        model.to(device)
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in dataloader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        return correct / total if total > 0 else 0.0
    
    def get_aggregation_weights(self, 
                                shapley_values: Dict[int, float],
                                clients: List) -> Dict[int, float]:
        if not shapley_values:
            n = len(clients)
            return {client.client_id: 1.0 / n for client in clients}
        
        values = list(shapley_values.values())
        min_val = min(values)
        max_val = max(values)
        
        if max_val - min_val < 1e-10:
            normalized = {k: 1.0 / len(values) for k in shapley_values.keys()}
        else:
            normalized = {
                k: (v - min_val) / (max_val - min_val + 1e-10) 
                for k, v in shapley_values.items()
            }
        
        total = sum(normalized.values())
        weights = {k: v / total for k, v in normalized.items()}
        
        return weights
    
    def aggregate_models(self, 
                         models: Dict[int, nn.Module],
                         weights: Dict[int, float],
                         global_model: nn.Module) -> nn.Module:
        if not models:
            return global_model
        
        aggregated_params = {}
        for name, param in global_model.named_parameters():
            aggregated_params[name] = torch.zeros_like(param)
        
        total_weight = 0
        for client_id, model in models.items():
            weight = weights.get(client_id, 1.0 / len(models))
            for name, param in model.named_parameters():
                aggregated_params[name] += weight * param.data
            total_weight += weight
        
        if total_weight > 0:
            for name in aggregated_params:
                aggregated_params[name] = aggregated_params[name] / total_weight
        
        global_dict = global_model.state_dict()
        for key in global_dict:
            if key not in aggregated_params:
                aggregated_params[key] = global_dict[key]
        
        global_model.load_state_dict(aggregated_params)
        return global_model
    
    def get_shapley_stats(self) -> Dict:
        if not self.shapley_values:
            return {}
        
        values = list(self.shapley_values.values())
        return {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values),
            'values': self.shapley_values.copy()
        }
