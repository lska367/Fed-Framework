import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Tuple

class ClientData:
    def __init__(self, client_id: int, data: Tuple[np.ndarray, np.ndarray]):
        self.client_id = client_id
        self.x = data[0]
        self.y = data[1]
        self.data_size = len(self.y)
        self.selected = False
        
        self.history_metrics = {
            'loss': [],
            'accuracy': [],
            'data_quality': [],
            'contribution': []
        }
    
    def get_dataset(self) -> Dataset:
        return _NumpyDataset(self.x, self.y)
    
    def get_dataloader(self, batch_size: int, shuffle: bool = True) -> DataLoader:
        return DataLoader(
            self.get_dataset(),
            batch_size=batch_size,
            shuffle=shuffle
        )
    
    def compute_data_quality(self) -> float:
        if self.data_size == 0:
            return 0.0
        labels = self.y
        class_distribution = np.bincount(labels, minlength=10)
        class_probs = class_distribution / self.data_size
        entropy = -np.sum(class_probs * np.log(class_probs + 1e-10))
        max_entropy = np.log(10)
        normalized_entropy = entropy / max_entropy
        return normalized_entropy
    
    def update_metrics(self, loss: float, accuracy: float, contribution: float):
        self.history_metrics['loss'].append(loss)
        self.history_metrics['accuracy'].append(accuracy)
        self.history_metrics['contribution'].append(contribution)
        self.history_metrics['data_quality'].append(self.compute_data_quality())
    
    def get_state_vector(self) -> np.ndarray:
        if len(self.history_metrics['loss']) == 0:
            return np.zeros(10)
        
        recent_losses = self.history_metrics['loss'][-5:] if len(self.history_metrics['loss']) >= 5 else self.history_metrics['loss']
        recent_accs = self.history_metrics['accuracy'][-5:] if len(self.history_metrics['accuracy']) >= 5 else self.history_metrics['accuracy']
        
        state = np.array([
            np.mean(recent_losses),
            np.std(recent_losses) + 1e-10,
            np.mean(recent_accs),
            np.std(recent_accs) + 1e-10,
            self.compute_data_quality(),
            self.data_size / 10000.0,
            len(self.history_metrics['loss']),
            np.mean(self.history_metrics['contribution']) if len(self.history_metrics['contribution']) > 0 else 0.0,
            self.selected,
            1.0 if self.data_size > 500 else 0.0
        ])
        return state
    
    def __len__(self):
        return self.data_size

class _NumpyDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.FloatTensor(x.transpose(0, 3, 1, 2)) / 255.0 if x.ndim == 4 else torch.FloatTensor(x)
        self.y = torch.LongTensor(y)
        
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]
