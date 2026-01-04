import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from typing import Tuple, List, Dict, Optional
from .client_data import ClientData
from .cifar10_partition import CIFAR10Partitioner
from torch.utils.data import DataLoader

class DataManager:
    def __init__(self, config):
        self.config = config
        self.clients: Dict[int, ClientData] = {}
        self.all_data: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.test_data: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._load_and_partition_data()
    
    def _load_and_partition_data(self):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        train_dataset = torchvision.datasets.CIFAR10(
            root=self.config.data_path,
            train=True,
            download=True,
            transform=transform
        )
        
        test_dataset = torchvision.datasets.CIFAR10(
            root=self.config.data_path,
            train=False,
            download=True,
            transform=transform
        )
        
        train_data = (train_dataset.data, np.array(train_dataset.targets))
        test_data = (test_dataset.data, np.array(test_dataset.targets))
        
        self.all_data = train_data
        self.test_data = test_data
        
        partitioner = CIFAR10Partitioner(
            train_data,
            self.config.num_clients,
            alpha=0.1,
            num_classes=10
        )
        
        for i in range(self.config.num_clients):
            client_data = partitioner.get_client_data(i)
            self.clients[i] = ClientData(i, client_data)
        
        print(f"DataManager initialized with {len(self.clients)} clients")
        for cid, client in self.clients.items():
            print(f"  Client {cid}: {len(client)} samples, quality={client.compute_data_quality():.3f}")
    
    def get_all_clients(self) -> List[ClientData]:
        return list(self.clients.values())
    
    def get_active_clients(self) -> List[ClientData]:
        return [c for c in self.clients.values() if c.selected]
    
    def get_client_by_id(self, client_id: int) -> Optional[ClientData]:
        return self.clients.get(client_id)
    
    def add_new_clients(self, num_new: int, start_id: int = None) -> List[ClientData]:
        if start_id is None:
            start_id = max(self.clients.keys()) + 1 if self.clients else 0
        
        partitioner = CIFAR10Partitioner(
            self.all_data,
            num_new,
            alpha=0.5,
            num_classes=10
        )
        
        new_clients = []
        for i in range(num_new):
            client_id = start_id + i
            client_data = partitioner.get_client_data(i)
            new_clients.append(ClientData(client_id, client_data))
            self.clients[client_id] = new_clients[-1]
        
        print(f"Added {num_new} new clients (IDs: {[c.client_id for c in new_clients]})")
        return new_clients
    
    def get_test_dataloader(self, batch_size: int = 128) -> DataLoader:
        x, y = self.test_data
        dataset = _TestDataset(x, y)
        return DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    def get_data_stats(self) -> Dict:
        stats = {
            'total_clients': len(self.clients),
            'total_samples': sum(len(c) for c in self.clients.values()),
            'avg_samples_per_client': sum(len(c) for c in self.clients.values()) / len(self.clients),
            'client_data_sizes': {cid: len(c) for cid, c in self.clients.items()}
        }
        return stats

class _TestDataset(torch.utils.data.Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.FloatTensor(x.transpose(0, 3, 1, 2)) / 255.0
        self.y = torch.LongTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]
