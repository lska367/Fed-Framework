import numpy as np
from typing import Tuple

class CIFAR10Partitioner:
    def __init__(self, data: Tuple[np.ndarray, np.ndarray], 
                 num_clients: int, 
                 alpha: float = 0.1,
                 num_classes: int = 10):
        self.data = data
        self.num_clients = num_clients
        self.alpha = alpha
        self.num_classes = num_classes
        self.client_indices = self._partition_data()
    
    def _partition_data(self) -> list:
        x, y = self.data
        client_indices = [[] for _ in range(self.num_clients)]
        
        class_indices = [[] for _ in range(self.num_classes)]
        for idx, label in enumerate(y):
            class_indices[label].append(idx)
        
        for c in range(self.num_classes):
            np.random.shuffle(class_indices[c])
        
        for client_id in range(self.num_clients):
            for class_id in range(self.num_classes):
                class_data = class_indices[class_id]
                n_class = len(class_data)
                
                if n_class == 0:
                    continue
                
                proportions = np.random.dirichlet(np.repeat(self.alpha, self.num_clients))
                proportions = proportions / (proportions.sum() + 1e-10)
                
                if client_id < self.num_clients - 1:
                    n分配 = int(proportions[client_id] * n_class)
                    if n分配 > len(class_data):
                        n分配 = len(class_data)
                else:
                    n分配 = len(class_data) - sum(
                        int(proportions[j] * n_class) for j in range(self.num_clients - 1)
                    )
                
                indices = class_data[:n分配]
                class_data = class_data[n分配:]
                client_indices[client_id].extend(indices)
        
        for client_id in range(self.num_clients):
            np.random.shuffle(client_indices[client_id])
        
        return client_indices
    
    def get_client_data(self, client_id: int) -> Tuple[np.ndarray, np.ndarray]:
        if client_id >= self.num_clients:
            raise ValueError(f"Client ID {client_id} exceeds number of clients {self.num_clients}")
        
        indices = self.client_indices[client_id]
        x = self.data[0][indices]
        y = self.data[1][indices]
        return x, y
    
    def get_all_clients_data(self) -> list:
        return [self.get_client_data(i) for i in range(self.num_clients)]
