from typing import List, Dict, Optional
from data.client_data import ClientData

class ClientManager:
    def __init__(self, config):
        self.config = config
        self.clients: Dict[int, ClientData] = {}
        self.max_client_id = 0
    
    def add_clients(self, clients: List[ClientData]):
        for client in clients:
            if client.client_id is None:
                client.client_id = self.max_client_id
                self.max_client_id += 1
            self.clients[client.client_id] = client
            if client.client_id >= self.max_client_id:
                self.max_client_id = client.client_id + 1
    
    def remove_client(self, client_id: int) -> bool:
        if client_id in self.clients:
            del self.clients[client_id]
            return True
        return False
    
    def get_client(self, client_id: int) -> Optional[ClientData]:
        return self.clients.get(client_id)
    
    def get_all_clients(self) -> List[ClientData]:
        return list(self.clients.values())
    
    def get_available_clients(self) -> List[ClientData]:
        return [c for c in self.clients.values()]
    
    def get_selected_clients(self) -> List[ClientData]:
        return [c for c in self.clients.values() if c.selected]
    
    def select_clients(self, client_ids: List[int]):
        for client in self.clients.values():
            client.selected = False
        for client_id in client_ids:
            if client_id in self.clients:
                self.clients[client_id].selected = True
    
    def reset_selection(self):
        for client in self.clients.values():
            client.selected = False
    
    def update_client_metrics(self, client_id: int, loss: float, accuracy: float, contribution: float):
        client = self.get_client(client_id)
        if client:
            client.update_metrics(loss, accuracy, contribution)
    
    def get_client_stats(self) -> Dict:
        stats = {
            'total_clients': len(self.clients),
            'selected_count': sum(1 for c in self.clients.values() if c.selected),
            'total_samples': sum(len(c) for c in self.clients.values()),
            'clients': {}
        }
        
        for client_id, client in self.clients.items():
            stats['clients'][client_id] = {
                'data_size': len(client),
                'selected': client.selected,
                'data_quality': client.compute_data_quality(),
                'avg_loss': sum(client.history_metrics['loss']) / len(client.history_metrics['loss']) if client.history_metrics['loss'] else 0,
                'avg_accuracy': sum(client.history_metrics['accuracy']) / len(client.history_metrics['accuracy']) if client.history_metrics['accuracy'] else 0
            }
        
        return stats
    
    def __len__(self):
        return len(self.clients)
