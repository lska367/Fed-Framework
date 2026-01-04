import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque, namedtuple
import random
from typing import List, Dict, Optional

Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, *args):
        self.buffer.append(Transition(*args))
    
    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        return Transition(*zip(*batch))
    
    def __len__(self):
        return len(self.buffer)

class DDQNClientSelector:
    def __init__(self, config):
        self.state_dim = config.ddqn_state_dim
        self.action_dim = config.ddqn_action_dim
        self.hidden_dim = config.ddqn_hidden_dim
        self.lr = config.ddqn_lr
        self.gamma = config.ddqn_gamma
        self.epsilon = config.ddqn_epsilon
        self.epsilon_min = config.ddqn_epsilon_min
        self.epsilon_decay = config.ddqn_epsilon_decay
        self.buffer_size = config.ddqn_buffer_size
        self.batch_size = config.ddqn_batch_size
        self.target_update = config.ddqn_target_update
        
        self.q_network = QNetwork(self.state_dim, self.action_dim, self.hidden_dim)
        self.target_network = QNetwork(self.state_dim, self.action_dim, self.hidden_dim)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.lr)
        self.replay_buffer = ReplayBuffer(self.buffer_size)
        
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.training_step = 0
        
        self.selection_history = []
    
    def select_clients(self, clients: List, global_model: nn.Module, 
                       test_dataloader, num_to_select: Optional[int] = None) -> List:
        if num_to_select is None:
            num_to_select = max(1, int(len(clients) * 0.5))
        
        states = []
        for client in clients:
            state = client.get_state_vector()
            states.append(state)
        
        states_tensor = torch.FloatTensor(np.array(states))
        
        with torch.no_grad():
            q_values = self.q_network(states_tensor)
        
        selected_clients = []
        available_indices = list(range(len(clients)))
        
        for _ in range(num_to_select):
            if not available_indices:
                break
            
            best_actions = []
            for idx in available_indices:
                action = q_values[idx].argmax().item()
                best_actions.append((idx, action, q_values[idx, action].item()))
            
            best_actions.sort(key=lambda x: x[2], reverse=True)
            
            if random.random() < self.epsilon:
                chosen_idx = random.choice(available_indices)
            else:
                if best_actions:
                    chosen_idx = best_actions[0][0]
                else:
                    chosen_idx = random.choice(available_indices)
            
            selected_clients.append(clients[chosen_idx])
            clients[chosen_idx].selected = True
            available_indices.remove(chosen_idx)
        
        self.selection_history.append({
            'round': len(self.selection_history),
            'selected_ids': [c.client_id for c in selected_clients],
            'epsilon': self.epsilon
        })
        
        return selected_clients
    
    def update(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)
        
        if len(self.replay_buffer) < self.batch_size:
            return
        
        transitions = self.replay_buffer.sample(self.batch_size)
        batch = Transition(*zip(*transitions))
        
        state_batch = torch.FloatTensor(np.array(batch.state))
        action_batch = torch.LongTensor(batch.action)
        reward_batch = torch.FloatTensor(batch.reward)
        next_state_batch = torch.FloatTensor(np.array(batch.next_state))
        done_batch = torch.FloatTensor(batch.done)
        
        current_q = self.q_network(state_batch).gather(1, action_batch.unsqueeze(1)).squeeze(1)
        
        with torch.no_grad():
            next_actions = self.q_network(next_state_batch).argmax(1)
            next_q = self.target_network(next_state_batch).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q = reward_batch + (1 - done_batch) * self.gamma * next_q
        
        loss = nn.MSELoss()(current_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.training_step += 1
        if self.training_step % self.target_update == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def compute_reward(self, client, global_model: nn.Module,
                       test_dataloader, device: torch.device) -> float:
        client_model = type(global_model)()
        client_model.load_state_dict(global_model.state_dict())
        
        for name, param in client_model.named_parameters():
            if param.requires_grad:
                noise = torch.randn_like(param) * 0.01
                param.data += noise
        
        accuracy = self._evaluate_model(client_model, test_dataloader, device)
        
        data_quality = client.compute_data_quality()
        data_size_factor = min(len(client) / 5000.0, 1.0)
        
        reward = accuracy * 0.7 + data_quality * 0.2 + data_size_factor * 0.1
        
        return reward
    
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
    
    def reset_selection_flags(self, clients: List):
        for client in clients:
            client.selected = False
    
    def get_selection_stats(self) -> Dict:
        if not self.selection_history:
            return {}
        
        all_selected = []
        for record in self.selection_history:
            all_selected.extend(record['selected_ids'])
        
        from collections import Counter
        selection_counts = Counter(all_selected)
        
        return {
            'total_rounds': len(self.selection_history),
            'selection_counts': dict(selection_counts),
            'avg_selection_rate': {str(k): v / len(self.selection_history) 
                                   for k, v in selection_counts.items()}
        }
