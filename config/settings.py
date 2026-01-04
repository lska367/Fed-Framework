import os
import torch

class Config:
    def __init__(self):
        self.seed = 42
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)
        
        # self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else torch.device('cpu')
        
        self.data_path = './data'
        self.dataset_name = 'cifar10'
        
        self.num_clients = 10
        self.num_new_clients = 3
        self.new_client_join_round = 100
        
        self.local_epochs = 5
        self.local_batch_size = 32
        self.learning_rate = 0.01
        
        self.global_epochs = 200
        self.fraction_fit = 0.5
        self.fraction_eval = 0.5
        
        self.ddqn_state_dim = 10
        self.ddqn_action_dim = 2
        self.ddqn_hidden_dim = 128
        self.ddqn_lr = 0.001
        self.ddqn_gamma = 0.99
        self.ddqn_epsilon = 1.0
        self.ddqn_epsilon_min = 0.01
        self.ddqn_epsilon_decay = 0.995
        self.ddqn_buffer_size = 10000
        self.ddqn_batch_size = 64
        self.ddqn_target_update = 10
        
        self.shapley_samples = 100
        self.shapley_alpha = 0.1
        
        self.save_path = './checkpoints'
        self.log_interval = 10
        self.eval_interval = 10
        
        os.makedirs(self.save_path, exist_ok=True)

config = Config()
