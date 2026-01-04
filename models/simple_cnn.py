import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super(SimpleCNN, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
        
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)
    
    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        
        x = x.view(-1, 128 * 4 * 4)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x
    
    def get_feature_vector(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(-1, 128 * 4 * 4)
        return x

def get_model(num_classes: int = 10) -> SimpleCNN:
    return SimpleCNN(num_classes)

def get_model_params(model: nn.Module) -> dict:
    return model.state_dict()

def set_model_params(model: nn.Module, params: dict):
    model.load_state_dict(params)

def federal_average(models: list) -> nn.Module:
    if not models:
        return None
    
    device = next(models[0].parameters()).device
    global_model = type(models[0])().to(device)
    global_dict = global_model.state_dict()
    n = len(models)
    
    for key in global_dict.keys():
        global_dict[key] = torch.zeros_like(global_dict[key])
        for model in models:
            global_dict[key] += model.state_dict()[key].to(device)
        global_dict[key] = global_dict[key] / n
    
    global_model.load_state_dict(global_dict)
    return global_model
