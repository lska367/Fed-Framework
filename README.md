# Fed-Framework: 联邦学习实验框架

## 📋 项目概述

Fed-Framework是一个完整的联邦学习实验框架，实现了基于强化学习的客户端选择机制（DDQN）和改进的Shapley价值度量算法。该框架支持动态客户端加入、CIFAR-10数据集上的非IID划分，以及灵活的配置管理。

### 核心特性

- **🎯 双阶段客户端选择**: 第一阶段使用DDQN算法智能选择高质量客户端
- **📊 价值感知聚合**: 第二阶段基于改进Shapley算法计算各客户端贡献度
- **🔄 动态扩展**: 支持在训练过程中动态添加新客户端（第100轮）
- **📁 完整数据接口**: 统一的API设计，易于扩展和集成
- **⚙️ 灵活配置**: 可通过命令行参数或配置文件定制所有参数

## 🏗️ 架构设计

```
Fed-Framework/
├── config/                 # 配置管理
│   └── settings.py        # 全局配置参数
├── data/                   # 数据模块
│   ├── client_data.py     # 客户端数据接口
│   ├── data_manager.py    # 数据管理器
│   └── cifar10_partition.py # CIFAR-10非IID划分
├── models/                 # 模型定义
│   └── simple_cnn.py      # SimpleCNN模型
├── algorithms/             # 核心算法
│   ├── ddqn_selector.py   # DDQN客户端选择算法
│   └── shapley_aggregator.py # 改进Shapley聚合算法
├── clients/                # 客户端管理
│   └── client_manager.py  # 客户端管理器
├── core/                   # 联邦学习核心
│   └── federated_trainer.py # 联邦训练器
├── main.py                 # 主训练脚本
└── test_framework.py       # 单元测试
```

### 核心流程

```
┌─────────────────────────────────────────────────────────────────┐
│                      联邦学习训练流程                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────┐    ┌─────────────────┐    ┌─────────────────┐ │
│  │ 初始化阶段  │ -> │  客户端选择阶段  │ -> │   本地训练阶段  │ │
│  │             │    │  (DDQN算法)     │    │                 │ │
│  └─────────────┘    └─────────────────┘    └─────────────────┘ │
│                                                    │            │
│                                                    v            │
│  ┌─────────────┐    ┌─────────────────┐    ┌─────────────────┐ │
│  │  保存检查点 │ <- │ Shapley价值计算 │ <- │   聚合阶段      │ │
│  │             │    │  & 权重分配     │    │                 │ │
│  └─────────────┘    └─────────────────┘    └─────────────────┘ │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## 🚀 快速开始

### 环境要求

- Python 3.8+
- PyTorch 2.0+
- torchvision
- NumPy
- (可选) CUDA支持

### 安装依赖

```bash
pip install torch torchvision numpy
```

### 基础使用

```bash
# 运行默认配置（200轮训练）
python main.py

# 自定义参数
python main.py --num_clients 10 --global_epochs 200 --local_epochs 5

# 快速测试（5轮）
python main.py --global_epochs 5 --local_epochs 2

# 查看帮助
python main.py --help
```

### 运行测试

```bash
python test_framework.py
```

## 📖 API使用示例

### 1. 基础框架初始化

```python
from config.settings import Config
from data.data_manager import DataManager
from algorithms.ddqn_selector import DDQNClientSelector
from algorithms.shapley_aggregator import ShapleyAggregator
from core.federated_trainer import FederatedTrainer

# 初始化配置
config = Config()
config.num_clients = 10
config.global_epochs = 200
config.local_epochs = 5

# 初始化组件
data_manager = DataManager(config)
client_selector = DDQNClientSelector(config)
shapley_aggregator = ShapleyAggregator(config)
trainer = FederatedTrainer(config, data_manager, client_selector, shapley_aggregator)

# 开始训练
results = trainer.run_federated_training()
```

### 2. 自定义数据接口

```python
import numpy as np
from data.client_data import ClientData

# 创建自定义客户端数据
x_train = np.random.randn(1000, 32, 32, 3)
y_train = np.random.randint(0, 10, 1000)

client = ClientData(client_id=0, data=(x_train, y_train))

# 获取数据质量评估
quality = client.compute_data_quality()

# 获取DDQN状态向量
state = client.get_state_vector()

# 获取数据加载器
dataloader = client.get_dataloader(batch_size=32, shuffle=True)
```

### 3. 单独使用DDQN选择器

```python
from algorithms.ddqn_selector import DDQNClientSelector

selector = DDQNClientSelector(config)

# 选择客户端
selected_clients = selector.select_clients(
    clients=all_clients,
    global_model=global_model,
    test_dataloader=test_loader,
    num_to_select=5
)

# 获取选择统计
stats = selector.get_selection_stats()
```

### 4. 单独使用Shapley聚合器

```python
from algorithms.shapley_aggregator import ShapleyAggregator

aggregator = ShapleyAggregator(config)

# 计算Shapley值
shapley_values = aggregator.compute_shapley_values(
    clients=selected_clients,
    global_model=global_model,
    test_dataloader=test_loader,
    device=config.device
)

# 获取聚合权重
weights = aggregator.get_aggregation_weights(shapley_values, selected_clients)

# 聚合模型
global_model = aggregator.aggregate_models(client_models, weights, global_model)
```

## ⚙️ 配置参数

### 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--num_clients` | 10 | 初始客户端数量 |
| `--num_new_clients` | 3 | 新加入客户端数量 |
| `--new_client_join_round` | 100 | 新客户端加入轮次 |
| `--global_epochs` | 200 | 总训练轮数 |
| `--local_epochs` | 5 | 每轮本地训练轮数 |
| `--local_batch_size` | 32 | 本地训练批次大小 |
| `--learning_rate` | 0.01 | 学习率 |
| `--fraction_fit` | 0.5 | 每轮选择客户端比例 |
| `--data_path` | ./data | 数据存储路径 |
| `--save_path` | ./checkpoints | 检查点保存路径 |
| `--seed` | 42 | 随机种子 |
| `--log_interval` | 10 | 日志输出间隔 |
| `--eval_interval` | 10 | 评估间隔 |

### DDQN参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `ddqn_state_dim` | 10 | 状态向量维度 |
| `ddqn_action_dim` | 2 | 动作空间维度 |
| `ddqn_hidden_dim` | 128 | 隐藏层维度 |
| `ddqn_lr` | 0.001 | 学习率 |
| `ddqn_gamma` | 0.99 | 折扣因子 |
| `ddqn_epsilon` | 1.0 | 探索率初始值 |
| `ddqn_epsilon_min` | 0.01 | 探索率最小值 |
| `ddqn_epsilon_decay` | 0.995 | 探索率衰减 |
| `ddqn_buffer_size` | 10000 | 经验回放缓冲区大小 |
| `ddqn_batch_size` | 64 | 批次大小 |
| `ddqn_target_update` | 10 | 目标网络更新频率 |

### Shapley参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `shapley_samples` | 100 | 采样数量 |
| `shapley_alpha` | 0.1 | 数据量权重系数 |

## 🧠 算法详解

### 1. DDQN客户端选择算法

**状态空间** (10维):
- 平均损失和标准差
- 平均准确率和标准差
- 数据质量（基于类别分布的熵）
- 数据量比例
- 训练轮次
- 历史贡献度
- 当前选择状态
- 是否为大数据客户端

**动作空间**:
- 0: 不选择该客户端
- 1: 选择该客户端

**奖励函数**:
```python
reward = accuracy * 0.7 + data_quality * 0.2 + data_size_factor * 0.1
```

**Q网络结构**:
```
Input(10) -> Linear(128) -> ReLU -> Linear(128) -> ReLU -> Linear(2)
```

### 2. 改进Shapley价值度量

**传统Shapley值**:
$$\phi_i = \frac{1}{N!} \sum_{S \subseteq N \setminus \{i\}} |S|! (N - |S| - 1)! [v(S \cup \{i\}) - v(S)]$$

**改进方案**:

1. **采样估计**: 随机采样子集而非全量计算
2. **数据量权重**: 融合数据量作为正则化项
$$\text{weighted\_shapley}_i = (1 - \alpha) \cdot \phi_i + \alpha \cdot \frac{|D_i|}{\sum_j |D_j|}$$

3. **边际贡献近似**: 使用小规模子集估计边际贡献

**聚合权重**:
```python
normalized = (value - min_val) / (max_val - min_val)
weights = normalized / sum(normalized)
```

### 3. SimpleCNN模型架构

```python
SimpleCNN(
  (conv1): Conv2d(3, 32, kernel_size=3, padding=1)
  (bn1): BatchNorm2d(32)
  (conv2): Conv2d(32, 64, kernel_size=3, padding=1)
  (bn2): BatchNorm2d(64)
  (conv3): Conv2d(64, 128, kernel_size=3, padding=1)
  (bn3): BatchNorm2d(128)
  (pool): MaxPool2d(2, 2)
  (dropout): Dropout(0.25)
  (fc1): Linear(128*4*4, 256)
  (fc2): Linear(256, 10)
)
```

输入: [batch, 3, 32, 32]
输出: [batch, 10]

## 📊 实验结果

### 训练日志示例

```
Round 1/200
Selected 5 clients for training
  Training client 0...    Client 0: Loss=0.2055, Accuracy=0.9344
  Training client 4...    Client 4: Loss=0.3751, Accuracy=0.8697
Shapley values: {0: 0.031, 4: 0.048, ...}
Global Model: Loss=2.3000, Accuracy=0.1356

Checkpoint saved to ./checkpoints/checkpoint_round_1.pth
```

### 结果文件结构

```json
{
  "config": {
    "num_clients": 10,
    "global_epochs": 200,
    ...
  },
  "results": {
    "final_accuracy": 0.1602,
    "final_loss": 2.2855,
    "best_accuracy": 0.2011,
    "total_rounds": 200
  },
  "history": {
    "rounds": [1, 2, 3, ...],
    "global_accuracy": [0.1356, 0.1884, ...],
    "global_loss": [2.30, 2.29, ...],
    "selected_clients": [[0,4,2,7,6], ...],
    "shapley_values": [{0: 0.031, ...}, ...]
  }
}
```

## 🔧 扩展开发

### 添加新数据集

1. 在 `data/` 目录下创建新的数据分区器
2. 实现 `get_client_data(client_id)` 方法
3. 更新 `DataManager` 以支持新数据集

```python
class CustomPartitioner:
    def __init__(self, data, num_clients, alpha=0.1):
        self.data = data
        self.num_clients = num_clients
        self.client_indices = self._partition_data()
    
    def _partition_data(self):
        # 实现数据划分逻辑
        pass
    
    def get_client_data(self, client_id):
        indices = self.client_indices[client_id]
        return self.data[0][indices], self.data[1][indices]
```

### 添加新模型

1. 在 `models/` 目录下创建新模型文件
2. 实现标准PyTorch模型接口
3. 可选：实现 `get_feature_vector()` 方法用于特征提取

```python
class CustomModel(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # 定义模型结构
    
    def forward(self, x):
        # 前向传播
        return x
```

### 添加新选择算法

1. 在 `algorithms/` 目录下创建新选择器
2. 继承 `BaseSelector` 或实现相同接口
3. 实现 `select_clients()` 方法

```python
class NewClientSelector:
    def __init__(self, config):
        self.config = config
    
    def select_clients(self, clients, global_model, test_loader, num_to_select):
        # 实现选择逻辑
        return selected_clients
```

## 📁 文件说明

### 核心文件

| 文件 | 功能 |
|------|------|
| `main.py` | 主训练入口 |
| `config/settings.py` | 全局配置 |
| `core/federated_trainer.py` | 联邦训练器 |
| `data/data_manager.py` | 数据管理 |
| `algorithms/ddqn_selector.py` | DDQN选择算法 |
| `algorithms/shapley_aggregator.py` | Shapley聚合算法 |

### 输出文件

| 类型 | 路径 | 说明 |
|------|------|------|
| 检查点 | `./checkpoints/checkpoint_round_*.pth` | 模型检查点 |
| 结果 | `./checkpoints/results_*.json` | 训练结果JSON |
| 日志 | 控制台输出 | 实时训练日志 |

## 🐛 常见问题

### 1. 内存不足

```bash
# 减少客户端数量
python main.py --num_clients 5

# 减小批次大小
python main.py --local_batch_size 16
```

### 2. 训练不收敛

```bash
# 调整学习率
python main.py --learning_rate 0.001

# 增加本地训练轮数
python main.py --local_epochs 10
```

### 3. SSL证书错误（数据集下载）

```python
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
```

### 4. 设备选择问题

框架会自动选择CUDA > MPS > CPU，如需强制使用CPU：

```python
# 在settings.py中修改
config.device = torch.device('cpu')
```

## 📝 许可证

本项目基于MIT许可证开源。

## 🤝 贡献

欢迎提交Issue和Pull Request！

## 📧 联系方式

如有问题，请通过GitHub Issues联系。

---

**注意**: 本框架仅供研究使用。在实际应用中，请考虑安全性、隐私保护等额外因素。
