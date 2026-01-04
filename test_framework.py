import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import random

from config.settings import Config
from data.data_manager import DataManager
from data.client_data import ClientData
from models.simple_cnn import SimpleCNN
from algorithms.ddqn_selector import DDQNClientSelector
from algorithms.shapley_aggregator import ShapleyAggregator

def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

def test_imports():
    print("Testing imports...")
    try:
        from config.settings import Config
        from data.data_manager import DataManager
        from data.client_data import ClientData
        from models.simple_cnn import SimpleCNN
        from algorithms.ddqn_selector import DDQNClientSelector
        from algorithms.shapley_aggregator import ShapleyAggregator
        from core.federated_trainer import FederatedTrainer
        print("  ✓ All imports successful")
        return True
    except Exception as e:
        print(f"  ✗ Import failed: {e}")
        return False

def test_config():
    print("\nTesting configuration...")
    try:
        config = Config()
        assert config.num_clients == 10
        assert config.global_epochs == 200
        assert config.device in ['cuda', 'cpu']
        print(f"  ✓ Config created successfully")
        print(f"    - Device: {config.device}")
        print(f"    - Number of clients: {config.num_clients}")
        print(f"    - Global epochs: {config.global_epochs}")
        return True
    except Exception as e:
        print(f"  ✗ Config test failed: {e}")
        return False

def test_model():
    print("\nTesting SimpleCNN model...")
    try:
        model = SimpleCNN(num_classes=10)
        x = torch.randn(2, 3, 32, 32)
        y = model(x)
        assert y.shape == (2, 10)
        print(f"  ✓ SimpleCNN forward pass successful")
        print(f"    - Input shape: {x.shape}")
        print(f"    - Output shape: {y.shape}")
        return True
    except Exception as e:
        print(f"  ✗ Model test failed: {e}")
        return False

def test_client_data():
    print("\nTesting ClientData...")
    try:
        x = np.random.randint(0, 256, (100, 32, 32, 3), dtype=np.uint8)
        y = np.random.randint(0, 10, 100)
        
        client = ClientData(client_id=0, data=(x, y))
        
        assert len(client) == 100
        quality = client.compute_data_quality()
        assert 0 <= quality <= 1
        
        state = client.get_state_vector()
        assert len(state) == 10
        
        print(f"  ✓ ClientData works correctly")
        print(f"    - Data size: {len(client)}")
        print(f"    - Data quality: {quality:.3f}")
        print(f"    - State vector shape: {state.shape}")
        return True
    except Exception as e:
        print(f"  ✗ ClientData test failed: {e}")
        return False

def test_ddqn_selector():
    print("\nTesting DDQN Client Selector...")
    try:
        config = Config()
        selector = DDQNClientSelector(config)
        
        assert selector.q_network is not None
        assert selector.replay_buffer is not None
        
        x = np.random.randint(0, 256, (100, 32, 32, 3), dtype=np.uint8)
        y = np.random.randint(0, 10, 100)
        
        clients = [ClientData(i, (x.copy(), y.copy())) for i in range(5)]
        
        model = SimpleCNN()
        test_loader = None
        
        selected = selector.select_clients(clients, model, test_loader, num_to_select=3)
        
        assert len(selected) == 3
        
        print(f"  ✓ DDQN Selector works correctly")
        print(f"    - Selected {len(selected)} clients")
        print(f"    - Epsilon: {selector.epsilon:.3f}")
        return True
    except Exception as e:
        print(f"  ✗ DDQN Selector test failed: {e}")
        return False

def test_shapley_aggregator():
    print("\nTesting Shapley Aggregator...")
    try:
        config = Config()
        aggregator = ShapleyAggregator(config)
        
        x = np.random.randint(0, 256, (100, 32, 32, 3), dtype=np.uint8)
        y = np.random.randint(0, 10, 100)
        
        clients = [ClientData(i, (x.copy(), y.copy())) for i in range(3)]
        
        model = SimpleCNN()
        test_loader = None
        device = torch.device('cpu')
        
        shapley_values = aggregator.compute_shapley_values(clients, model, test_loader, device)
        
        print(f"  ✓ Shapley Aggregator works correctly")
        print(f"    - Computed values for {len(shapley_values)} clients")
        
        weights = aggregator.get_aggregation_weights(shapley_values, clients)
        print(f"    - Aggregation weights sum: {sum(weights.values()):.3f}")
        
        return True
    except Exception as e:
        print(f"  ✗ Shapley Aggregator test failed: {e}")
        return False

def main():
    print("="*60)
    print("Federated Learning Framework - Unit Tests")
    print("="*60)
    
    set_seeds(42)
    
    results = []
    results.append(("Imports", test_imports()))
    results.append(("Config", test_config()))
    results.append(("Model", test_model()))
    results.append(("ClientData", test_client_data()))
    results.append(("DDQN Selector", test_ddqn_selector()))
    results.append(("Shapley Aggregator", test_shapley_aggregator()))
    
    print("\n" + "="*60)
    print("Test Results Summary")
    print("="*60)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for name, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"  {status}: {name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Framework is ready to use.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
