import torch
import torch_npu
import sys
import os

# 添加模型路径
sys.path.append("./model")
from reranker_model_npu import RerankerModel

def test_device_configuration():
    """测试不同设备配置"""
    print("=" * 60)
    print("测试Reranker设备配置")
    print("=" * 60)
    
    # 测试配置列表
    test_configs = [
        {
            'name': '自动检测',
            'config': {
                'model_path': r'/home/nijian/models/bge-reranker-v2-m3',
                'max_length': 512,
                'device': 'auto'
            }
        },
        {
            'name': '指定NPU:0',
            'config': {
                'model_path': r'/home/nijian/models/bge-reranker-v2-m3',
                'max_length': 512,
                'device': 'npu',
                'npu_device_id': 0
            }
        },
        {
            'name': '指定NPU:1',
            'config': {
                'model_path': r'/home/nijian/models/bge-reranker-v2-m3',
                'max_length': 512,
                'device': 'npu',
                'npu_device_id': 1
            }
        },
        {
            'name': '强制CPU',
            'config': {
                'model_path': r'/home/nijian/models/bge-reranker-v2-m3',
                'max_length': 512,
                'device': 'cpu'
            }
        }
    ]
    
    for test_config in test_configs:
        print(f"\n--- 测试: {test_config['name']} ---")
        
        try:
            model = RerankerModel(test_config['config'])
            
            # 打印设备信息
            device_info = model.get_device_info()
            print("设备信息:")
            for key, value in device_info.items():
                print(f"  {key}: {value}")
            
            # 简单推理测试
            test_pairs = [['A:what is panda?', 'B:The giant panda is a bear species.']]
            scores = model.compute_score(test_pairs, normalize=True)
            print(f"推理测试: {scores}")
            print(f"✓ {test_config['name']} 测试成功")
            
        except Exception as e:
            print(f"✗ {test_config['name']} 测试失败: {e}")
        
        print("-" * 40)

def test_dynamic_device_switch():
    """测试动态设备切换"""
    print("\n" + "=" * 60)
    print("测试动态设备切换")
    print("=" * 60)
    
    config = {
        'model_path': r'/home/nijian/models/bge-reranker-v2-m3',
        'max_length': 512,
        'device': 'auto'
    }
    
    try:
        model = RerankerModel(config)
        
        # 测试数据
        test_pairs = [['hello', 'world']]
        
        # 测试原始设备
        print(f"原始设备: {model.device}")
        scores1 = model.compute_score(test_pairs)
        print(f"原始设备推理结果: {scores1}")
        
        # 切换到CPU
        print("\n切换到CPU...")
        model.switch_device('cpu')
        scores2 = model.compute_score(test_pairs)
        print(f"CPU推理结果: {scores2}")
        
        # 尝试切换回NPU
        if torch.npu.is_available():
            print("\n切换回NPU...")
            model.switch_device('npu', device_id=0)
            scores3 = model.compute_score(test_pairs)
            print(f"NPU推理结果: {scores3}")
        
        print("✓ 动态设备切换测试成功")
        
    except Exception as e:
        print(f"✗ 动态设备切换测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_device_configuration()
    test_dynamic_device_switch()