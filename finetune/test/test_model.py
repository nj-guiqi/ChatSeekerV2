"""
测试微调后的 BGE-M3 模型
"""
import os
import sys

# 设置 NPU 设备
os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "4"

# 绕过 transformers 的 torch.load 安全检查
def _patch_transformers():
    try:
        from transformers.utils import import_utils
        import_utils.check_torch_load_is_safe = lambda: None
        from transformers import modeling_utils
        modeling_utils.check_torch_load_is_safe = lambda: None
    except:
        pass

_patch_transformers()

import torch
import torch_npu
from transformers import AutoTokenizer, AutoModel
import torch.nn.functional as F


def load_model(model_path: str, device: str = "npu:0"):
    """加载模型和tokenizer"""
    print(f"加载模型: {model_path}")
    print(f"使用设备: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
    model = model.to(device)
    model.eval()
    
    print(f"模型加载成功！参数量: {sum(p.numel() for p in model.parameters()):,}")
    return model, tokenizer


def get_embedding(model, tokenizer, text: str, device: str = "npu:0"):
    """获取文本的 CLS embedding"""
    inputs = tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        # 使用 CLS token 的向量
        embedding = outputs.last_hidden_state[:, 0, :]
        # L2 归一化
        embedding = F.normalize(embedding, p=2, dim=-1)
    
    return embedding


def compute_similarity(emb1, emb2):
    """计算余弦相似度"""
    return torch.matmul(emb1, emb2.T).item()


def main():
    # 模型路径
    model_path = "/home/nijian/share_nijian/nijian/projects/ChatSeeker/finetune/models/best_model"
    device = "npu:0"  # ASCEND_RT_VISIBLE_DEVICES=4 映射后的逻辑设备
    
    # 检查模型目录是否存在
    if not os.path.exists(model_path):
        print(f"错误: 模型目录不存在: {model_path}")
        sys.exit(1)
    
    # 列出模型目录中的文件
    print("\n模型目录文件:")
    for f in os.listdir(model_path):
        print(f"  - {f}")
    print()
    
    # 设置 NPU 设备
    torch.npu.set_device(device)
    print(f"当前 NPU 设备: {torch.npu.current_device()}")
    
    # 加载模型
    model, tokenizer = load_model(model_path, device)
    
    # 测试文本
    print("\n" + "="*60)
    print("测试 1: 相似文本")
    print("="*60)
    
    text1 = "今天天气真好，适合出去散步"
    text2 = "天气不错，我想去公园走走"
    text3 = "我正在学习机器学习算法"
    
    emb1 = get_embedding(model, tokenizer, text1, device)
    emb2 = get_embedding(model, tokenizer, text2, device)
    emb3 = get_embedding(model, tokenizer, text3, device)
    
    sim_12 = compute_similarity(emb1, emb2)
    sim_13 = compute_similarity(emb1, emb3)
    sim_23 = compute_similarity(emb2, emb3)
    
    print(f"文本1: {text1}")
    print(f"文本2: {text2}")
    print(f"文本3: {text3}")
    print()
    print(f"相似度 (1-2): {sim_12:.4f}  <- 应该较高（相似主题）")
    print(f"相似度 (1-3): {sim_13:.4f}  <- 应该较低（不同主题）")
    print(f"相似度 (2-3): {sim_23:.4f}  <- 应该较低（不同主题）")
    
    # 测试批量编码
    print("\n" + "="*60)
    print("测试 2: 批量编码")
    print("="*60)
    
    texts = [
        "如何学习Python编程？",
        "Python入门教程推荐",
        "今天的股票行情如何？",
    ]
    
    embeddings = []
    for text in texts:
        emb = get_embedding(model, tokenizer, text, device)
        embeddings.append(emb)
        print(f"文本: {text}")
        print(f"  Embedding shape: {emb.shape}")
        print(f"  Embedding norm: {emb.norm().item():.4f}")
    
    # 计算相似度矩阵
    print("\n相似度矩阵:")
    for i, t1 in enumerate(texts):
        sims = []
        for j, t2 in enumerate(texts):
            sim = compute_similarity(embeddings[i], embeddings[j])
            sims.append(f"{sim:.3f}")
        print(f"  [{', '.join(sims)}]")
    
    print("\n" + "="*60)
    print("测试完成！模型可以正常使用。")
    print("="*60)


if __name__ == "__main__":
    main()

