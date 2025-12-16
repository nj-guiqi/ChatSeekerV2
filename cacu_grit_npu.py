import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any
import numpy as np  # 导入 numpy 用于 mean 函数
# import matplotlib.pyplot as plt  # 导入 matplotlib 用于绘图
from tqdm import tqdm
import random

# 绝对导入
from embedding import *
# from model.embeddding_model import DenseRetrievalModel
from model.embedding_model_npu import GritLMRetrievalModel
from evaluate import *


total_recall_ratio = []
path = "/home/nijian/nijian_main/project/ChatSeeker/transformed_results_uncertainty_qwen"

for file in os.listdir(path):
    with open(os.path.join(path, file), "r") as f:
        result = json.load(f)

    recall_ratio = evaluate_recall_ratio(result, reranked=False)
    total_recall_ratio.append(recall_ratio)

print(total_recall_ratio)
print(np.mean(total_recall_ratio))


