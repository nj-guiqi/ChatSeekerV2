import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any
import numpy as np  # 导入 numpy 用于 mean 函数
# import matplotlib.pyplot as plt  # 导入 matplotlib 用于绘图
from tqdm import tqdm

# 绝对导入
from embedding import *
from model.embedding_model_npu import DenseRetrievalModel
from evaluate import *

def generate_collection_name(data_name, collection_suffix=""):
    """
    生成统一的collection名称
    
    Args:
        data_name: 数据名称
        collection_suffix: collection后缀，默认为空
    
    Returns:
        collection_name: 生成的collection名称
    """
    if collection_suffix:
        return f"bge_m3_win_{data_name}_{collection_suffix}"
    else:
        return f"bge_m3_win_{data_name}"

# hierarchical_atten_embedding
def hierarchical_atten_embedding(chunked_data, h_lengh):
    # 遍历chunked_data，滚动计算当前chunk的embedding和前5个chunk的embedding，然后加权将embedding合并
    # for i in range(len(chunked_data)):
    #     # chunked_data[i]["hierarchical_content"] = "[CLS] " +" | ".join([chunked_data[j]["content"] for j in range(max(0, i - h_lengh), i)]) + " | [context] | " + chunked_data[i]["content"]  
    #     chunked_data[i]["hierarchical_content"] = " ".join([chunked_data[j]["content"] for j in range(max(0, i - h_lengh), i)]) + " | [context] | " + chunked_data[i]["content"]  
    chunked_data[0]["hierarchical_content"] = chunked_data[0]["hierarchical_content"]
    return chunked_data


def embedding_data(args, collection_suffix=""):
    """
    处理embedding数据
    
    Args:
        args: 参数对象
        collection_suffix: collection后缀名
    """
    # 集中配置参数
    config = {
        "content_key": "hierarchical_content",
        "chunk_id_key": "chunk_id",
        "vector_dim": 1024,
        "db_index_fields": ["bm25_sparse_vector", "dense_vector"],
        "batch_size": 10,
        "max_length": 512,
        "h_lengh": args.win_size,
        "milvus_host": "localhost",
        "milvus_port": "19530",
        "data_path": args.conv_data_path,
        "model_path": args.model_path,
        # NPU配置
        "device": args.device,
        "npu_device_id": args.npu_device_id,
        "cuda_device_id": args.cuda_device_id
    }

    # model
    model = DenseRetrievalModel(config)
    client = MilvusClientWrapper(config)

    data_base_path = args.conv_data_path
    for path in os.listdir(data_base_path):
        if path.endswith(".json"):
            conv_data_name = os.path.splitext(os.path.basename(path))[0]
            with open(os.path.join(data_base_path, path), "r", encoding="utf-8") as f:
                conv_data = json.load(f)
            
            # 使用统一的collection_name生成函数
            collection_name = generate_collection_name(conv_data_name, collection_suffix)
            
            if client.has_collection(collection_name):            
                print(f"Collection {collection_name} already exists. Skipping...")
                continue
            else:
                try:
                    conv_data = hierarchical_atten_embedding(conv_data, args.win_size)
                    client.create_collection(collection_name, conv_data[0])
                    client.insert_data(conv_data, collection_name, model)
                except Exception as e:
                    print(f"Error creating collection {collection_name}: {e}")
                


def evaulate_qa(args, collection_suffix=""):
    """
    评估QA数据
    
    Args:
        args: 参数对象
        collection_suffix: collection后缀名
    """
    config = {
        "milvus_host": "localhost",
        "milvus_port": "19530",
        "topk": 5,
        "model_path": args.model_path,
        "h_lengh": args.win_size,
        # "model_path":r"C:\Users\鉴\.cache\huggingface\hub\models--BAAI--bge-m3\snapshots\5617a9f61b028005a4858fdac845db406aefb181",
        "max_length": 512,
        "search_field": "dense_vector",
        "search_metric_type": "IP",
        "search_nprobe": 10,
        # "query_prefix": "[CLS] | [context] | "
        "query_prefix": "",
        # NPU配置
        "device": args.device,
        "npu_device_id": args.npu_device_id,
        "cuda_device_id": args.cuda_device_id
    }

    # with open(config["qa_data_path"], "r") as f:
    #     qa_raw_data = json.load(f)
    # with open(config["diaId_content_map_path"], "r") as f:
    #     diaId_content_map = json.load(f)

    model = DenseRetrievalModel(config)
    client = MilvusClientWrapper(config)

    eval_data_base_path = args.qa_data_path
    diaId_content_map_base_path = args.diaId_content_map_path
    total_recall_ratio = []

    eval_data_list = os.listdir(eval_data_base_path)
    eval_data_list.sort()
    map_data_list = os.listdir(diaId_content_map_base_path)
    map_data_list.sort()
    
    os.makedirs(args.results_path, exist_ok=True)
    for i, (eval_data_path, map_data_path) in enumerate(zip(eval_data_list, map_data_list)):
        # 使用统一的collection_name生成函数
        collection_name = generate_collection_name(f"dynamic_conv_data_{i}", collection_suffix)
        
        if os.path.exists(os.path.join(args.results_path, "retri_"+collection_name)):
            with open(os.path.join(args.results_path,"retri_"+collection_name) , "r", encoding="utf-8") as f:
                retr_results = json.loads(f.read())
        else:
            with open(os.path.join(eval_data_base_path, eval_data_path), "r", encoding="utf-8") as f:
                qa_raw_data = json.load(f)
            with open(os.path.join(diaId_content_map_base_path, map_data_path), "r", encoding="utf-8") as f:
                diaId_content_map = json.load(f)

            # 过滤数据，忽略 category 为 2 和 evidence 为空的情况
            qa_data = [
                item for item in qa_raw_data[0]
                if "category" in item and "evidence" in item and "question" in item and "answer" in item
                and item["category"] != 2 and 0 < len(item["evidence"]) < 3
            ]

            
            # loading data
            client.load_data(collection_name=collection_name)

            retr_results = []
            # 添加 tqdm 进度条
            for qa in tqdm(qa_data, desc=f"Processing {collection_name} Pairs", unit="item"):
                query = config["query_prefix"] + qa["question"]
                query_embedding = model.embedding(query)

                res_list = client.search(
                    collection_name=collection_name,
                    query_embedding=query_embedding,
                    output_fields=["content", "dia_id"],
                    search_field=config["search_field"],
                    limit=config["topk"],
                    search_params={"metric_type": config["search_metric_type"], "params": {"nprobe": config["search_nprobe"]}},
                )

                retr_result = {
                    "qa": qa["question"],
                    "answer": qa["answer"],
                    "evidence": qa["evidence"],
                    "category": qa["category"],
                    "evidence_text": [diaId_content_map[dia_id] for dia_id in qa["evidence"] if dia_id in diaId_content_map],
                    "retrieve_text": [item["entity"]["content"] for item in res_list],
                }
                retr_results.append(retr_result)

        with open(os.path.join(args.results_path, "retri_"+collection_name), "w", encoding="utf-8") as f:
            json.dump(retr_results, f, ensure_ascii=False, indent=4)
        # evaluate recall ratio
        recall_ratio = evaluate_recall_ratio(retr_results, reranked=False)
        total_recall_ratio.append(recall_ratio)
        # 统计不同cate的召回率
        cate_recall_ratio = {}
        for item in retr_results:
            cate = item["category"]
            if cate not in cate_recall_ratio:
                cate_recall_ratio[cate] = []
            cate_recall_ratio[cate].append(single_recall_ratio(item["retrieve_text"], item["evidence_text"]))
        # # 打印不同cate的召回率
        # for cate, ratios in cate_recall_ratio.items():
        #     print(f"Category {cate} Recall Ratio: {np.mean(ratios):.4f}")

    return total_recall_ratio, cate_recall_ratio


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--conv_data_path", type=str, default="./dynamic_win/result_fix_win_without_reranker_uncertain_win1", help="chunked data path")
    parser.add_argument("--qa_data_path", type=str, default="./data/eval_data", help="qa data path")
    parser.add_argument("--diaId_content_map_path", type=str, default="./data/diaID_map_data", help="diaId content map path")
    parser.add_argument("--results_path", type=str, default="./result_fix_win_without_reranker_uncertainty_win1_cate", help="results path")
    parser.add_argument("--win_size", type=int, default=0, help="length of hierarchical attention")
    parser.add_argument("--model_path", type=str, default="/home/nijian/models/bge-m3", help="model path")
    parser.add_argument("--collection_suffix", type=str, default="bgem3_fix_win_without_reranker_uncertainty_win1", help="collection name suffix")
    # NPU设备配置参数
    parser.add_argument("--device", type=str, default="npu", choices=["auto", "npu", "cuda", "cpu"], help="device type")
    parser.add_argument("--npu_device_id", type=int, default=4, help="NPU device ID")
    parser.add_argument("--cuda_device_id", type=int, default=4, help="CUDA device ID")
    
    base_args = parser.parse_args()

    
    new_args = argparse.Namespace(**vars(base_args))
    embedding_data(new_args, base_args.collection_suffix)

    results = []
    new_args = argparse.Namespace(**vars(base_args))
    total_recall_ratio, cate_recall_ratio = evaulate_qa(new_args, base_args.collection_suffix)
    # results.append(np.mean(total_recall_ratio))
    # print
    # results.append(total_recall_ratio)
    
    print("Dynamic Win Recall Ratio: ", total_recall_ratio)
    print("Mean Recall Ratio: ", np.mean(total_recall_ratio))  # 修复了拼写错误 
    for cate, ratios in cate_recall_ratio.items():
        print(f"Category {cate} Recall Ratio: {np.mean(ratios):.4f}")