import json
import requests
import os
import sys
from typing import List, Dict, Any, Tuple
import numpy as np
from tqdm import tqdm
from collections import Counter
import re

# 添加模型路径
sys.path.append("../model")  # 根据您的项目结构调整
from reranker_model_npu import RerankerModel

class DynamicWindowProcessor:
    def __init__(self, config: Dict[str, Any]):
        """
        初始化动态窗口处理器
        
        Args:
            config: 配置字典，包含所有必要的路径和参数
        """
        self.config = config
        
        # 初始化Reranker模型
        if config.get("rerank_model"):
            try:
                reranker_config = {
                    'model_path': config["rerank_model"],
                    'max_length': 1024,
                    'device': config.get("device", "npu:0"),  # 添加设备配置
                    'npu_device_id': config.get("npu_device_id", 0)  # 指定NPU设备ID
                }
                self.reranker = RerankerModel(reranker_config)
                print("✓ Reranker模型初始化成功")
            except Exception as e:
                print(f"✗ Reranker模型初始化失败: {e}")
                self.reranker = None
        else:
            self.reranker = None
        
        # 读取prompt模板
        with open(config["prompt_file"], "r", encoding="utf-8") as f:
            self.prompt_template = f.read().strip()
        with open(config["prompt_file_refine"], "r", encoding="utf-8") as f:
            self.prompt_template_refine = f.read().strip()
            
    def _call_vllm_api(self, prompt: str, max_tokens: int = 512, temperature: float = 0.2) -> str:
        """
        调用vLLM API进行推理
        
        Args:
            prompt: 输入的提示词
            max_tokens: 最大生成token数
            temperature: 采样温度
            
        Returns:
            生成的文本响应
        """
        url = "http://localhost:8000/v1/completions"
        payload = {
            "model": "/usr1/project/models/llama3.1-70B",
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        
        try:
            response = requests.post(url, json=payload, headers={"Content-Type": "application/json"})
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["text"].strip()
        except Exception as e:
            print(f"API调用失败: {e}")
            return ""
    
    def dynamic_win_llm(self, dialogue_history: List[str], current_query: str, 
                       vote_times: int = 5, conf_threshold: float = 0.6) -> Tuple[List[int], float]:
        """
        🔥 多次 LLM 推理 + 投票集成，减少不确定性
        
        Args:
            dialogue_history: 对话历史列表
            current_query: 当前查询
            vote_times: 投票次数
            conf_threshold: 置信度阈值
            
        Returns:
            选择的窗口索引列表和置信度
        """
        formatted_history = [f"[{idx}] {turn}" for idx, turn in enumerate(dialogue_history)]
        conv_info = f"<dialogue_history>:{formatted_history}\n<current_query>:{current_query}, please find the index"
        
        # 构建完整的prompt
        full_prompt = f"{self.prompt_template}\n\nUser: {conv_info}\n\nAssistant:"
        
        predictions = []
        for _ in range(vote_times):
            response = self._call_vllm_api(full_prompt, temperature=0.3)  # 稍微增加温度以获得多样性
            try:
                result = self._parse_output(response)
                predictions.append(tuple(result))  # 使用元组以便于计数
            except Exception as e:
                print(f"解析LLM响应失败: {e}")
                continue
        
        if not predictions:
            return [-1], 0.0  # 全部失败时返回
        
        # 投票统计
        counts = Counter(predictions)
        best_win, freq = counts.most_common(1)[0]
        confidence = freq / vote_times
        
        # 判断置信度
        if confidence < conf_threshold:
            print(f"⚠️ 低置信度 ({confidence:.2f})，回退固定窗口")
            return [-1], confidence

        print(f"✅ 高置信度 ({confidence:.2f})，选择窗口: {best_win}")
        
        return list(best_win), confidence
    
    def filter_win_rerank(self, query: str, selected_win_content: List[str], threshold: float = 0.03) -> List[str]:
        """
        使用NPU Reranker过滤窗口内容
        
        Args:
            query: 查询文本
            selected_win_content: 选择的窗口内容列表
            threshold: 分数阈值
            
        Returns:
            过滤后的窗口内容列表
        """
        if not selected_win_content or self.reranker is None:
            return selected_win_content

        if len(selected_win_content) <= 5:
            return selected_win_content
        
        print(f"Rerank: 选择 {len(selected_win_content)} 个窗口内容进行过滤")
        try:
            # 构建查询-段落对
            pairs = [(query, dialog) for dialog in selected_win_content]
            
            # 计算分数
            scores = self.reranker.compute_score(pairs, normalize=True)
            
            # 过滤低分内容
            filtered_content = []
            for dialog, score in zip(selected_win_content, scores):
                if score > threshold:
                    filtered_content.append(dialog)
            
            print(f"Rerank: {len(selected_win_content)} -> {len(filtered_content)} (threshold: {threshold})")
            return filtered_content
            
        except Exception as e:
            print(f"✗ Rerank过滤失败: {e}")
            return selected_win_content
    
    def refine_select_win(self, current_query: str, selected_win_content: List[str]) -> List[str]:
        """
        使用LLM refine选择的窗口内容
        
        Args:
            current_query: 当前查询
            selected_win_content: 选择的窗口内容列表
            
        Returns:
            精炼后的窗口内容列表
        """
        if not selected_win_content:
            return [-1]
            
        try:
            # 尝试处理嵌套列表
            processed_content = []
            for item in selected_win_content:
                if isinstance(item, list):
                    processed_content.append("\n".join(item))
                else:
                    processed_content.append(str(item))
            selected_win_content = processed_content
        except:
            selected_win_content = [str(item) for item in selected_win_content]
        
        conv_info = f"<dialogue_history>:{selected_win_content}\n<current_query>:{current_query},please give the instructions"
        
        # 构建完整的prompt
        full_prompt = f"{self.prompt_template_refine}\n\nUser: {conv_info}\n\nAssistant:"
        
        for retry_count in range(5):
            try:
                response = self._call_vllm_api(full_prompt)
                result = eval(response)
                return result
            except Exception as e:
                print(f"Error: {e}")
                print(f"Error: Failed to parse response. Retry {retry_count+1}/3")
        
        print("Max retries exceeded.")
        return [-1]
    
    def hierarchical_atten_embedding(self, chunks_list: List[Dict[str, Any]], 
                                   output_path: str, start_idx: int = 0, 
                                   processed_data: List[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        分层注意力嵌入处理核心函数
        
        Args:
            chunks_list: 数据块列表
            output_path: 输出路径
            start_idx: 开始索引
            processed_data: 已处理的数据
            
        Returns:
            处理后的数据块列表
        """
        if processed_data is None:
            processed_data = []
            
        for i in tqdm(range(start_idx, len(chunks_list)), desc="Processing chunks", unit="chunk"):
            # 获取对话历史
            dialogue_history_list = [chunks_list[j]["content"] for j in range(max(0, i - self.config["max_win"]), i)]
            current_query = chunks_list[i]["content"]
            
            # 使用LLM选择窗口（多次推理投票）
            # win_index, confidence = self.dynamic_win_llm(dialogue_history_list, current_query)
            win_index, confidence = [len(dialogue_history_list)-1 if len(dialogue_history_list) >= 1 else -1], 1.0  # 模拟返回

            if win_index[0] == -1 or len(win_index) == 0:
                h_length = 0
                selected_win_content = [""]
            else:
                selected_win_index = win_index[0]
                h_length = len(dialogue_history_list) - selected_win_index
                selected_win_content = [chunks_list[j]["content"] for j in range(max(0, i - h_length), i)]
                
                # 使用reranker过滤
                # selected_win_content = self.filter_win_rerank(current_query, selected_win_content)
                
                # 使用LLM refine
                selected_win_content = self.refine_select_win(current_query, selected_win_content)
            
            # 构建分层内容
            if selected_win_content and selected_win_content[0] != -1:
                chunks_list[i]["hierarchical_content"] = "\n".join(selected_win_content) + " | [context] | " + chunks_list[i]["content"]
            else:
                chunks_list[i]["hierarchical_content"] = chunks_list[i]["content"]
            
            chunks_list[i]["h_length"] = h_length
            chunks_list[i]["confidence"] = confidence  # 保存置信度信息
            
            # 定期保存已处理的数据
            if i % 10 == 0:
                with open(output_path, "w", encoding="utf-8") as f:
                    result_data = processed_data + chunks_list[start_idx:i + 1]
                    json.dump(result_data, f, ensure_ascii=True, indent=4)
        
        return chunks_list
    
    def _parse_output(self, response: str) -> List[int]:
        """
        安全解析LLM输出，将各种格式的字符串转换为包含单个整数的列表
        
        Args:
            response: LLM返回的字符串，可能的格式：
                    "[1]", "1", "[1", "1]", "[1,2]", "1,2", "[-1]" 等
        
        Returns:
            包含单个整数的列表，如 [1] 或 [-1]（解析失败时）
        """
        if not response or not isinstance(response, str):
            return [-1]
        
        # 清理字符串：去除空格、换行符等
        cleaned = re.sub(r'\s+', '', response.strip())
        
        # 使用正则表达式提取所有整数（包括负数）
        numbers = re.findall(r'-?\d+', cleaned)
        
        if not numbers:
            # 如果没有找到任何数字，返回 [-1]
            return [-1]
        
        try:
            # 转换为整数并取第一个
            first_number = int(numbers[0])
            return [first_number]
        except (ValueError, IndexError):
            # 转换失败，返回 [-1]
            return [-1]
    
    def process_files(self):
        """
        处理所有文件的主函数
        """
        os.makedirs(self.config["output_dir"], exist_ok=True)
        for file in os.listdir(self.config["data_dir"]):
            if file.endswith(".json"):
                data_path = os.path.join(self.config["data_dir"], file)
                output_data_path = os.path.join(self.config["output_dir"], "dynamic_" + file)
                
                # 断点续存：检查是否已有部分处理数据
                if os.path.exists(output_data_path):
                    with open(output_data_path, "r", encoding="utf-8") as f:
                        try:
                            processed_data = json.load(f)
                            last_processed_idx = len(processed_data)
                        except json.JSONDecodeError:
                            processed_data = []
                            last_processed_idx = 0
                else:
                    processed_data = []
                    last_processed_idx = 0
                
                with open(data_path, "r", encoding="utf-8") as f:
                    chunks_list = json.load(f)
                
                print(f"🔄 断点续存：从索引 {last_processed_idx} 继续处理...")
                hia_data = self.hierarchical_atten_embedding(chunks_list, output_data_path, 
                                                           start_idx=last_processed_idx, 
                                                           processed_data=processed_data)
                
                result_data = processed_data + hia_data[last_processed_idx:]
                
                # 处理完成后最终保存
                with open(output_data_path, "w", encoding="utf-8") as f:
                    json.dump(result_data, f, ensure_ascii=True, indent=4)
                
                print("✅ 处理完成，数据已保存！")
    
    
    
if __name__ == "__main__":
    config = {
        "data_dir": "./data",
        "output_dir": "./result_fix_win_without_reranker_uncertain_win1",
        "prompt_file": "./data/prompt.txt",
        "prompt_file_refine": "./data/prompt_2.txt",
        "rerank_model": r"/home/nijian/models/bge-reranker-v2-m3",  # Reranker模型路径
        "rerank_device": "npu:4",  # 添加设备配置
        "device": "npu",  # 支持的设备类型
        "npu_device_id": 4,  # 指定NPU设备ID
        "max_win": 15
    }
    
    processor = DynamicWindowProcessor(config)
    processor.process_files()