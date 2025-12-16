import sys
import os
import json
import openai
import threading
import argparse
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import time
import random

try:
    from tqdm import tqdm
except ImportError:
    print("Warning: tqdm not installed, using simple progress display")
    tqdm = None

sys.path.append("/home/nijian/share_nijian/nijian/projects/locomo")


class ConvDataGen:
    def __init__(self, config: Dict) -> None:
        # 输入输出路径
        self.raw_conv_path = config.get("raw_data_path", "")
        self.output_path = config.get("output_path", "output.jsonl")
        
        # 断点续存相关路径
        self.checkpoint_path = self.output_path + ".checkpoint"
        self.failed_path = self.output_path + ".failed"
        
        # API 配置
        self.base_url = config.get("api_base_url", "")
        self.api_key = config.get("api_key", "")
        self.model_name = config.get("model_name", "gpt-4o")
        
        # Prompt 模板
        self.prompt_template_refine = self._load_prompt(config.get("prompt_template_refine_path", ""))
        self.prompt_template_query_gen = self._load_prompt(config.get("prompt_template_query_gen_path", ""))
        self.prompt_template_conv_gen = self._load_prompt(config.get("prompt_template_conv_gen_path", ""))
        
        # OpenAI 客户端
        self.client = openai.OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
        
        # 多线程配置
        self.max_workers = config.get("max_workers", 4)
        self.lock = threading.Lock()
        
        # 增量存储 - 已处理的对话ID
        self.processed_ids = set()
        self.failed_ids = set()
        self._load_checkpoint()
        
        # 统计信息
        self.stats = {
            "total": 0,
            "success": 0,
            "failed": 0,
            "skipped": 0
        }
        
    def _load_prompt(self, path: str) -> str:
        """加载 prompt 模板"""
        if not path or not os.path.exists(path):
            print(f"Warning: Prompt file not found: {path}")
            return ""
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def _load_checkpoint(self) -> None:
        """加载断点信息，支持增量处理"""
        # 加载已成功处理的 ID
        if os.path.exists(self.output_path):
            try:
                with open(self.output_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            data = json.loads(line.strip())
                            if "dia_id" in data:
                                self.processed_ids.add(data["dia_id"])
                print(f"✓ 已加载 {len(self.processed_ids)} 个已完成的对话ID")
            except Exception as e:
                print(f"Warning: Failed to load processed IDs: {e}")
        
        # 加载失败的 ID（可选择重试）
        if os.path.exists(self.failed_path):
            try:
                with open(self.failed_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            self.failed_ids.add(line.strip())
                print(f"✓ 已加载 {len(self.failed_ids)} 个失败的对话ID")
            except Exception as e:
                print(f"Warning: Failed to load failed IDs: {e}")
    
    def _save_checkpoint(self) -> None:
        """保存断点信息"""
        # 保存失败的 ID
        with self.lock:
            if self.failed_ids:
                with open(self.failed_path, 'w', encoding='utf-8') as f:
                    for dia_id in self.failed_ids:
                        f.write(dia_id + '\n')
        
    def _call_api(self, messages: List[Dict], max_retries: int = 3) -> Optional[str]:
        """
        使用 openai sdk 返回 content
        """
        for retry in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=0.7,
                    max_completion_tokens=4096
                )
                return response.choices[0].message.content
            except openai.RateLimitError as e:
                wait_time = (2 ** retry) + random.uniform(0, 1)
                print(f"Rate limit hit, waiting {wait_time:.2f}s before retry {retry+1}/{max_retries}")
                time.sleep(wait_time)
            except openai.APIError as e:
                print(f"API error: {e}. Retry {retry+1}/{max_retries}")
                time.sleep(1)
            except Exception as e:
                print(f"Unexpected error in _call_api: {e}. Retry {retry+1}/{max_retries}")
                time.sleep(1)
        return None
        
    def _gen_context(self, current_query: str, selected_win_content: List[str]) -> List[str]:
        """
        生成 context/instruction
        
        Args:
            current_query: 当前查询
            selected_win_content: 选择的窗口内容列表
            
        Returns:
            ["Instruction 1:...", "Instruction 2:..."] 或 [-1]
        """
        if not selected_win_content:
            return [-1]
            
        try:
            # 处理嵌套列表
            processed_content = []
            for item in selected_win_content:
                if isinstance(item, list):
                    processed_content.append("\n".join(item))
                else:
                    processed_content.append(str(item))
            selected_win_content = processed_content
        except:
            selected_win_content = [str(item) for item in selected_win_content]
        
        dialogue_history = "\n".join(selected_win_content)
        conv_info = f"<dialogue_history>\n{dialogue_history}\n\n<current_query>\n{current_query}"
        
        messages = [
            {"role": "system", "content": self.prompt_template_refine},
            {"role": "user", "content": conv_info}
        ]
        
        for retry_count in range(3):
            try:
                response = self._call_api(messages)
                if response is None:
                    continue
                # 清理响应内容
                response = response.strip()
                if response.startswith("```"):
                    response = response.split("```")[1]
                    if response.startswith("json"):
                        response = response[4:]
                result = eval(response)
                if isinstance(result, list):
                    return result
            except Exception as e:
                pass  # 静默重试
        
        return [-1]
    
    def _gen_query_answer(self, current_query: str, selected_win_content: List[str]) -> Optional[Dict]:
        """
        生成 query 和 answer
        """
        dialogue_history = "\n".join(selected_win_content)
        conv_info = f"<dialogue_history>\n{dialogue_history}\n\n<current_query>\n{current_query}"
        
        messages = [
            {"role": "system", "content": self.prompt_template_query_gen},
            {"role": "user", "content": conv_info}
        ]
        
        for retry_count in range(3):
            try:
                response = self._call_api(messages)
                if response is None:
                    continue
                response = response.strip()
                if response.startswith("```"):
                    response = response.split("```")[1]
                    if response.startswith("json"):
                        response = response[4:]
                result = eval(response)
                if isinstance(result, dict) and "query" in result and "answer" in result:
                    return result
            except Exception as e:
                pass  # 静默重试
        
        return None
    
    def _gen_conv(self, query: str, answer: str, role_a: str, role_b: str) -> Optional[Dict]:
        """
        基于 query/answer 生成多轮对话
        """
        user_content = f"query:{query}\nanswer:{answer}\n\nRoleA:{role_a} RoleB:{role_b}"
        
        messages = [
            {"role": "system", "content": self.prompt_template_conv_gen},
            {"role": "user", "content": user_content}
        ]
        
        for retry_count in range(3):
            try:
                response = self._call_api(messages)
                if response is None:
                    continue
                response = response.strip()
                if response.startswith("```"):
                    response = response.split("```")[1]
                    if response.startswith("json"):
                        response = response[4:]
                result = eval(response)
                if isinstance(result, dict) and "dialogue" in result:
                    return result
            except Exception as e:
                pass  # 静默重试
        
        return None

    def conv2context(self, conv: List[str]) -> List[str]:
        """
        将对话转换为 context
        """
        if len(conv) < 2:
            return [-1]
            
        current_query = conv[-1]
        selected_win_content = conv[:-1]
        
        instructions = self._gen_context(current_query, selected_win_content)
        return instructions
    
    def conv_context_pair(self, conv: List[Dict], dia_id: str = "") -> Optional[Dict]:
        """
        生成 [对话, 语境] 对
        
        Args:
            conv: 对话列表，每项包含 speaker, text/clean_text 等
            dia_id: 对话标识符
            
        Returns:
            {"query": ..., "pos": ..., "dia_id": ...} 或 None
        """
        if len(conv) < 2:
            return None
        
        # 提取说话者名称
        speakers = list(set([item.get("speaker", "") for item in conv]))
        if len(speakers) >= 2:
            role_a, role_b = speakers[0], speakers[1]
        else:
            role_a, role_b = "A", "B"
        
        # 构建对话历史字符串
        conv_strs = []
        for item in conv:
            speaker = item.get("speaker", "Unknown")
            text = item.get("clean_text", item.get("text", ""))
            conv_strs.append(f"{speaker} said: {text}")
        
        current_query = conv_strs[-1]
        selected_win_content = conv_strs[:-1]
        
        # 生成 context/instructions
        instructions = self._gen_context(current_query, selected_win_content)
        if instructions == [-1] or not instructions:
            return None
        
        # 生成 query/answer
        qa_result = self._gen_query_answer(current_query, selected_win_content)
        if qa_result is None:
            return None
        
        # 基于 query/answer 生成新对话
        new_convs = self._gen_conv(qa_result["query"], qa_result["answer"], role_a, role_b)
        if new_convs is None or "dialogue" not in new_convs:
            return None
        
        # 构建 query 字段
        try:
            query_parts = []
            for item in new_convs["dialogue"]:
                speaker = item.get("speaker", "")
                content = item.get("content", "")
                query_parts.append(f"{speaker}:{content}")
            query_str = " ".join(query_parts)
        except Exception as e:
            return None
        
        # 构建 pos 字段: instructions | [context] | current_query
        instructions_str = "\n".join([str(inst) for inst in instructions if inst != -1])
        pos_str = f"{instructions_str} | [context] | {current_query}"
        
        # 构建返回的 pair
        pair = {
            "query": query_str,
            "pos": pos_str,
            "dia_id": dia_id,
            "original_conv": conv_strs,
            "generated_qa": qa_result,
            "instructions": instructions
        }
        
        return pair
    
    def _process_single_task(self, task: Dict) -> Optional[Dict]:
        """
        处理单个任务
        """
        session_name = task["session_name"]
        session_data = task["session_data"]
        window_size = task["window_size"]
        dia_id = task["dia_id"]
        
        conv_window = session_data[:window_size]
        
        try:
            pair = self.conv_context_pair(conv_window, dia_id)
            return pair
        except Exception as e:
            return None
    
    def _save_result(self, result: Dict) -> None:
        """
        线程安全的增量保存结果
        """
        with self.lock:
            try:
                with open(self.output_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(result, ensure_ascii=False) + '\n')
                self.processed_ids.add(result.get("dia_id", ""))
                self.stats["success"] += 1
            except Exception as e:
                print(f"Error saving result: {e}")
    
    def _record_failed(self, dia_id: str) -> None:
        """
        记录失败的任务
        """
        with self.lock:
            self.failed_ids.add(dia_id)
            self.stats["failed"] += 1
    
    def run(self) -> None:
        """
        主运行函数：读取数据、多线程合成、增量存储、进度条显示
        """
        # 读取原始对话数据
        print(f"\n📂 Loading data from {self.raw_conv_path}")
        try:
            with open(self.raw_conv_path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
        except Exception as e:
            print(f"Error loading raw data: {e}")
            return
        
        # 收集所有待处理任务
        tasks = []
        min_window = 5  # 最小窗口大小
        
        for key, value in raw_data.items():
            if key.startswith("session") and isinstance(value, list) and len(value) > 0:
                for i in range(min_window, len(value) + 1):
                    dia_id = f"{key}:{i}"
                    
                    # 跳过已处理的对话
                    if dia_id in self.processed_ids:
                        self.stats["skipped"] += 1
                        continue
                    
                    tasks.append({
                        "session_name": key,
                        "session_data": value,
                        "window_size": i,
                        "dia_id": dia_id
                    })
        
        self.stats["total"] = len(tasks) + self.stats["skipped"]
        
        print(f"📊 任务统计:")
        print(f"   总任务数: {self.stats['total']}")
        print(f"   已完成(跳过): {self.stats['skipped']}")
        print(f"   待处理: {len(tasks)}")
        print()
        
        if len(tasks) == 0:
            print("✅ 所有任务已完成，无需处理")
            return
        
        # 使用进度条进行多线程处理
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_task = {
                executor.submit(self._process_single_task, task): task
                for task in tasks
            }
            
            # 根据是否有 tqdm 选择不同的进度显示方式
            if tqdm:
                pbar = tqdm(
                    as_completed(future_to_task),
                    total=len(tasks),
                    desc="🔄 生成中",
                    unit="pair",
                    ncols=100,
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
                )
                futures_iter = pbar
            else:
                futures_iter = as_completed(future_to_task)
                processed = 0
            
            for future in futures_iter:
                task = future_to_task[future]
                dia_id = task["dia_id"]
                
                try:
                    result = future.result()
                    if result is not None:
                        self._save_result(result)
                    else:
                        self._record_failed(dia_id)
                except Exception as e:
                    self._record_failed(dia_id)
                
                # 如果没有 tqdm，手动显示进度
                if not tqdm:
                    processed += 1
                    if processed % 10 == 0 or processed == len(tasks):
                        print(f"进度: {processed}/{len(tasks)} ({100*processed/len(tasks):.1f}%)")
            
            if tqdm:
                pbar.close()
        
        # 保存断点信息
        self._save_checkpoint()
        
        # 打印最终统计
        print("\n" + "=" * 50)
        print("📈 生成完成!")
        print(f"   ✅ 成功: {self.stats['success']}")
        print(f"   ❌ 失败: {self.stats['failed']}")
        print(f"   ⏭️  跳过: {self.stats['skipped']}")
        print(f"   📁 输出: {self.output_path}")
        if self.failed_ids:
            print(f"   📝 失败记录: {self.failed_path}")
        print("=" * 50)


def load_config_from_env() -> Dict:
    """
    从环境变量加载配置
    """
    config = {
        "raw_data_path": os.getenv("raw_data_path", ""),
        "api_key": os.getenv("api", ""),
        "api_base_url": os.getenv("API_BASE_URL", ""),
        "model_name": os.getenv("MODEL_name", "gpt-4o"),
        "prompt_template_refine_path": os.getenv("prompt_template_refine_path", ""),
        "prompt_template_query_gen_path": os.getenv("prompt_template_query_gen_path", ""),
        "prompt_template_conv_gen_path": os.getenv("prompt_template_conv_gen_path", ""),
        "output_path": os.getenv("output_path", "output.jsonl"),
        "max_workers": int(os.getenv("max_workers", "4"))
    }
    return config


def parse_args():
    parser = argparse.ArgumentParser(description="对话-语境数据合成工具")
    parser.add_argument("--raw-data-path", type=str, help="原始对话数据路径")
    parser.add_argument("--output-path", type=str, default=None, help="输出文件路径")
    parser.add_argument("--max-workers", type=int, default=4, help="最大线程数")
    parser.add_argument("--env-file", type=str, default="data_gen.env", help="环境变量文件")
    return parser.parse_args()


def load_env_file(env_file: str) -> None:
    """
    加载环境变量文件
    """
    if os.path.exists(env_file):
        with open(env_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    # 处理 export VAR=value 格式
                    if line.startswith('export '):
                        line = line[7:]
                    key, value = line.split('=', 1)
                    os.environ[key.strip()] = value.strip()
        print(f"Loaded environment from {env_file}")


if __name__ == "__main__":
    args = parse_args()
    
    # 加载环境变量文件
    env_file = args.env_file
    if not os.path.isabs(env_file):
        env_file = os.path.join(os.path.dirname(__file__), env_file)
    load_env_file(env_file)
    
    # 从环境变量加载配置
    config = load_config_from_env()
    
    # 命令行参数覆盖环境变量
    if args.raw_data_path:
        config["raw_data_path"] = args.raw_data_path
    if args.output_path:
        config["output_path"] = args.output_path
    if args.max_workers:
        config["max_workers"] = args.max_workers
    
    # 验证必要配置
    if not config["raw_data_path"]:
        print("Error: raw_data_path is required")
        sys.exit(1)
    if not config["api_key"]:
        print("Error: API key is required")
        sys.exit(1)
    
    print("=" * 50)
    print("⚙️  Configuration:")
    print(f"   Input: {config['raw_data_path']}")
    print(f"   Output: {config['output_path']}")
    print(f"   Model: {config['model_name']}")
    print(f"   Workers: {config['max_workers']}")
    print("=" * 50)
    
    # 运行数据生成
    generator = ConvDataGen(config)
    generator.run()
