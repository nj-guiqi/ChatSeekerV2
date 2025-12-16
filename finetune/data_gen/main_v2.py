# 采用事件图获得conv2conv
import openai
from typing import List, Dict, Optional, Tuple
import json
import os
import time
import random
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from tqdm import tqdm
except ImportError:
    print("Warning: tqdm not installed, using simple progress display")
    tqdm = None


class ConvDataGen:
    def __init__(self, config):
        self.raw_conv_path = config.get("raw_data_path", "")
        self.output_path = config.get("output_path", "output_v2.jsonl")
        
        # 断点续存相关路径
        self.failed_path = self.output_path + ".failed"
        
        # API 配置
        self.base_url = config.get("api_base_url", "")
        self.api_key = config.get("api_key", "")
        self.model_name = config.get("model_name", "gpt-4o")
        
        # Prompt 模板
        self.prompt_template_refine = self._load_prompt(config.get("prompt_template_refine_path", ""))

        # OpenAI 客户端
        self.client = openai.OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
        
        # 多线程配置
        self.max_workers = config.get("max_workers", 4)
        self.lock = threading.Lock()
        
        # 断点续存 - 已处理的任务ID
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
    
    def _get_task_id(self, session_key: str, upstream_event_id: str) -> str:
        """生成任务的唯一标识"""
        return f"{session_key}|{upstream_event_id}"
    
    def _load_checkpoint(self) -> None:
        """加载断点信息，支持增量处理"""
        # 从已有输出文件中加载已成功处理的任务 ID
        if os.path.exists(self.output_path):
            try:
                with open(self.output_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            try:
                                data = json.loads(line.strip())
                                # 使用 current_session 和 upstream_event_id 作为唯一标识
                                session_key = data.get("current_session", "")
                                upstream_event_id = data.get("upstream_event_id", "")
                                if session_key and upstream_event_id:
                                    task_id = self._get_task_id(session_key, upstream_event_id)
                                    self.processed_ids.add(task_id)
                            except json.JSONDecodeError:
                                continue
                if self.processed_ids:
                    print(f"✓ 已加载 {len(self.processed_ids)} 个已完成的任务")
            except Exception as e:
                print(f"Warning: Failed to load processed IDs: {e}")
        
        # 加载失败的任务 ID（可选择重试）
        if os.path.exists(self.failed_path):
            try:
                with open(self.failed_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            self.failed_ids.add(line.strip())
                if self.failed_ids:
                    print(f"✓ 已加载 {len(self.failed_ids)} 个失败的任务")
            except Exception as e:
                print(f"Warning: Failed to load failed IDs: {e}")
    
    def _save_checkpoint(self) -> None:
        """保存失败任务的断点信息"""
        if self.failed_ids:
            try:
                with open(self.failed_path, 'w', encoding='utf-8') as f:
                    for task_id in self.failed_ids:
                        f.write(task_id + '\n')
            except Exception as e:
                print(f"Warning: Failed to save checkpoint: {e}")
        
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

    def conv_context_pair(self, conv_new: List[Dict], conv_old: List[Dict]) -> Optional[Dict]:
        """
        生成 [对话, 语境] 对
        
        Args:
            conv_new: 当前对话 session，每项包含 speaker, text/clean_text 等
            conv_old: 上游事件对应的历史对话 session
            
        Returns:
            {"query": ..., "pos": ..., "dia_id": ...} 或 None
        """
        if len(conv_new) < 2 or len(conv_old) < 2:
            return None
        
        # 构建历史对话字符串（用于生成 context）
        conv_old_strs = []
        for item in conv_old:
            speaker = item.get("speaker", "Unknown")
            text = item.get("clean_text", item.get("text", ""))
            conv_old_strs.append(f"{speaker} said: {text}")
        
        current_query = conv_old_strs[-1]
        selected_win_content = conv_old_strs[:-1]
        
        # 生成 context/instructions
        instructions = self._gen_context(current_query, selected_win_content)
        if instructions == [-1] or not instructions:
            return None
        
        # 构建 query 字段: 当前 session 对话内容
        query_str = " ".join([
            item["speaker"] + ":" + item.get("clean_text", item.get("text", "")) 
            for item in conv_new
        ])

        # 构建 pos 字段: instructions | [context] | 历史对话
        instructions_str = "\n".join([str(inst) for inst in instructions if inst != -1])
        conv_old_str = current_query
        # conv_old_str = " ".join([
        #     item["speaker"] + ":" + item.get("clean_text", item.get("text", "")) 
        #     for item in conv_old
        # ])
        
        pos_str = f"{instructions_str} | [context] | {conv_old_str}"
        
        # dia_id: 使用当前对话的最后一条 dia_id
        dia_id = conv_new[-1].get("dia_id", "")
        
        # 构建返回的 pair
        pair = {
            "query": query_str,
            "pos": pos_str,
            "dia_id": dia_id,
            "original_conv_new": [item.get("clean_text", item.get("text", "")) for item in conv_new],
            "original_conv_old": conv_old_strs,
            "instructions": instructions
        }
        
        return pair
    
    def _build_event_to_session_map(self, agent_data: Dict) -> Dict[str, str]:
        """
        构建 event_id -> session_key 的映射
        
        Args:
            agent_data: agent json 数据
            
        Returns:
            {event_id: session_key} 例如 {"E1": "session_1", "E5": "session_2"}
        """
        event2session = {}
        
        # 遍历所有 events_session_{i}
        for key in agent_data.keys():
            if key.startswith("events_session_"):
                # 提取 session 编号
                session_num = key.replace("events_session_", "")
                session_key = f"session_{session_num}"
                
                # 该 session 的事件列表
                events = agent_data[key]
                for event in events:
                    event_id = event.get("id", "")
                    if event_id:
                        event2session[event_id] = session_key
        
        return event2session
    
    def _save_result(self, result: Dict) -> None:
        """
        线程安全的增量保存结果
        """
        with self.lock:
            try:
                with open(self.output_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(result, ensure_ascii=False) + '\n')
                task_id = self._get_task_id(result.get("current_session", ""), result.get("upstream_event_id", ""))
                self.processed_ids.add(task_id)
                self.stats["success"] += 1
            except Exception as e:
                print(f"Error saving result: {e}")
    
    def _record_failed(self, task_id: str) -> None:
        """
        记录失败的任务
        """
        with self.lock:
            self.failed_ids.add(task_id)
            self.stats["failed"] += 1
    
    def _process_single_task(self, task: Dict) -> Optional[Dict]:
        """
        处理单个任务（供多线程调用）
        """
        session_key = task["session_key"]
        upstream_session_key = task["upstream_session_key"]
        upstream_event_id = task["upstream_event_id"]
        conv_new = task["conv_new"]
        conv_old = task["conv_old"]
        
        try:
            pair = self.conv_context_pair(conv_new, conv_old)
            if pair:
                # 添加额外信息
                pair["current_session"] = session_key
                pair["upstream_session"] = upstream_session_key
                pair["upstream_event_id"] = upstream_event_id
                return pair
        except Exception as e:
            pass
        
        return None
    
    def _collect_tasks(self, agent_a_data: Dict, agent_b_data: Dict, event2session: Dict) -> Tuple[List[Dict], int]:
        """
        预先收集所有待处理的任务
        
        Returns:
            (tasks_list, no_upstream_count)
        """
        tasks = []
        no_upstream = 0
        
        # 收集所有 session 的编号
        session_nums = set()
        for key in agent_a_data.keys():
            if key.startswith("session_") and not key.endswith("_facts") and not key.endswith("_summary") and not key.endswith("_date_time"):
                parts = key.split("_")
                if len(parts) == 2 and parts[1].isdigit():
                    session_nums.add(int(parts[1]))
        
        session_nums = sorted(session_nums)
        
        # 遍历每个 session 收集任务
        for session_num in session_nums:
            session_key = f"session_{session_num}"
            events_key = f"events_session_{session_num}"
            
            conv_new = agent_a_data.get(session_key, [])
            if not conv_new:
                continue
            
            session_events = agent_a_data.get(events_key, [])
            if not session_events:
                continue
            
            # 收集所有上游事件 ID
            upstream_event_ids = set()
            for event in session_events:
                caused_by = event.get("caused_by", [])
                for upstream_id in caused_by:
                    upstream_event_ids.add(upstream_id)
            
            if not upstream_event_ids:
                no_upstream += 1
                continue
            
            # 为每个上游事件创建任务
            for upstream_event_id in upstream_event_ids:
                upstream_session_key = event2session.get(upstream_event_id)
                if not upstream_session_key or upstream_session_key == session_key:
                    continue
                
                # 获取上游 session 对话
                conv_old = agent_a_data.get(upstream_session_key, [])
                if not conv_old:
                    conv_old = agent_b_data.get(upstream_session_key, [])
                
                if conv_old:
                    tasks.append({
                        "session_key": session_key,
                        "upstream_session_key": upstream_session_key,
                        "upstream_event_id": upstream_event_id,
                        "conv_new": conv_new,
                        "conv_old": conv_old
                    })
        
        return tasks, no_upstream, session_nums
    
    def run(self):
        """
        主运行函数
        
        逻辑：
        1. 读取 agent_a.json 和 agent_b.json
        2. 构建 event_id -> session 的映射
        3. 对于每个 session，找到其 events_session 中事件的 caused_by 上游事件
        4. 用上游事件对应的 session 对话生成 context;对话
        5. 构建 (当前对话, context;上游对话) 对
        """
        print(f"\n📂 Loading data from {self.raw_conv_path}")
        
        # 读取 agent_a.json 和 agent_b.json
        agent_a_path = os.path.join(self.raw_conv_path, "agent_a.json")
        agent_b_path = os.path.join(self.raw_conv_path, "agent_b.json")
        
        try:
            with open(agent_a_path, 'r', encoding='utf-8') as f:
                agent_a_data = json.load(f)
            with open(agent_b_path, 'r', encoding='utf-8') as f:
                agent_b_data = json.load(f)
        except Exception as e:
            print(f"Error loading data: {e}")
            return
        
        # 构建 event_id -> session 映射（两个 agent 合并）
        event2session_a = self._build_event_to_session_map(agent_a_data)
        event2session_b = self._build_event_to_session_map(agent_b_data)
        
        # 合并两个映射（优先用 a，如果 a 没有则用 b）
        event2session = {**event2session_b, **event2session_a}
        
        print(f"✓ Built event to session mapping: {len(event2session)} events")
        
        # 预先收集所有任务
        tasks, no_upstream, session_nums = self._collect_tasks(agent_a_data, agent_b_data, event2session)
        
        print(f"✓ Found {len(session_nums)} sessions: {list(session_nums)}")
        print(f"✓ Total tasks collected: {len(tasks)}")
        print(f"✓ Sessions without upstream events: {no_upstream}")
        
        # 过滤已处理的任务
        pending_tasks = []
        skipped_count = 0
        for task in tasks:
            task_id = self._get_task_id(task["session_key"], task["upstream_event_id"])
            if task_id in self.processed_ids:
                skipped_count += 1
            else:
                task["task_id"] = task_id  # 添加 task_id 到任务中
                pending_tasks.append(task)
        
        print(f"✓ Tasks to process: {len(pending_tasks)} (skipped {skipped_count} already done)")
        print(f"✓ Max workers: {self.max_workers}")
        print()
        
        if len(pending_tasks) == 0:
            print("✅ 所有任务已完成，无需处理")
            return
        
        # 初始化统计
        self.stats = {
            "total": len(tasks),
            "pending": len(pending_tasks),
            "success": 0,
            "failed": 0,
            "skipped": skipped_count,
            "no_upstream": no_upstream
        }
        
        # 使用多线程处理任务
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # 提交所有任务
            future_to_task = {
                executor.submit(self._process_single_task, task): task
                for task in pending_tasks
            }
            
            # 根据是否有 tqdm 选择不同的进度显示方式
            if tqdm:
                pbar = tqdm(
                    as_completed(future_to_task),
                    total=len(pending_tasks),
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
                task_id = task["task_id"]
                
                try:
                    result = future.result()
                    if result is not None:
                        self._save_result(result)
                    else:
                        self._record_failed(task_id)
                except Exception as e:
                    self._record_failed(task_id)
                
                # 如果没有 tqdm，手动显示进度
                if not tqdm:
                    processed += 1
                    if processed % 10 == 0 or processed == len(pending_tasks):
                        print(f"进度: {processed}/{len(pending_tasks)} ({100*processed/len(pending_tasks):.1f}%) | 成功: {self.stats['success']} | 失败: {self.stats['failed']}")
            
            if tqdm:
                pbar.close()
        
        # 保存失败任务的断点信息
        self._save_checkpoint()
        
        # 打印统计
        print("\n" + "=" * 50)
        print("📈 生成完成!")
        print(f"   总任务数: {self.stats['total']}")
        print(f"   ⏭️ 跳过(已完成): {self.stats['skipped']}")
        print(f"   ✅ 本次成功: {self.stats['success']}")
        print(f"   ❌ 本次失败: {self.stats['failed']}")
        print(f"   ⏭️ 无上游事件的 session: {self.stats['no_upstream']}")
        print(f"   📁 输出: {self.output_path}")
        if self.failed_ids:
            print(f"   📝 失败记录: {self.failed_path}")
        print("=" * 50)


def load_env_file(env_file: str) -> None:
    """
    加载环境变量文件
    """
    if os.path.exists(env_file):
        with open(env_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    if line.startswith('export '):
                        line = line[7:]
                    key, value = line.split('=', 1)
                    os.environ[key.strip()] = value.strip()
        print(f"✓ Loaded environment from {env_file}")


def parse_args():
    parser = argparse.ArgumentParser(description="基于事件图生成对话-语境数据 (v2)")
    parser.add_argument("--raw-data-path", type=str, required=True, 
                        help="包含 agent_a.json 和 agent_b.json 的目录路径")
    parser.add_argument("--output-path", type=str, default=None, 
                        help="输出文件路径")
    parser.add_argument("--max-workers", type=int, default=4,
                        help="最大并发线程数")
    parser.add_argument("--env-file", type=str, default="data_gen.env", 
                        help="环境变量文件")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    # 加载环境变量文件
    env_file = args.env_file
    if not os.path.isabs(env_file):
        env_file = os.path.join(os.path.dirname(__file__), env_file)
    load_env_file(env_file)
    
    # 构建配置
    config = {
        "raw_data_path": args.raw_data_path,
        "api_key": os.getenv("api", ""),
        "api_base_url": os.getenv("API_BASE_URL", ""),
        "model_name": os.getenv("MODEL_name", "gpt-4o"),
        "prompt_template_refine_path": os.getenv("prompt_template_refine_path", ""),
        "output_path": args.output_path or os.path.join(args.raw_data_path, "conv_context_pairs.jsonl"),
        "max_workers": int(os.getenv("max_workers", args.max_workers))
    }
    
    # 验证必要配置
    if not config["raw_data_path"]:
        print("Error: --raw-data-path is required")
        exit(1)
    if not config["api_key"]:
        print("Error: API key is required (set 'api' in env file)")
        exit(1)
    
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
