#!/usr/bin/env python3
"""
从 generated_pairs 中提取 agent_a.json 的 session 数据
生成与 example.json 格式一致的文件
"""

import os
import json
import glob

# 输入输出路径
# INPUT_DIR = "/home/nijian/share_nijian/nijian/projects/locomo/data/multimodal_dialog/generated_pairs"
INPUT_DIR = "/home/nijian/share_nijian/nijian/projects/locomo/data/multimodal_dialog/generated_pairs_session_20_turn_20_event_20_12.5"
OUTPUT_DIR = "/home/nijian/share_nijian/nijian/projects/ChatSeeker/finetune/data_gen/input_data/generated_pairs_session_20_turn_20_event_20_12.5"

def extract_sessions(agent_file: str) -> dict:
    """从 agent_a.json 中提取所有 session"""
    with open(agent_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    result = {}
    session_idx = 1
    
    while True:
        session_key = f"session_{session_idx}"
        if session_key not in data:
            break
        
        session_data = data[session_key]
        # 只保留非空的 session，并过滤必要字段
        if session_data and len(session_data) > 0:
            cleaned_session = []
            for item in session_data:
                cleaned_item = {
                    "text": item.get("text", ""),
                    "raw_text": item.get("raw_text", ""),
                    "speaker": item.get("speaker", ""),
                    "clean_text": item.get("clean_text", ""),
                    "dia_id": item.get("dia_id", "")
                }
                cleaned_session.append(cleaned_item)
            result[session_key] = cleaned_session
        else:
            result[session_key] = []
        
        session_idx += 1
    
    return result

def main():
    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 获取所有 pair 文件夹
    pair_dirs = sorted(glob.glob(os.path.join(INPUT_DIR, "pair_*")))
    
    print(f"找到 {len(pair_dirs)} 个 pair 文件夹")
    
    for pair_dir in pair_dirs:
        pair_name = os.path.basename(pair_dir)
        agent_file = os.path.join(pair_dir, "agent_a.json")
        
        if not os.path.exists(agent_file):
            print(f"跳过 {pair_name}: agent_a.json 不存在")
            continue
        
        try:
            sessions = extract_sessions(agent_file)
            
            # 输出文件名
            output_file = os.path.join(OUTPUT_DIR, f"{pair_name}.json")
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(sessions, f, ensure_ascii=False, indent=2)
            
            session_count = sum(1 for k, v in sessions.items() if v)
            print(f"✓ {pair_name}: 提取 {session_count} 个 session -> {output_file}")
            
        except Exception as e:
            print(f"✗ {pair_name} 处理失败: {e}")
    
    print("\n完成!")

if __name__ == "__main__":
    main()

