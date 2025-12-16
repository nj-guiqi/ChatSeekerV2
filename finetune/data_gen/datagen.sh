#!/bin/bash

# ==============================================================================
# 对话-语境数据合成脚本
# ==============================================================================

# 输入输出配置
export raw_data_path=/home/nijian/share_nijian/nijian/projects/ChatSeeker/finetune/data_gen/input_data/example.json
export output_path=/home/nijian/share_nijian/nijian/projects/ChatSeeker/finetune/data_gen/output/generated_pairs.jsonl

# API 配置
export api=sk-fjeGFSzZPv742ViXCc3f1f99A6964d018484Fe7141Ed46Be
export API_BASE_URL=https://aigc.efunds.com.cn/v1
export MODEL_name=gpt-4o

# Prompt 模板路径
export prompt_template_refine_path=/home/nijian/share_nijian/nijian/projects/ChatSeeker/dynamic_win/data/prompt_2.txt
export prompt_template_query_gen_path=/home/nijian/share_nijian/nijian/projects/ChatSeeker/finetune/data_gen/query_gen.txt
export prompt_template_conv_gen_path=/home/nijian/share_nijian/nijian/projects/ChatSeeker/finetune/data_gen/conv_gen.txt

# 并发配置
export max_workers=4

# 确保输出目录存在
mkdir -p "$(dirname "$output_path")"

# 运行数据生成
python /home/nijian/share_nijian/nijian/projects/ChatSeeker/finetune/data_gen/main.py
