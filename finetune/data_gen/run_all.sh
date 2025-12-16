#!/bin/bash

# ==============================================================================
# 多进程批量数据生成脚本
# ==============================================================================

# 基础路径
BASE_DIR="/home/nijian/share_nijian/nijian/projects/ChatSeeker/finetune/data_gen"
INPUT_DIR="${BASE_DIR}/input_data/generated_pairs_session_20_turn_20_event_20_12.5"
OUTPUT_DIR="${BASE_DIR}/output/generated_pairs_session_20_turn_20_event_20_12.5"
TEMP_DIR="${OUTPUT_DIR}/temp"
LOG_DIR="${OUTPUT_DIR}/logs"

# API 配置 (这些是公共配置，不会被覆盖)
API_KEY="sk-fjeGFSzZPv742ViXCc3f1f99A6964d018484Fe7141Ed46Be"
API_BASE="https://aigc.efunds.com.cn/v1"
MODEL="gpt-4o"

# Prompt 模板路径
PROMPT_REFINE="/home/nijian/share_nijian/nijian/projects/ChatSeeker/dynamic_win/data/prompt_2.txt"
PROMPT_QUERY="/home/nijian/share_nijian/nijian/projects/ChatSeeker/finetune/data_gen/query_gen.txt"
PROMPT_CONV="/home/nijian/share_nijian/nijian/projects/ChatSeeker/finetune/data_gen/conv_gen.txt"

# 并发配置
MAX_WORKERS=4      # 每个任务内的线程数
MAX_PARALLEL=4     # 最大并行任务数

# 确保输出目录存在
mkdir -p "${OUTPUT_DIR}"
mkdir -p "${TEMP_DIR}"
mkdir -p "${LOG_DIR}"

echo "=============================================="
echo "🚀 开始批量处理 pair_*.json 文件"
echo "   最大并行数: ${MAX_PARALLEL}"
echo "   每任务线程: ${MAX_WORKERS}"
echo "=============================================="

# 定义处理单个文件的函数
process_file() {
    local input_file="$1"
    local filename=$(basename "$input_file" .json)
    local output_file="${TEMP_DIR}/train_${filename}.jsonl"
    local log_file="${LOG_DIR}/${filename}.log"
    
    echo "[$(date '+%H:%M:%S')] 开始处理: ${filename}"
    
    # 使用独立的环境变量运行
    env \
        raw_data_path="$input_file" \
        output_path="$output_file" \
        api="$API_KEY" \
        API_BASE_URL="$API_BASE" \
        MODEL_name="$MODEL" \
        prompt_template_refine_path="$PROMPT_REFINE" \
        prompt_template_query_gen_path="$PROMPT_QUERY" \
        prompt_template_conv_gen_path="$PROMPT_CONV" \
        max_workers="$MAX_WORKERS" \
        python "${BASE_DIR}/main.py" > "$log_file" 2>&1
    
    local exit_code=$?
    if [ $exit_code -eq 0 ]; then
        echo "[$(date '+%H:%M:%S')] ✅ 完成: ${filename}"
    else
        echo "[$(date '+%H:%M:%S')] ❌ 失败: ${filename} (查看 ${log_file})"
    fi
    return $exit_code
}

# 导出函数和变量供 parallel 使用
export -f process_file
export BASE_DIR TEMP_DIR LOG_DIR
export API_KEY API_BASE MODEL MAX_WORKERS
export PROMPT_REFINE PROMPT_QUERY PROMPT_CONV

# 收集所有输入文件
input_files=()
for f in "${INPUT_DIR}"/pair_*.json; do
    if [ -f "$f" ]; then
        input_files+=("$f")
    fi
done

echo "📁 找到 ${#input_files[@]} 个文件待处理"
echo ""

# 检查是否有 GNU parallel
if command -v parallel &> /dev/null; then
    echo "使用 GNU parallel 进行并行处理..."
    printf '%s\n' "${input_files[@]}" | parallel -j ${MAX_PARALLEL} process_file {}
else
    echo "使用 bash 后台进程进行并行处理..."
    # 存储后台进程的 PID
    pids=()
    
    for input_file in "${input_files[@]}"; do
        # 启动后台进程
        process_file "$input_file" &
        pids+=($!)
        
        # 控制并行数量
        if [ ${#pids[@]} -ge $MAX_PARALLEL ]; then
            # 等待任意一个进程完成
            wait -n 2>/dev/null || {
                # 如果 wait -n 不支持，等待所有
                for pid in "${pids[@]}"; do
                    wait "$pid" 2>/dev/null
                done
                pids=()
            }
            # 移除已完成的进程
            new_pids=()
            for pid in "${pids[@]}"; do
                if kill -0 "$pid" 2>/dev/null; then
                    new_pids+=("$pid")
                fi
            done
            pids=("${new_pids[@]}")
        fi
    done
    
    # 等待所有后台进程完成
    echo ""
    echo "⏳ 等待剩余任务完成..."
    for pid in "${pids[@]}"; do
        wait "$pid" 2>/dev/null
    done
fi

echo ""
echo "=============================================="
echo "📦 合并所有结果文件"
echo "=============================================="

# 合并所有 train_pair_*.jsonl 文件
FINAL_OUTPUT="${OUTPUT_DIR}/train_all.jsonl"
> "${FINAL_OUTPUT}"  # 清空或创建文件

merged_count=0
for temp_file in "${TEMP_DIR}"/train_pair_*.jsonl; do
    if [ -f "$temp_file" ] && [ -s "$temp_file" ]; then
        cat "$temp_file" >> "${FINAL_OUTPUT}"
        lines=$(wc -l < "$temp_file")
        echo "   合并: $(basename $temp_file) (${lines} 条)"
        ((merged_count++))
    fi
done

# 统计结果
total_lines=$(wc -l < "${FINAL_OUTPUT}" 2>/dev/null || echo "0")

echo ""
echo "=============================================="
echo "🎉 完成!"
echo "   合并文件数: ${merged_count}"
echo "   总样本数: ${total_lines}"
echo "   输出文件: ${FINAL_OUTPUT}"
echo "   日志目录: ${LOG_DIR}"
echo "=============================================="

# 显示失败的任务
failed_count=0
for log_file in "${LOG_DIR}"/*.log; do
    if [ -f "$log_file" ]; then
        if grep -q "❌ 失败" "$log_file" 2>/dev/null; then
            ((failed_count++))
        fi
    fi
done

if [ $failed_count -gt 0 ]; then
    echo ""
    echo "⚠️  有 ${failed_count} 个任务失败，请查看日志目录"
fi
