#!/bin/bash


# ==============================================================================
# 多进程批量数据生成脚本 (V2 - 基于事件图)
# ==============================================================================

# 基础路径
BASE_DIR="/home/nijian/share_nijian/nijian/projects/ChatSeeker/finetune/data_gen"
INPUT_DIR="/home/nijian/share_nijian/nijian/projects/locomo/data/multimodal_dialog/generated_pairs_session_40_events_40_turns_4_sessEvent_1_date_fix_12.16"
OUTPUT_DIR="${BASE_DIR}/output/event_graph_pairs_20_pair_gpt"
TEMP_DIR="${OUTPUT_DIR}/temp"
LOG_DIR="${OUTPUT_DIR}/logs"

# API 配置
API_KEY="sk-WFpOCN1Ybtw0utTd39604e168c7b435095697c0e18B8D368"
API_BASE="https://api.apiyi.com/v1"
MODEL="gpt-4o"
# API_KEY="sk-PKwnlb49ok6wUcjSmWR7JQb73YxzV7n2UwC0KiCANTghBMOx"
# API_BASE="https://api.moonshot.cn/v1"
# MODEL="kimi-k2-turbo-preview"

# Prompt 模板路径
PROMPT_REFINE="/home/nijian/share_nijian/nijian/projects/ChatSeeker/dynamic_win/data/prompt_2.txt"

# 并发配置
MAX_PARALLEL=4     # 最大并行任务数（同时处理多少个 pair 目录）
MAX_WORKERS=4      # 每个任务内的线程数（每个 pair 内部多线程调用 API）

# 确保输出目录存在
mkdir -p "${OUTPUT_DIR}"
mkdir -p "${TEMP_DIR}"
mkdir -p "${LOG_DIR}"

echo "=============================================="
echo "🚀 开始批量处理 pair_* 目录 (V2 - 事件图模式)"
echo "   输入目录: ${INPUT_DIR}"
echo "   输出目录: ${OUTPUT_DIR}"
echo "   并行任务数: ${MAX_PARALLEL}"
echo "   每任务线程: ${MAX_WORKERS}"
echo "=============================================="

# 定义处理单个目录的函数
process_pair() {
    local input_dir="$1"
    local dirname=$(basename "$input_dir")
    local output_file="${TEMP_DIR}/train_${dirname}.jsonl"
    local log_file="${LOG_DIR}/${dirname}.log"
    
    # 检查是否存在 agent_a.json 和 agent_b.json
    if [ ! -f "${input_dir}/agent_a.json" ] || [ ! -f "${input_dir}/agent_b.json" ]; then
        echo "[$(date '+%H:%M:%S')] ⚠️ 跳过: ${dirname} (缺少 agent_a.json 或 agent_b.json)"
        return 1
    fi
    
    echo "[$(date '+%H:%M:%S')] 开始处理: ${dirname}"
    
    # 使用独立的环境变量运行
    env \
        api="$API_KEY" \
        API_BASE_URL="$API_BASE" \
        MODEL_name="$MODEL" \
        prompt_template_refine_path="$PROMPT_REFINE" \
        max_workers="$MAX_WORKERS" \
        python "${BASE_DIR}/main_v2.py" \
            --raw-data-path "$input_dir" \
            --output-path "$output_file" \
            --max-workers "$MAX_WORKERS" \
            > "$log_file" 2>&1
    
    local exit_code=$?
    if [ $exit_code -eq 0 ]; then
        local lines=$(wc -l < "$output_file" 2>/dev/null || echo "0")
        echo "[$(date '+%H:%M:%S')] ✅ 完成: ${dirname} (${lines} 条数据)"
    else
        echo "[$(date '+%H:%M:%S')] ❌ 失败: ${dirname} (查看 ${log_file})"
    fi
    return $exit_code
}

# 导出函数和变量供 parallel 使用
export -f process_pair
export BASE_DIR TEMP_DIR LOG_DIR
export API_KEY API_BASE MODEL MAX_WORKERS
export PROMPT_REFINE

# 收集所有 pair_* 目录
input_dirs=()
for d in "${INPUT_DIR}"/pair_*; do
    if [ -d "$d" ]; then
        input_dirs+=("$d")
    fi
done

echo "📁 找到 ${#input_dirs[@]} 个 pair 目录待处理"
echo ""

if [ ${#input_dirs[@]} -eq 0 ]; then
    echo "❌ 没有找到任何 pair_* 目录"
    exit 1
fi

# 检查是否有 GNU parallel
if command -v parallel &> /dev/null; then
    echo "使用 GNU parallel 进行并行处理..."
    printf '%s\n' "${input_dirs[@]}" | parallel -j ${MAX_PARALLEL} process_pair {}
else
    echo "使用 bash 后台进程进行并行处理..."
    # 存储后台进程的 PID
    pids=()
    
    for input_dir in "${input_dirs[@]}"; do
        # 启动后台进程
        process_pair "$input_dir" &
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
total_lines=0
for temp_file in "${TEMP_DIR}"/train_pair_*.jsonl; do
    if [ -f "$temp_file" ] && [ -s "$temp_file" ]; then
        cat "$temp_file" >> "${FINAL_OUTPUT}"
        lines=$(wc -l < "$temp_file")
        echo "   合并: $(basename $temp_file) (${lines} 条)"
        ((merged_count++))
        ((total_lines+=lines))
    fi
done

echo ""
echo "=============================================="
echo "🎉 完成!"
echo "   处理目录数: ${#input_dirs[@]}"
echo "   成功合并: ${merged_count}"
echo "   总样本数: ${total_lines}"
echo "   输出文件: ${FINAL_OUTPUT}"
echo "   日志目录: ${LOG_DIR}"
echo "=============================================="

# 显示失败的任务
failed_count=0
for log_file in "${LOG_DIR}"/*.log; do
    if [ -f "$log_file" ]; then
        if grep -q "❌ 失败\|Error\|Traceback" "$log_file" 2>/dev/null; then
            ((failed_count++))
            echo "   ⚠️ 失败日志: $(basename $log_file)"
        fi
    fi
done

if [ $failed_count -gt 0 ]; then
    echo ""
    echo "⚠️  有 ${failed_count} 个任务可能失败，请查看日志目录"
fi

