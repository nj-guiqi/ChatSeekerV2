#!/bin/bash
# ============================================================
# BGE-M3 微调训练脚本
# ============================================================

# 初始化 CANN 环境（根据实际安装路径修改）
# # 常见路径: /usr/local/Ascend/ascend-toolkit/set_env.sh
# if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
#     source /usr/local/Ascend/ascend-toolkit/set_env.sh
# elif [ -f "/usr/local/Ascend/latest/set_env.sh" ]; then
#     source /usr/local/Ascend/latest/set_env.sh
# fi

# 设置NPU设备
export ASCEND_RT_VISIBLE_DEVICES=0

# 允许加载 .bin 格式权重（绕过 CVE-2025-32434 安全限制）
export TRANSFORMERS_ALLOW_UNSAFE_TORCH_LOAD=1

# NPU 相关环境变量
export HCCL_WHITELIST_DISABLE=1

# 项目根目录
PROJECT_ROOT="/home/nijian/share_nijian/nijian/projects/ChatSeeker/finetune"
SRC_DIR="${PROJECT_ROOT}/src"

# 配置文件路径
CONFIG_FILE="${PROJECT_ROOT}/config_example.yaml"

# 输出目录（可选覆盖配置文件中的设置）
OUTPUT_DIR="${PROJECT_ROOT}/models"
LOG_DIR="${PROJECT_ROOT}/logs"

# 创建必要的目录
mkdir -p "${OUTPUT_DIR}"
mkdir -p "${LOG_DIR}"

# 日志文件
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${LOG_DIR}/train_${TIMESTAMP}.log"

# 打印配置信息
echo "============================================================"
echo "BGE-M3 微调训练"
echo "============================================================"
echo "时间: $(date)"
echo "配置文件: ${CONFIG_FILE}"
echo "输出目录: ${OUTPUT_DIR}"
echo "日志文件: ${LOG_FILE}"
echo "NPU设备: ${ASCEND_RT_VISIBLE_DEVICES}"
echo "============================================================"

# 切换到src目录
cd "${SRC_DIR}"

# 方式1: 使用配置文件
python main_new.py \
    --config "${CONFIG_FILE}" \
    2>&1 | tee "${LOG_FILE}"

# 方式2: 命令行参数（注释掉，按需使用）
# python main_new.py \
#     --model_name "/home/nijian/share_nijian/nijian/models/bge-m3" \
#     --train_file "${PROJECT_ROOT}/data_gen/output/train_all.jsonl" \
#     --output_dir "${OUTPUT_DIR}" \
#     --epochs 3 \
#     --batch_size 32 \
#     --lr 1e-5 \
#     --warmup_ratio 0.1 \
#     --lr_scheduler cosine \
#     --early_stopping \
#     --patience 3 \
#     --device npu \
#     --seed 42 \
#     2>&1 | tee "${LOG_FILE}"

# 检查训练结果
if [ $? -eq 0 ]; then
    echo "============================================================"
    echo "训练完成!"
    echo "模型保存至: ${OUTPUT_DIR}"
    echo "日志保存至: ${LOG_FILE}"
    echo "============================================================"
else
    echo "============================================================"
    echo "训练失败，请检查日志: ${LOG_FILE}"
    echo "============================================================"
    exit 1
fi
