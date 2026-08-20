#!/usr/bin/env bash
set -euo pipefail

# 待评测文件所在目录
INPUT_DIR="/mnt/data/user_workspace/xieweiwei/OPD/qwen3-4b_PI_ablation"

# 评测结果保存目录
OUTPUT_DIR="$INPUT_DIR"

# Judge 脚本路径
JUDGE_SCRIPT="/mnt/data/user_workspace/xieweiwei/OPD/rollout8_judge.py"

# 每道题实际生成的 rollout 数
EXPECTED_ROLLOUTS=1

# 只评测这两个系列的四个 checkpoint，避免误处理 base、已 judge 文件或子目录。
series=(
    "no_dag_4B_u8mask"
)
steps=(28 56 84 112)

input_files=()
for prefix in "${series[@]}"; do
    for step in "${steps[@]}"; do
        input_file="$INPUT_DIR/${prefix}_${step}.jsonl"
        if [ ! -f "$input_file" ]; then
            echo "缺少预期输入文件：$input_file" >&2
            exit 1
        fi
        input_files+=("$input_file")
    done
done

echo "共找到 ${#input_files[@]} 个 JSONL 文件"

for input_file in "${input_files[@]}"; do
    filename=$(basename "$input_file" .jsonl)
    output_file="$OUTPUT_DIR/${filename}_judged.jsonl"

    if [ -f "$output_file" ]; then
        echo "跳过已有评测结果：$output_file"
        continue
    fi

    echo
    echo "========================================"
    echo "开始评测：$input_file"
    echo "输出文件：$output_file"
    echo "========================================"

    python "$JUDGE_SCRIPT" \
        --input "$input_file" \
        --output "$output_file" \
        --expected_rollouts "$EXPECTED_ROLLOUTS" \
        --workers 32 \
        --timeout 300

    echo "评测完成：$filename"
done

echo
echo "全部文件评测完成"
echo "结果目录：$OUTPUT_DIR"
