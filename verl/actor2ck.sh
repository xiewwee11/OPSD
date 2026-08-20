#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="/mnt/data/user_workspace/xieweiwei/OPD/verl/output/qwen3_4b_k1_pg_continuation_fixed_teacher"

# 按 global_step 数值顺序处理
while IFS= read -r STEP_DIR; do
    ACTOR_DIR="${STEP_DIR}/actor"
    TARGET_DIR="${STEP_DIR}_ck"

    if [[ ! -d "${ACTOR_DIR}" ]]; then
        echo "[跳过] actor 目录不存在：${ACTOR_DIR}"
        continue
    fi

    if [[ -d "${TARGET_DIR}" ]]; then
        echo "[跳过] 目标目录已存在：${TARGET_DIR}"
        continue
    fi

    echo "=================================================="
    echo "[开始] ${ACTOR_DIR}"
    echo "[输出] ${TARGET_DIR}"
    echo "=================================================="

    python -m verl.model_merger merge \
        --backend fsdp \
        --local_dir "${ACTOR_DIR}" \
        --target_dir "${TARGET_DIR}"

    echo "[完成] ${TARGET_DIR}"
done < <(
    find "${BASE_DIR}" \
        -maxdepth 1 \
        -mindepth 1 \
        -type d \
        -regextype posix-extended \
        -regex '.*/global_step_[0-9]+' \
    | sort -V
)

echo "所有 checkpoint 转换完成。"

# sleep 40
# #!/usr/bin/env bash
# set -euo pipefail

# BASE_DIR="/mnt/data/user_workspace/xieweiwei/OPD/verl/output/qwen3_8b_instruct_k1_pg_continuation_fixed_teacher"

# # 按 global_step 数值顺序处理
# while IFS= read -r STEP_DIR; do
#     ACTOR_DIR="${STEP_DIR}/actor"
#     TARGET_DIR="${STEP_DIR}_ck"

#     if [[ ! -d "${ACTOR_DIR}" ]]; then
#         echo "[跳过] actor 目录不存在：${ACTOR_DIR}"
#         continue
#     fi

#     if [[ -d "${TARGET_DIR}" ]]; then
#         echo "[跳过] 目标目录已存在：${TARGET_DIR}"
#         continue
#     fi

#     echo "=================================================="
#     echo "[开始] ${ACTOR_DIR}"
#     echo "[输出] ${TARGET_DIR}"
#     echo "=================================================="

#     python -m verl.model_merger merge \
#         --backend fsdp \
#         --local_dir "${ACTOR_DIR}" \
#         --target_dir "${TARGET_DIR}"

#     echo "[完成] ${TARGET_DIR}"
# done < <(
#     find "${BASE_DIR}" \
#         -maxdepth 1 \
#         -mindepth 1 \
#         -type d \
#         -regextype posix-extended \
#         -regex '.*/global_step_[0-9]+' \
#     | sort -V
# )

# echo "所有 checkpoint 转换完成。"