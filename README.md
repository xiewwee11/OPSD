# `sample_token_reverse_kl.sh` 参数说明

## 1. 脚本用途

该脚本用于在 8 张 GPU 上训练 Qwen3-4B-Instruct：

- 6 张 GPU 用于 Student 训练和 rollout；
- 2 张 GPU 用于独立 Teacher；
- 使用 v1 sync trainer、GRPO 和 sampled-token k1 policy-gradient distillation；
- 启用 Teacher continuation、动态 DAG prompt 和 Bridge Curriculum；
- Student、Teacher 和 DAG selector 均固定为 non-thinking。

直接使用默认配置：

```bash
bash sample_token_reverse_kl.sh
```

常见自定义示例：

```bash
STUDENT_MODEL=/models/Qwen3-4B-Instruct-2507 \
TEACHER_MODEL=/models/Qwen3-4B-Instruct-2507 \
TRAIN_FILE=/data/train.parquet \
VAL_FILE=/data/val.parquet \
TOTAL_EPOCHS=5 \
bash sample_token_reverse_kl.sh
```

> Qwen3-8B 的 think/non-think 训练请使用 `sample_token_reverse_kl_8b.sh`。

## 2. 常用参数

### 模型、数据和输出

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES` | `0,1,2,3,4,5,6,7` | 必须正好提供 8 张可见 GPU。 |
| `STUDENT_MODEL` | `/Qwen3-4B` | Student 模型目录。 |
| `TEACHER_MODEL` | `/Qwen3-4B` | Teacher 初始模型目录。 |
| `TRAIN_FILE` | 仓库内 `limo_sparse.parquet` 的绝对路径 | 训练集 Parquet 文件。 |
| `VAL_FILE` | 仓库内 `limo_val.parquet` 的绝对路径 | 验证集 Parquet 文件。 |
| `OUTPUT_DIR` | `./output/qwen3_4b_continuation_<mode>` | Student checkpoint 输出目录。 |
| `LOG_DIR` | `./logs` | 控制台日志目录。 |
| `PROJECT_NAME` | `k1_pg_continuation_8h100` | 实验跟踪项目名。 |
| `EXPERIMENT_NAME` | 自动生成 | 实验名和日志文件名前缀。 |

### 训练

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `TRAIN_BATCH_SIZE` | `30` | 每个训练 step 的 prompt 数。 |
| `PPO_MINI_BATCH_SIZE` | `30` | PPO mini-batch 大小。 |
| `ACTOR_LR` | `5e-6` | Student actor 学习率。 |
| `TOTAL_EPOCHS` | `5` | 总训练 epoch 数。 |
| `SAVE_FREQ` | `23` | 每隔多少个 global step 保存一次 checkpoint；不是 epoch 数。默认数据 690 条且 batch 为 30 时，约等于每个 epoch 保存一次。 |

## 3. Teacher 更新

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `TEACHER_UPDATE_MODE` | `fixed` | `fixed`：Teacher 全程固定；`epoch`：按 epoch 间隔同步 Student 权重。 |
| `TEACHER_UPDATE_INTERVAL_EPOCHS` | `1` | `epoch` 模式下，每隔多少个完整 epoch 同步一次；必须是正整数。 |

每两个 epoch 更新一次 Teacher：

```bash
TEACHER_UPDATE_MODE=epoch \
TEACHER_UPDATE_INTERVAL_EPOCHS=2 \
bash sample_token_reverse_kl.sh
```

此时 epoch 1–2 使用初始 Teacher，epoch 2 结束后同步 Student；epoch 3–4 使用更新后的 Teacher。最后一个 epoch 训练完成后，如果没有下一轮训练，则不会再执行无用途的 Teacher 同步。

`fixed` 模式只能使用默认间隔 `1`。不同更新间隔默认使用相同的 `epoch` 输出标签；同时运行多组实验时，应显式设置不同的 `OUTPUT_DIR` 和 `EXPERIMENT_NAME`。

## 4. Bridge Curriculum 与动态 DAG

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `BRIDGE_CURRICULUM` | `true` | 是否根据历史 reasoning progress 调整下一轮样本顺序。 |
| `BRIDGE_SIZE` | `6` | 相邻难度 batch 之间交换的桥接样本数；必须大于 0 且小于 `TRAIN_BATCH_SIZE / 2`。 |
| `CURRICULUM_EMA_ALPHA` | `0.2` | reasoning progress 的 EMA 更新权重。 |
| `DATA_SHUFFLE` | 自动选择 | Bridge Curriculum 开启时默认为 `false`，否则默认为 `true`；显式设置时使用用户值。 |
| `DYNAMIC_DAG_PROMPT` | `true` | 是否根据 Student 当前答案动态裁剪 Teacher DAG prompt。 |
| `DAG_PROMPT_SELECTOR_MAX_TOKENS` | `256` | DAG selector JSON 输出的最大 token 数。 |
| `DAG_PROMPT_SELECTOR_MAX_RETRIES` | `2` | selector 输出非法 JSON 时的最大重试次数。 |

建议保持 `BRIDGE_CURRICULUM=true` 与 `DATA_SHUFFLE=false`。普通 shuffle 会打乱课程采样器已经生成的难度顺序。

Selector 指标会和 loss 等训练指标一起输出：

- `teacher_prompt_selector/coverage_rate`
- `teacher_prompt_selector/success_rate`
- `teacher_prompt_selector/fallback_rate`
- `teacher_prompt_selector/reasoning_progress_mean`
- `teacher_prompt_selector/selected_nodes_mean`

## 5. 长度、吞吐和显存参数

### Student rollout

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `MAX_RESPONSE_LENGTH` | `8192` | Student 最大回答长度。 |
| `STUDENT_MAX_MODEL_LEN` | `12480` | Student vLLM 最大上下文长度。 |
| `ROLLOUT_N` | `1` | 每个 prompt 生成的 rollout 数。 |
| `ROLLOUT_TP` / `ROLLOUT_DP` / `ROLLOUT_PP` | `1 / 1 / 1` | Student rollout 的 TP、DP、PP。 |
| `STUDENT_MAX_NUM_SEQS` | `16` | 每个 Student vLLM 实例的最大并发序列数。 |
| `STUDENT_MAX_NUM_BATCHED_TOKENS` | `49152` | 每次调度的最大 token 数。 |
| `STUDENT_GPU_MEMORY_UTILIZATION` | `0.65` | Student vLLM 可使用的显存比例。 |
| `PPO_MAX_TOKEN_LEN_PER_GPU` | `32768` | Actor 动态 batch 中每张 GPU 的 token 上限。 |

### Teacher

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `TEACHER_TP` / `TEACHER_DP` / `TEACHER_PP` | `1 / 1 / 1` | Teacher 的 TP、DP、PP。 |
| `TEACHER_MAX_MODEL_LEN` | `12480` | Teacher 最大上下文长度。 |
| `TEACHER_MAX_NUM_SEQS` | `48` | 每个 Teacher 实例的最大并发序列数。 |
| `TEACHER_MAX_NUM_BATCHED_TOKENS` | `49152` | Teacher 每次调度的最大 token 数。 |
| `TEACHER_GPU_MEMORY_UTILIZATION` | `0.72` | Teacher vLLM 可使用的显存比例。 |

增加 `MAX_RESPONSE_LENGTH` 时，应同时检查并适当增加 `STUDENT_MAX_MODEL_LEN` 和 `TEACHER_MAX_MODEL_LEN`。发生 OOM 时，优先降低 `*_MAX_NUM_BATCHED_TOKENS`、`*_MAX_NUM_SEQS` 或 `*_GPU_MEMORY_UTILIZATION`。

## 6. Teacher continuation

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CONTINUATION_TRIGGER_THRESHOLD` | `3.0` | Student 与 Teacher 对当前 token 的 log-prob 差值绝对值达到该阈值时触发 continuation。 |
| `CONTINUATION_MAX_TOKENS` | `8` | 每次 Teacher continuation 最多生成的 token 数。 |
| `CONTINUATION_MAX_IN_FLIGHT` | `16` | 每个 agent-loop worker 的最大并发 continuation 请求数。 |
| `AGENT_NUM_WORKERS` | `8` | agent-loop worker 数。 |

## 7. 追加 Hydra 参数

脚本末尾保留了 `"$@"`，可以在不修改脚本的情况下追加或覆盖 Hydra 参数：

```bash
bash sample_token_reverse_kl.sh \
trainer.resume_mode=auto \
trainer.logger='["console","wandb"]'
```

默认配置为 `trainer.resume_mode=disable`，不会自动恢复旧 checkpoint。启用恢复前，请确认 `OUTPUT_DIR` 指向正确的实验目录。

## 8. 启动前检查

1. `CUDA_VISIBLE_DEVICES` 中正好有 8 张 GPU。
2. Student、Teacher、训练集和验证集路径存在。
3. `TRAIN_BATCH_SIZE` 与训练并行配置兼容。
4. 开启 Bridge Curriculum 时不要随意打开 `DATA_SHUFFLE`。
5. 不同实验使用不同的 `OUTPUT_DIR` 和 `EXPERIMENT_NAME`。
6. 先执行 `bash -n sample_token_reverse_kl.sh` 检查脚本语法。
