# AIME25 vLLM 评估链路

这套脚本用于评测已经通过 vLLM 启动的模型。vLLM 需要提供 OpenAI 兼容的
`/v1/chat/completions` 接口；模型服务本身不由本目录启动或停止。

## 1. 准备数据

默认使用 Hugging Face 的 `test-time-compute/aime_2025` 数据集，包含 AIME 2025
的 30 道题目，字段为 `question` 和 `answer`。联网环境下执行：

```bash
cd /mnt/data/user_workspace/xieweiwei/math_eval_suite/AIME25
pip install -r requirements.txt
python prepare_dataset.py
```

也可以自行提供 JSONL。每行至少包含：

```json
{"id": "1", "question": "...", "answer": "70"}
```

脚本也兼容 `problem`/`prompt` 与 `solution`/`target` 等常见字段名。

## 2. 确认 vLLM 服务

例如已有服务监听 `http://127.0.0.1:8000/v1`，并且 served model name 是
`qwen3-4B`。可先检查：

```bash
curl http://127.0.0.1:8000/v1/models
```

## 3. 运行评估

```bash
MODEL=qwen3-4B ./run_aime25.sh
MODEL=Qwen/Qwen3-8B ./run_aime25.sh
```

结果默认写到 `outputs/<模型名>/`。模型名中的 `/` 等特殊字符会转换成 `_`，例如
`Qwen/Qwen3-8B` 会写到 `outputs/Qwen_Qwen3-8B/`。也可以通过 `OUTPUT_DIR` 指定
自定义目录。上面两个模型的结果不会互相覆盖。

每个模型目录中有三个结果文件：

- `generations.jsonl`：模型原始回答，包含题目、采样编号、回答文本、结束原因、token
  用量和耗时；支持中断后重新执行自动续跑。
- `comparison.jsonl`：逐题逐采样的评分明细，包含标准答案、抽取答案、抽取方式以及
  `correct`/`incorrect`/`no_answer` 等判定。
- `summary.json`：汇总结果，包含题目数、答对题数、`avg_at_N`、`pass_at_k`、状态统计，
  以及模型和生成参数，便于比较多个模型。

默认参数是 `temperature=0`、`n=1`、`max_tokens=16384`。常用覆盖方式：

```bash
CONCURRENCY=4 MAX_TOKENS=24576 MODEL=qwen3-4B ./run_aime25.sh
N=8 TEMPERATURE=0.7 MODEL=qwen3-4B ./run_aime25.sh
```

`N>1` 会为每道题保存多次采样。`avg_at_N` 是全部 `题目数 × N` 次生成的平均
正确率；`pass_at_k` 是每题前 k 次采样中至少一次答对的题目比例。当 `N=8`、
`PASS_K=8` 时，汇总中会同时写入 `avg_at_8` 和 `pass_at_8`。为了兼容旧结果字段，
`pass_at_1` 仍保留，其数值与 `avg_at_N` 相同。

直接测试 pass@8：

```bash
N=8 PASS_K=8 TEMPERATURE=0.7 MODEL=qwen3-4B ./run_aime25.sh
```

如果已经生成了 16 个样本，也可以只统计前 8 个样本：

```bash
N=16 PASS_K=8 MODEL=qwen3-4B ./run_aime25.sh
```

更换温度、seed 或其他生成参数时，建议设置 `OVERWRITE=1` 或使用新的
`OUTPUT_DIR`，避免和旧参数的结果混合。

也可以只评分已有结果：

```bash
python aime25_eval.py --mode score \
  --dataset data/aime_2025.jsonl \
  --generations outputs/qwen3-4B/generations.jsonl \
  --n 1
```

## 4. 评测规则

默认采用严格评测：只抽取模型回答中最后一个 `\\boxed{...}`，支持花括号嵌套，
不接受 `\\fbox`、裸整数或回答末行。抽取出的 LaTeX 表达式与 0–999 的标准整数答案
使用固定版本 `math-verify==0.8.0` 比较；提示词也明确要求模型以唯一的
`\\boxed{answer}` 结尾，且 box 后不再输出内容。推理文本、抽取方式和判分方式都会
写入 `comparison.jsonl`，便于审计。

只有为了重评旧版、未按 boxed 格式生成的结果时，才建议显式打开宽松回退：

```bash
ALLOW_ANSWER_FALLBACK=true MODEL=qwen3-4B ./run_aime25.sh
```

宽松模式会额外尝试 `answer:`、`final answer is`、`答案：` 等标记及较短的回答末行；
新实验不要开启它，以保证不同模型的统计口径一致。

如果本地已有题库，不需要安装 `datasets`，直接把它作为 `--dataset` 传入即可。
