# Math Solution Cleaning & OPSD DAG Pipeline

该项目用于构建高质量数学推理数据，为 OPSD（Problem-Solving Structure Distillation）训练生成可靠的 reasoning DAG。

整体流程：

```
Raw Math Solutions
        |
        v
fine_review_math_solutions.py
(Math Solution Verification & Cleaning)
        |
        v
Verified Clean Solutions
        |
        v
dag_pipeline.py
(Dense / Sparse DAG Construction)
        |
        v
OPSD Training Data
```

---

# 1. Math Solution Fine Review

## Script

```
fine_review_math_solutions.py
```

## Purpose

使用 LLM 对已有数学解答进行自动审查和清洗。

输入原始：

- 数学问题 (`query`)
- 解题过程 (`solution`)
- 最终答案 (`answer`)

通过强模型判断：

- 解答是否正确
- 推理是否完整
- 是否存在逻辑漏洞
- 是否需要修正

输出可信的：

- `clean_solution`
- `clean_answer`

---

## Input Format

JSONL，每行：

```json
{
  "query": "数学问题",
  "solution": "已有解答过程",
  "answer": "最终答案"
}
```

---

## Review Result

模型返回三种状态：

### PASS

原 solution 正确：

```
clean_solution = original solution
clean_answer = original answer
```

---

### REVISED

发现错误，但可以修复：

```
clean_solution = revised solution
clean_answer = revised answer
```

例如：

- 漏解
- 推理跳步
- 错误计算
- 条件遗漏

---

### UNRESOLVED

无法可靠判断：

```
clean_solution = null
```

例如：

- 题目歧义
- 信息不足

---

## Features

- 支持 JSONL 输入输出
- 支持断点续跑
- 支持并发 API 调用
- 自动校验模型 JSON 输出
- 自动保存失败样例

---

# 2. OPSD DAG Pipeline

## Script

```
dag_pipeline.py
```

## Purpose

将已经验证正确的数学 solution 转换为 reasoning DAG。

目标：

从完整 solution 中提取：

- 关键数学状态
- 推理依赖关系
- 问题求解结构

生成 OPSD 所需的 privileged information。

---

# Pipeline Stages

## Stage 1: Dense DAG Generation

输入：

```
MATH_PROBLEM
+
VERIFIED SOLUTION
```

输出：

```
Dense DAG
```

Dense DAG 保留完整必要推理结构：

- 关键观察
- 中间结论
- 公式变换
- Case 分支
- Bound / Construction
- 最终结论

格式：

```json
{
  "dag": [
    {
      "step": "D1",
      "parents": [],
      "edge": "",
      "node": "..."
    }
  ]
}
```

字段：

|字段|含义|
|-|-|
|step|节点编号|
|parents|前置依赖节点|
|edge|推理关系|
|node|数学状态|

---

## Stage 2: Dense DAG Judge

检查 Dense DAG：

- 是否忠于原 solution
- 是否遗漏关键推理
- DAG 依赖是否正确
- node 是否表示数学状态

如果存在问题：

```
REVISE
```

重新生成。

通过：

```
PASS
```

进入下一阶段。

---

## Stage 3: Sparse DAG Generation

输入：

```
Approved Dense DAG
```

输出：

```
Sparse DAG
```

Sparse DAG 是 Dense DAG 的压缩版本。

只保留关键 checkpoint：

保留：

- 核心表示
- 关键限制
- 重要分支
- Bound
- Construction

删除：

- 普通计算
- 简单代数
- 最终答案层

示例：

Dense:

```
A
 |
B
 |
C
 |
D
 |
E
```

Sparse:

```
A
 |
C
 |
E
```

---

## Stage 4: Sparse DAG Judge

检查：

- checkpoint 是否来自 Dense DAG
- 是否保持原推理路线
- 是否遗漏关键结构
- 是否包含答案泄露

最终生成：

```
OPSD Training DAG
```

---

# Data Flow Example

```
Problem

"Find x ..."

        |
        v

Original Solution

"x satisfies ...
 solve equation ..."

        |
        v

Fine Review

PASS / REVISED

        |
        v

Verified Solution

        |
        v

Dense DAG

D1: establish equation

D2: derive constraint

D3: obtain candidates

        |
        v

Sparse DAG

S1: key equation

S2: key restriction

        |
        v

OPSD Training
```

---

# Relationship Between Two Scripts

| Script | Role | Output |
|---|---|---|
| `fine_review_math_solutions.py` | 保证数学解答正确 | Clean Solution |
| `dag_pipeline.py` | 提取问题求解结构 | Dense/Sparse DAG |

---

# Recommended Workflow

```bash
# Step 1
python fine_review_math_solutions.py \
    --input raw_math.jsonl \
    --output clean_math.jsonl

# Step 2
python dag_pipeline.py \
    --input clean_math.jsonl \
    --output dag.jsonl
```

---

# Goal

最终得到：

```
High-quality Math Data

        +

Verified Reasoning Structure

        |

        v

OPSD Training Dataset
```

用于训练模型学习：

- 正确解题路径
- 中间推理状态
- Problem-solving structure

而不是简单模仿最终答案。