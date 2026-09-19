<h1 align="center">DASH</h1>
<p align="center"><b>Divergence-Adaptive Supervision Horizons for On-Policy Self-Distillation of Reasoning Models</b></p>

<p align="center">
<a href="https://arxiv.org/abs/2608.06243"><img src="https://img.shields.io/badge/arXiv-2608.06243-b31b1b.svg"></a>
<a href="https://huggingface.co/dbtxy/DASH-Qwen3-1.7B-LoRA"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-ffd21e.svg"></a>
<img src="https://img.shields.io/badge/python-3.10-blue.svg">
<img src="https://img.shields.io/badge/PyTorch-2.8-ee4c2c.svg">
</p>

---

On-policy self-distillation (OPSD) trains a model against itself: the **teacher** is the same
network conditioned on privileged information (a reference solution), the **student** sees only the
problem. The student generates a rollout, the teacher scores it at every student-visited prefix,
and the result is dense token-level supervision — no external teacher checkpoint involved.

Vanilla OPSD aggregates those local divergences with a **uniform coefficient** $`1/T`$. **DASH** makes
the coefficients depend on the realized discrepancy sequence: each local signal's gap to the
sequence mean becomes an adaptive propagation gate, and those gates drive a backward multi-step
aggregation that yields a path-dependent weight per token.

<p align="center"><img src="assets/motivation.png" alt="Motivation for DASH" width="100%"></p>

**(a)** Within a trajectory the local divergence $`D_t`$ is only weakly associated with the mean
future divergence $`\bar{D}_{>t}`$ — median within-trajectory Spearman $`\rho = 1.5 \times 10^{-3}`$.
**(b)** Two rollouts matched on local divergence at a reasoning fork diverge sharply afterwards
($`\bar{D}_{>t} = 0.0014`$ for the correct one vs $`0.0113`$ for the failed one) and reach different
answers. **(c)** Vanilla OPSD weights those matched divergences identically; DASH uses the realized
sequence to produce path-dependent supervision.

Let $`d_t = D_{\mathrm{KL}}\!\left(\pi^{T}_{t} \Vert \pi^{S}_{t}\right)`$ be the local forward KL at
student-visited prefix $`s_t`$, and $`\ell_{t,v}`$ its per-vocabulary contribution. DASH computes the
clipped local signal, its gap to the sequence mean, and the propagation gate:

```math
r_t = \sum_{v \in \mathcal{A}} \min\left(\ell_{t,v},\, \tau\right),
\qquad
g_t = r_t - \bar{r},
\qquad
\lambda_t = \mathrm{sg}\left[\sigma\left(-\kappa\, g_t\right)\right]
```

then aggregates them backwards and averages:

```math
H_T = r_T,
\qquad
H_t = r_t + \lambda_t H_{t+1},
\qquad
\mathcal{L}_{\text{DASH}} = \frac{1}{T} \sum_{t=1}^{T} H_t
```

Equivalently, in weighted form $`\mathcal{L}_{\text{DASH}} = \frac{1}{T}\sum_{k=1}^{T} c_k r_k`$ with
$`c_1 = 1`$ and $`c_k = 1 + \lambda_{k-1} c_{k-1}`$, so $`c_k`$ accumulates the contributions of every
earlier starting position discounted by the intervening gates.

With $`\tau = 0.05`$ and $`\kappa = 5`$: a below-average local signal ($`g_t < 0`$) opens the gate, giving
a longer effective horizon; an above-average one closes it. The gates are stop-gradient
($`\mathrm{sg}[\cdot]`$) — they are coefficients, not a gradient path — so DASH stays a reweighting of
the exact pathwise distillation gradient and adds under 1% of step time.

<p align="center"><img src="assets/method.png" alt="Overview of DASH" width="100%"></p>

A privileged teacher scores a student-generated rollout to produce the local distillation signals;
DASH converts their sequence-relative gaps into adaptive propagation gates and applies backward
multi-step aggregation to build temporally conditioned token-level weights.

## Results

Avg@12 on three math reasoning benchmarks. In each column the top-three distinct results are marked
<b>1st</b> · <u>2nd</u> · <i>3rd</i>; tied scores share the same rank.

<table>
<thead>
<tr>
<th rowspan="2" align="left">Method</th>
<th colspan="4" align="center">Qwen3-1.7B</th>
<th colspan="4" align="center">Qwen3-4B</th>
<th colspan="4" align="center">Qwen3-8B</th>
</tr>
<tr>
<th align="center">AIME<br>2024</th><th align="center">AIME<br>2025</th><th align="center">HMMT<br>2025</th><th align="center">Average</th>
<th align="center">AIME<br>2024</th><th align="center">AIME<br>2025</th><th align="center">HMMT<br>2025</th><th align="center">Average</th>
<th align="center">AIME<br>2024</th><th align="center">AIME<br>2025</th><th align="center">HMMT<br>2025</th><th align="center">Average</th>
</tr>
</thead>
<tbody>
<tr>
<td align="left">Base</td>
<td align="center">51.50</td><td align="center">36.70</td><td align="center">23.10</td><td align="center">37.10</td>
<td align="center">74.90</td><td align="center">66.40</td><td align="center">42.20</td><td align="center">61.17</td>
<td align="center">75.80</td><td align="center">65.60</td><td align="center">43.90</td><td align="center">61.77</td>
</tr>
<tr>
<td align="left">SFT</td>
<td align="center">48.40</td><td align="center">36.30</td><td align="center">22.70</td><td align="center">35.80</td>
<td align="center">70.20</td><td align="center">62.30</td><td align="center">43.40</td><td align="center">58.63</td>
<td align="center">72.30</td><td align="center">64.20</td><td align="center">42.90</td><td align="center">59.80</td>
</tr>
<tr>
<td align="left">GRPO</td>
<td align="center">51.10</td><td align="center">38.30</td><td align="center">23.70</td><td align="center">37.70</td>
<td align="center">75.60</td><td align="center"><i>68.10</i></td><td align="center"><i>44.40</i></td><td align="center">62.70</td>
<td align="center"><i>76.40</i></td><td align="center">68.90</td><td align="center"><i>46.70</i></td><td align="center">64.00</td>
</tr>
<tr>
<td align="left">OPSD</td>
<td align="center"><i>55.60</i></td><td align="center"><i>40.80</i></td><td align="center"><i>29.20</i></td><td align="center"><i>41.87</i></td>
<td align="center"><u>76.40</u></td><td align="center"><u>68.30</u></td><td align="center"><u>46.10</u></td><td align="center"><u>63.60</u></td>
<td align="center"><u>77.80</u></td><td align="center"><u>70.80</u></td><td align="center">45.80</td><td align="center">64.80</td>
</tr>
<tr>
<td align="left">EOPD</td>
<td align="center">51.90</td><td align="center">38.10</td><td align="center">26.40</td><td align="center">38.80</td>
<td align="center">73.90</td><td align="center">64.70</td><td align="center">41.90</td><td align="center">60.17</td>
<td align="center"><u>77.80</u></td><td align="center"><u>70.80</u></td><td align="center">46.40</td><td align="center"><i>65.00</i></td>
</tr>
<tr>
<td align="left">AVSD</td>
<td align="center">55.30</td><td align="center">37.50</td><td align="center">24.70</td><td align="center">39.17</td>
<td align="center"><i>76.20</i></td><td align="center"><u>68.30</u></td><td align="center">44.20</td><td align="center"><i>62.90</i></td>
<td align="center">75.40</td><td align="center"><i>69.60</i></td><td align="center"><u>47.10</u></td><td align="center">64.03</td>
</tr>
<tr>
<td align="left">PW-OPSD</td>
<td align="center"><u>57.80</u></td><td align="center"><u>42.20</u></td><td align="center"><u>30.30</u></td><td align="center"><u>43.43</u></td>
<td align="center"><i>76.20</i></td><td align="center">67.78</td><td align="center">43.33</td><td align="center">62.44</td>
<td align="center"><u>77.80</u></td><td align="center"><u>70.80</u></td><td align="center"><u>47.10</u></td><td align="center"><u>65.23</u></td>
</tr>
<tr>
<td align="left"><b>DASH (Ours)</b></td>
<td align="center"><b>58.30</b></td><td align="center"><b>45.80</b></td><td align="center"><b>31.10</b></td><td align="center"><b>45.07</b></td>
<td align="center"><b>77.20</b></td><td align="center"><b>71.10</b></td><td align="center"><b>46.70</b></td><td align="center"><b>65.00</b></td>
<td align="center"><b>78.90</b></td><td align="center"><b>71.40</b></td><td align="center"><b>48.90</b></td><td align="center"><b>66.40</b></td>
</tr>
</tbody>
</table>

DASH is best in all nine benchmark × scale settings, gaining **+3.20** (1.7B), **+1.40** (4B) and
**+1.60** (8B) macro-average points over the direct OPSD baseline.

## Models

LoRA adapters for the three scales are on the Hugging Face Hub:

| Model | Base | Adapter |
|---|---|---|
| [dbtxy/DASH-Qwen3-1.7B-LoRA](https://huggingface.co/dbtxy/DASH-Qwen3-1.7B-LoRA) | `Qwen/Qwen3-1.7B` | 134 MB |
| [dbtxy/DASH-Qwen3-4B-LoRA](https://huggingface.co/dbtxy/DASH-Qwen3-4B-LoRA) | `Qwen/Qwen3-4B` | 253 MB |
| [dbtxy/DASH-Qwen3-8B-LoRA](https://huggingface.co/dbtxy/DASH-Qwen3-8B-LoRA) | `Qwen/Qwen3-8B` | 334 MB |

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "Qwen/Qwen3-1.7B"
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(model, "dbtxy/DASH-Qwen3-1.7B-LoRA")
tok = AutoTokenizer.from_pretrained("dbtxy/DASH-Qwen3-1.7B-LoRA")
```

Merge into the base weights with `model = model.merge_and_unload()`.

## Install

```bash
conda env create -f environment.yml
conda activate opsd
pip install flash-attn==2.8.3 --no-build-isolation
```

Versions are pinned to the environment the reported runs used (torch 2.8.0+cu128, CUDA 12.8). If
`flash-attn` will not build, take the wheel matching your CUDA/PyTorch from the
[flash-attention releases](https://github.com/Dao-AILab/flash-attention/releases), or run with
`--attn_implementation sdpa` at some throughput cost.

Base models and the training set (OpenThoughts-Math-30K,
`siyanzhao/Openthoughts_math_30k_opsd`, 29,434 problems with reference solutions) are pulled from
the HuggingFace Hub at runtime.

**Hardware.** Reported runs used one node of 8× A800-80GB.

## Running the main experiment

Two commands: train, then evaluate.

```bash
# 1. train DASH on Qwen3-1.7B  (~45 min on 8x A800)
bash scripts/run_dash_1b.sh

# 2. evaluate every saved checkpoint on all three benchmarks
cd eval && RUNS=dash_main bash run_eval.sh
```

Checkpoints (LoRA adapters) are written every 20 steps to
`runs/dash/dash_main/checkpoint-<step>/`; evaluation results land in
`runs/dash/_eval/<run>/`.

| Script | Model | Batch decomposition | Time |
|---|---|---|---|
| `scripts/run_dash_1b.sh` | Qwen3-1.7B | 4 × 2 × 8 GPUs | ~45 min |
| `scripts/run_dash_4B.sh` | Qwen3-4B | 2 × 4 × 8 GPUs | ~2.3 h |
| `scripts/run_dash_8B.sh` | Qwen3-8B | 1 × 16 × 4 GPUs | ~15 h |
| `scripts/run_rlvr_td.sh` | Qwen3-1.7B | 1 × 8 × 8 GPUs | — |

Global batch is 64 in every case. Each script takes environment overrides —
`MODEL`, `OUTPUT_ROOT`, `RUN_TAG`, `NUM_GPUS`, `PER_DEVICE_BS`, `GRAD_ACCUM`, `VLLM_UTIL`,
`MAX_STEPS`, `SAVE_STEPS`, `SEED`, `MAIN_PORT`.

**Randomness.** Training defaults to `SEED=42`, which seeds the trainer, the data order and the
on-policy rollout sampling. Runs are not bit-deterministic regardless — vLLM generation and bf16
reductions are not — so treat any single run as one draw. Give each seed its own directory:

```bash
for s in 0 1 2; do SEED=$s RUN_TAG=dash_main_seed$s bash scripts/run_dash_1b.sh; done
cd eval && RUNS='dash_main_seed*' bash run_eval.sh
```

Evaluation sampling is seeded separately via `SEEDS=` in `run_eval.sh`, so generation noise at
`temperature=1.0` can be averaged without retraining.

### Correctness-reward extension

`scripts/run_rlvr_td.sh` adds a verifiable-correctness GRPO term (K=8) on top of the DASH anchor,
with **TD credit assignment on both signals**: the adaptive propagation gates over the per-token
forward KL on the distillation side, and the terminal 0/1 reward spread back along the trajectory
by TD(λ) with `γ = λ = 0.95` on the reward side.

```bash
bash scripts/run_rlvr_td.sh
cd eval && RUNS=dash_rlvr_grpo8_td bash run_eval.sh
```

Reward-side knobs: `RLVR_COEF` (0.3), `RLVR_NUM_GEN` (K=8), `RLVR_GAMMA` / `RLVR_LAMBDA` (0.95).
Rows per device are `PER_DEVICE_BS × K`, so the per-device batch stays at 1 for K=8.

### Evaluation

`run_eval.sh` expands `runs × checkpoint steps × datasets × seeds`, calls the evaluator per item,
and prints a leaderboard. It skips anything already scored, so an interrupted sweep resumes by
re-running the same command.

```bash
cd eval

RUNS=dash_main bash run_eval.sh           # one run, all checkpoints
RUNS='exp-*' bash run_eval.sh                           # every run under $OUT, one leaderboard
SEEDS='0 1 2' RUNS=<tag> bash run_eval.sh               # mean±std instead of one noisy number
OUT=../runs/dash_8b BASE_MODEL=Qwen/Qwen3-8B RUNS=<tag> bash run_eval.sh   # 8B

MACHINE=0 NUM_MACHINES=4 RUNS='exp-*' bash run_eval.sh  # shard: same command per machine,
MACHINE=1 NUM_MACHINES=4 RUNS='exp-*' bash run_eval.sh  # only MACHINE changes
```

Defaults are the reported protocol — **Avg@12, thinking mode, `temperature=1.0`, `top_p=1.0`,
`max_new_tokens=38912`** — over steps `20 40 … 200` on `aime24 aime25 hmmt25`. Budget ≈30–50 min
per (checkpoint, dataset) on 8 GPUs; thinking-mode generation, not training, is the expensive part.
Narrow it with `STEPS=` and `DATASETS=` while iterating.

It prints a per-step table with the macro-average and the peak per benchmark; with
`SEEDS='0 1 2'` each cell becomes `mean±std`. Raw per-item JSONs stay in
`$OUT/_eval/<run>/step<N>__<dataset>__think.json`.

## Configuration

### What the DASH configuration is

The launch scripts set the values below. The block marked `---- DASH ----` in each script is the
method itself; everything above it is the shared training setup.

| Setting | Value | Meaning |
|---|---|---|
| `--beta` | `0` | Divergence direction. `0` = forward KL $`D_{\mathrm{KL}}(\pi^{T} \Vert \pi^{S})`$ (DASH), `0.5` = symmetric JSD, `1` = reverse KL. |
| `--jsd_token_clip` | `0.05` | The clipping threshold $`\tau`$. Each vocabulary-element contribution is capped before summing, so stylistic tokens cannot dominate. The loss can go negative because only positive summands are capped. |
| `--top_k_loss` | `0` | Vocabulary support. `0` = full vocabulary. `>0` keeps the teacher's top-k and merges the rest into one tail term (adds `--jsd_add_tail`). |
| `--adaptive_lambda_method` | `gap` | What drives the gate. `gap` = distance of the local signal from the sequence mean (DASH); `entropy` = student entropy; `soft_or` = both; `none` = fixed gate. |
| `--adaptive_lambda_beta` | `5.0` | Propagation sensitivity $`\kappa`$ — sharpness of the gate sigmoid $`\sigma(-\kappa g_t)`$. Not to be confused with `--beta`. |
| `--lambda_sign` | `-1.0` | Gate direction. `-1` = a below-average signal opens the gate (DASH). `+1` reverses it. |
| `--td_lambda` | `0.5` | Enables the backward aggregation and acts as the fallback scalar gate. Any value $`\geq 0`$ turns it on; the per-token $`\lambda_t`$ then overrides it, so under DASH its numeric value is unused. `-1` disables aggregation entirely (= vanilla OPSD). |
| `--td_gamma` | `1.0` | Discount inside the recursion. `1.0` = none, matching the paper. |
| `--td_alpha` | `-1.0` | Value baseline. `-1` = none, i.e. $`H_t = r_t + \lambda_t H_{t+1}`$ as written above. $`0 < \alpha < 1`$ enables an EMA baseline instead. |
| `--fixed_teacher` | on | The teacher is the initial policy, implemented by disabling the LoRA adapter. Requires `--use_peft`. Without it the teacher tracks the student and training can destabilize. |
| `--lmbda` | `1` | Fraction of on-policy data. `1` = every trajectory is the student's own current sample. |
| `--max_completion_length` | `1024` | Student rollout length during training. |
| `--temperature` / `--top_p` / `--top_k` | `1.1` / `0.95` / `20` | Rollout sampling during training (not evaluation). |
| LoRA | `r=64`, `alpha=128` | Applied to `q,k,v,o,gate,up,down` projections. The base weights stay frozen. |
| Optimizer | `5e-6`, `max_grad_norm=0.1` | AdamW, linear decay to 0 over `max_steps`, no warmup. |
| Batch | `64` | `per_device × accumulation × GPUs`, held at 64 at every scale. |
| `--max_steps` | `200` | Caps the run **and** sets the LR-decay horizon. `MAX_STEPS=0` removes the cap (30 epochs). |

## Acknowledgements

The main code is based on **[siyan-zhao/OPSD](https://github.com/siyan-zhao/OPSD/tree/main)** —
the public release of *Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language
Models* (Zhao et al., 2026). The on-policy self-distillation setup, the training entry points and
evaluation harness, and the OpenThoughts-Math-30K dataset come from that repository; DASH adds the
adaptive propagation gates and the backward multi-step aggregation on top of it.

That repository in turn builds on the
[TRL GOLD trainer](https://huggingface.co/docs/trl/gold_trainer) (Apache-2.0). Full attribution is
in [`NOTICE`](NOTICE).

## Citation

Paper: [arXiv:2608.06243](https://arxiv.org/abs/2608.06243)

```bibtex
@article{hou2026dash,
  title   = {DASH: Divergence-Adaptive Supervision Horizons for On-Policy
             Self-Distillation of Reasoning Models},
  author  = {Hou, ZhiYan and Tang, Xinyu and An, Hongyan and Zhang, Jianjin and Wang, Weizhen and Han, Yunyun and Li, Gengsheng and Hao, Xiangzhao and Guo, Haiyun and Hu, Wenbin and Wang, Jinqiao and Deng, Yafeng},
  journal = {arXiv preprint arXiv:2608.06243},
  year    = {2026}
}
```

