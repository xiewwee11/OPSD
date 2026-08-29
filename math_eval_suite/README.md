# Six-checkpoint / four-benchmark launcher

The efficient entry point is:

```bash
cd /mnt/data/user_workspace/xieweiwei/math_eval_suite
pip install -r MATH500/requirements.txt
bash run_math_benchmarks_8gpu.sh
```

It starts six one-GPU vLLM servers concurrently for steps `24 48 72 96 120 144`.
Each checkpoint stays loaded while it runs MATH-500, HMMT25, AIME24, and AIME25 in
sequence, then shuts down. This avoids reloading a checkpoint for every benchmark. With six checkpoints,
GPUs 0-5 are used and GPUs 6-7 remain spare; `GPU_IDS` may still list all eight GPUs.

Common overrides:

```bash
CHECKPOINT_ROOT=/path/to/run \
MODEL_NAME_PREFIX=my_run \
STEPS="24 48 72 96 120 144" \
GPU_IDS="0 1 2 3 4 5 6 7" \
bash run_math_benchmarks_8gpu.sh
```

For six arbitrary merged Hugging Face checkpoints, create a text file containing one
absolute model path per line and use:

```bash
MODEL_PATHS_FILE=/path/to/models.txt bash run_math_benchmarks_8gpu.sh
```

Arbitrary-path result names combine the checkpoint's parent directory and basename,
which prevents common names such as `global_step_96_ck` from overwriting one another.

Useful controls are `TEMPERATURE`, `TOP_P`, `TOP_K`, `MIN_P`, `MAX_TOKENS`,
`CONCURRENCY`, `THINKING`, `USE_SHM`, `BASE_PORT`, and `AUTO_PREPARE=false`.
The paper-style default accepts only the final `\\boxed{...}` answer and uses
`math_verify` for all four benchmarks. Set `ALLOW_ANSWER_FALLBACK=true` only for a
separate, explicitly lenient run; do not mix it with strict results.
Inspect the plan without loading models with `DRY_RUN=true bash run_math_benchmarks_8gpu.sh`.
Logs go to `runtime/logs/`, while all four benchmark results stay inside this suite at
`<benchmark>/outputs/<model>/`. Set `RESULTS_ROOT=/path/to/root` only when a separate
result location is desired. The historical AIME25 directory outside this suite is not
read, written, moved, or deleted by this launcher.
