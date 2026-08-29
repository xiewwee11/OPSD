# HMMT25 evaluation

Data source: [`FlagEval/HMMT_2025`](https://huggingface.co/datasets/FlagEval/HMMT_2025),
30 HMMT February 2025 problems on the `train` split. Only the last `\\boxed{...}` is
accepted by default, then `math_verify` is used because some answers are expressions.

```bash
pip install -r HMMT25/requirements.txt
python HMMT25/prepare_dataset.py
bash HMMT25/run_8gpu.sh
```

For one already-running server:

```bash
MODEL=my_model BASE_URL=http://127.0.0.1:8000/v1 bash HMMT25/run_eval.sh
```

Each output directory contains `generations.jsonl`, `comparison.jsonl`,
`run_config.json`, and `summary.json`, including `avg_at_8` and `pass_at_8`.
