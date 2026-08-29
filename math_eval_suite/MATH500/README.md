# MATH-500 evaluation

Data source: [`HuggingFaceH4/MATH-500`](https://huggingface.co/datasets/HuggingFaceH4/MATH-500),
500 problems on the `test` split. By default the evaluator extracts only the last
`\\boxed{...}` and grades it for mathematical equivalence with `math_verify`.

```bash
pip install -r MATH500/requirements.txt
python MATH500/prepare_dataset.py

# Evaluate the default six checkpoints in parallel (one checkpoint per GPU).
bash MATH500/run_8gpu.sh
```

To evaluate one already-running OpenAI-compatible vLLM server:

```bash
MODEL=my_model BASE_URL=http://127.0.0.1:8000/v1 bash MATH500/run_eval.sh
```

The default is 8 samples per problem. `summary.json` reports `avg_at_8` (correct
generations / 4000) and `pass_at_8` (problems with at least one correct generation / 500).
Generation JSONL is resumable; use `OVERWRITE=1` after changing sampling parameters.
