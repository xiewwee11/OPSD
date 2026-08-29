# AIME24 evaluation

Data source: [`HuggingFaceH4/aime_2024`](https://huggingface.co/datasets/HuggingFaceH4/aime_2024),
30 AIME I/II 2024 problems on the `train` split. Only the last `\\boxed{...}` is
accepted by default and its contents are compared with the reference using `math_verify`.

```bash
pip install -r AIME24/requirements.txt
python AIME24/prepare_dataset.py
bash AIME24/run_8gpu.sh
```

For one already-running server:

```bash
MODEL=my_model BASE_URL=http://127.0.0.1:8000/v1 bash AIME24/run_eval.sh
```

Each output directory contains resumable raw generations, per-sample comparisons,
the exact run config, and a summary with `avg_at_8` and `pass_at_8`.
