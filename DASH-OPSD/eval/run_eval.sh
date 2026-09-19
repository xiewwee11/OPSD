#!/bin/bash
# DASH evaluation driver. Expands runs x checkpoint steps x datasets x seeds,
# calls evaluate_math.py per item, prints a leaderboard. Already-scored items are
# skipped, so an interrupted sweep resumes by re-running the same command.
#
#   RUNS=dash_main bash run_eval.sh
#   RUNS='exp-*' bash run_eval.sh
#   BASE_ONLY=1 bash run_eval.sh
#   MACHINE=0 NUM_MACHINES=4 RUNS='exp-*' bash run_eval.sh   # same line per machine
#
# Results: $OUT/_eval/<run>/step<N>__<dataset>__<mode>[__seed<S>].json

set -uo pipefail   # deliberately no -e: one failed item must not abort the sweep
cd "$(dirname "${BASH_SOURCE[0]}")"

# ---- Environment -----------------------------------------------------------
CONDA_BASE=${CONDA_BASE:-/root/miniconda3}
OPSD_ENV=${OPSD_ENV:-$HOME/miniconda3/envs/opsd}
if [[ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$CONDA_BASE/etc/profile.d/conda.sh"; conda activate "$OPSD_ENV" || true
fi
PY="$OPSD_ENV/bin/python"; [[ -x "$PY" ]] || PY=python

CACHE_ROOT=${CACHE_ROOT:-./.cache/opsd}
mkdir -p "$CACHE_ROOT"/{hf,tmp}
export HF_HOME="$CACHE_ROOT/hf" HF_DATASETS_CACHE="$CACHE_ROOT/hf/datasets" TMPDIR="$CACHE_ROOT/tmp"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
# TP=8 is single-node, so no InfiniBand is needed; a flaky NIC otherwise kills the vLLM engine.
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1

# ---- What to evaluate ------------------------------------------------------
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-1.7B}    # also the LoRA base for checkpoints
OUT=${OUT:-../runs/dash}           # root holding the run directories
RUNS=${RUNS:-}                                # run dir names under $OUT; glob or space-separated
BASE_ONLY=${BASE_ONLY:-0}                     # 1 → evaluate only the untrained base model
WITH_BASE=${WITH_BASE:-0}                     # 1 → evaluate the base model alongside RUNS
STEPS=${STEPS:-"20 40 60 80 100 120 140 160 180 200"}
DATASETS=${DATASETS:-"aime24 aime25 hmmt25"}
SEEDS=${SEEDS:-""}                            # empty = a single unseeded pass

# ---- Protocol (paper defaults) --------------------------------------------
VAL_N=${VAL_N:-12}                            # Avg@12
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_P=${TOP_P:-1.0}
THINKING=${THINKING:-1}                       # 1 = thinking mode (paper), 0 = non-thinking

# ---- Execution -------------------------------------------------------------
TP=${TP:-8}                                   # tensor-parallel size for one eval
GPU_UTIL=${GPU_UTIL:-0.85}
EAGER=${EAGER:-0}                             # 0 = CUDA graphs (~4x faster decode, same outputs)
FORCE=${FORCE:-0}                             # 1 = recompute even if the JSON exists
MACHINE=${MACHINE:-0}                         # this machine's index, 0-based
NUM_MACHINES=${NUM_MACHINES:-1}
MIN_FREE_GIB=${MIN_FREE_GIB:-60}              # wait until every visible GPU has this much free
GPU_WAIT_TIMEOUT=${GPU_WAIT_TIMEOUT:-14400}
JOB_TIMEOUT=${JOB_TIMEOUT:-7200}              # kill a hung vLLM engine rather than stall; 0 = off
COOLDOWN=${COOLDOWN:-15}                      # let vLLM release GPU memory between items

if [[ "$THINKING" == "1" ]]; then THINK_FLAG=""; MODE=think; else THINK_FLAG="--no_thinking"; MODE=nothink; fi
EAGER_FLAG=""; [[ "$EAGER" == "0" ]] && EAGER_FLAG="--no_enforce_eager"

EVAL_ROOT="$OUT/_eval"; mkdir -p "$EVAL_ROOT"
SUM="$EVAL_ROOT/summary_m${MACHINE}.log"

# ---- Resolve the run list --------------------------------------------------
declare -a RUN_DIRS=()
if [[ "$BASE_ONLY" != "1" ]]; then
  [[ -n "$RUNS" ]] || { echo "set RUNS=<run dir name(s) under \$OUT>, or BASE_ONLY=1 — see the header."; exit 1; }
  for pat in $RUNS; do
    for d in "$OUT"/$pat; do [[ -d "$d" ]] && RUN_DIRS+=("$d"); done
  done
  (( ${#RUN_DIRS[@]} )) || { echo "no run directories matched '$RUNS' under $OUT"; exit 1; }
fi

# ---- Build the work list ---------------------------------------------------
# item = "<label>|<checkpoint dir or BASE>|<step>|<dataset>|<seed>"
declare -a JOBS=()
add_jobs() {  # $1=label  $2=ckpt-or-BASE  $3=step
  for ds in $DATASETS; do
    for sd in ${SEEDS:-_}; do
      JOBS+=("$1|$2|$3|$ds|$([[ "$sd" == "_" ]] && echo "" || echo "$sd")")
    done
  done
}
if [[ "$BASE_ONLY" == "1" || "$WITH_BASE" == "1" ]]; then add_jobs "base" "BASE" "0"; fi
for d in "${RUN_DIRS[@]:-}"; do
  [[ -n "$d" ]] || continue
  for s in $STEPS; do add_jobs "$(basename "$d")" "$d/checkpoint-$s" "$s"; done
done

# ---- Wait until the GPUs are actually free ---------------------------------
wait_for_gpu() {
  local need=$(( MIN_FREE_GIB * 1024 )) waited=0 idflag=""
  [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] && idflag="-i ${CUDA_VISIBLE_DEVICES}"
  while true; do
    local free
    free=$(nvidia-smi $idflag --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | sort -n | head -1)
    [[ -z "$free" ]] && { echo "  [wait] nvidia-smi unavailable; proceeding"; return 0; }
    (( free >= need )) && return 0
    (( waited >= GPU_WAIT_TIMEOUT )) && { echo "  [wait] TIMEOUT ${waited}s — ${free}MiB < ${need}MiB"; return 1; }
    echo "  [wait] min free ${free}MiB < ${need}MiB; sleeping 30s (waited ${waited}s)…"
    sleep 30; waited=$(( waited + 30 ))
  done
}

# ---- Run one item ----------------------------------------------------------
run_one() {  # $1=label $2=ckpt|BASE $3=step $4=dataset $5=seed
  local label="$1" ckpt="$2" step="$3" ds="$4" seed="$5"
  local dir="$EVAL_ROOT/$label"; mkdir -p "$dir"
  local tag
  if [[ "$label" == "base" ]]; then tag="base__${ds}__${MODE}"; else tag="step${step}__${ds}__${MODE}"; fi
  [[ -n "$seed" ]] && tag="${tag}__seed${seed}"
  local json="$dir/$tag.json" log="$dir/$tag.log"

  if [[ "$FORCE" != "1" && -f "$json" ]]; then echo "[SKIP] $label/$tag" | tee -a "$SUM"; return; fi
  local ckpt_flag=""
  if [[ "$ckpt" != "BASE" ]]; then
    if [[ ! -f "$ckpt/adapter_model.safetensors" && ! -f "$ckpt/adapter_model.bin" ]]; then
      echo "[MISS] $label/$tag — no adapter at $ckpt" | tee -a "$SUM"; return; fi
    ckpt_flag="--checkpoint_dir $ckpt"
  fi
  wait_for_gpu || { echo "[SKIP-GPU] $label/$tag" | tee -a "$SUM"; return; }

  echo ">>> [$(date '+%F %T')] m$MACHINE  $label / $tag" | tee -a "$SUM"
  local t0=$SECONDS TO=()
  [[ "$JOB_TIMEOUT" != "0" ]] && TO=(timeout --signal=KILL "$JOB_TIMEOUT")
  "${TO[@]}" "$PY" evaluate_math.py \
      --base_model "$BASE_MODEL" \
      --dataset "$ds" \
      --val_n "$VAL_N" --temperature "$TEMPERATURE" --top_p "$TOP_P" \
      $THINK_FLAG $EAGER_FLAG $ckpt_flag \
      $( [[ -n "$seed" ]] && echo "--seed $seed" ) \
      --tensor_parallel_size "$TP" --gpu_memory_utilization "$GPU_UTIL" \
      --output_file "$json" > "$log" 2>&1
  local rc=$? dt=$(( SECONDS - t0 ))
  if (( rc == 0 )); then
    local acc; acc=$("$PY" -c "import json;d=json.load(open('$json'));print(f\"{d.get('average_at_n_pct',d.get('accuracy',0)):.2f}\")" 2>/dev/null || echo "?")
    echo "<<< DONE  $label/$tag  acc=${acc}%  (${dt}s)" | tee -a "$SUM"
  elif (( rc == 124 || rc == 137 )); then
    echo "<<< TIMEOUT $label/$tag after ${dt}s — skipped, sweep continues" | tee -a "$SUM"
  else
    echo "<<< FAIL  $label/$tag  rc=$rc (${dt}s) — see $log" | tee -a "$SUM"
    grep -m1 -iE "out of memory|CUDA error|ValueError|RuntimeError:" "$log" | sed 's/^/    | /' | tee -a "$SUM"
  fi
  sleep "$COOLDOWN"
}

# ---- Dispatch --------------------------------------------------------------
echo "==========================================================" | tee -a "$SUM"
echo " DASH eval | machine $MACHINE/$NUM_MACHINES | mode=$MODE | Avg@$VAL_N | TP=$TP" | tee -a "$SUM"
echo " runs='${RUNS:-<base only>}'  steps='$STEPS'  datasets='$DATASETS'  seeds='${SEEDS:-<none>}'" | tee -a "$SUM"
echo " ${#JOBS[@]} work items total; out=$EVAL_ROOT" | tee -a "$SUM"
echo "==========================================================" | tee -a "$SUM"

mine=0
for (( i=MACHINE; i<${#JOBS[@]}; i+=NUM_MACHINES )); do
  IFS='|' read -r label ckpt step ds seed <<< "${JOBS[$i]}"
  mine=$(( mine + 1 )); run_one "$label" "$ckpt" "$step" "$ds" "$seed"
done
echo ">>> machine $MACHINE handled $mine / ${#JOBS[@]} items." | tee -a "$SUM"

# ---- Leaderboard -----------------------------------------------------------
echo "" | tee -a "$SUM"
echo "===================== LEADERBOARD ($MODE) =====================" | tee -a "$SUM"
"$PY" - "$EVAL_ROOT" "$MODE" $DATASETS <<'PY' | tee -a "$SUM"
import json, glob, os, re, sys, statistics as st
root, mode = sys.argv[1], sys.argv[2]; datasets = sys.argv[3:]
def acc(f):
    try:
        d = json.load(open(f)); return d.get("average_at_n_pct", d.get("accuracy"))
    except Exception: return None
# cell[(run, step, dataset)] -> list of per-seed scores
cell = {}
for f in glob.glob(os.path.join(root, "*", f"*__{mode}*.json")):
    run = os.path.basename(os.path.dirname(f))
    m = re.match(r"(?:step(\d+)|(base))__(.+?)__" + re.escape(mode) + r"(?:__seed\d+)?\.json$",
                 os.path.basename(f))
    if not m: continue
    step = 0 if m.group(2) else int(m.group(1))
    a = acc(f)
    if a is not None: cell.setdefault((run, step, m.group(3)), []).append(a)
if not cell:
    print("(no results yet)"); raise SystemExit
for run in sorted({r for r, _, _ in cell}):
    steps = sorted({s for r, s, _ in cell if r == run})
    print(f"\n{run}")
    hdr = f'{"step":>6}' + "".join(f'{d:>16s}' for d in datasets) + f'{"macro-avg":>12s}'
    print(hdr); print("-" * len(hdr))
    for s in steps:
        vals, line = [], f'{s:>6}'
        for d in datasets:
            v = cell.get((run, s, d))
            if v is None:
                line += f'{"-":>16s}'; continue
            vals.append(st.mean(v))
            cellstr = f"{st.mean(v):.2f}" + (f"±{st.stdev(v):.1f}" if len(v) > 1 else "")
            line += f'{cellstr:>16s}'
        line += f'{(f"{st.mean(vals):.2f}" if len(vals) == len(datasets) else "-"):>12s}'
        print(line)
    peak = {d: max((st.mean(v) for (r, _, dd), v in cell.items() if r == run and dd == d), default=None)
            for d in datasets}
    shown = [f"{d}={peak[d]:.2f}" for d in datasets if peak[d] is not None]
    if shown: print("  peak: " + "  ".join(shown))
PY
echo "===============================================================" | tee -a "$SUM"
