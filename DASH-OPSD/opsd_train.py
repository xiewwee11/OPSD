import os
import wandb


def _relax_peft_torchao_check() -> None:
    """peft>=0.19 raises if torchao exists but is older than 0.16.

    This cluster ships torchao 0.9.0 inside the verl environment. DASH uses
    vanilla LoRA. peft.lora binds `is_torchao_available` at import time, so
    both the source module and that alias have to be patched.
    """
    def _torchao_unavailable(*_args, **_kwargs):
        return False

    modules = []
    try:
        import peft.import_utils as peft_import_utils
        modules.append(peft_import_utils)
    except Exception:
        return
    try:
        import peft.tuners.lora.torchao as peft_lora_torchao
        modules.append(peft_lora_torchao)
    except Exception:
        pass

    for module in modules:
        checker = getattr(module, "is_torchao_available", None)
        if checker is None:
            continue
        try:
            if checker():
                continue
        except ImportError:
            pass
        if hasattr(checker, "cache_clear"):
            checker.cache_clear()
        setattr(module, "is_torchao_available", _torchao_unavailable)


_relax_peft_torchao_check()

from datasets import load_dataset
from transformers import AutoTokenizer, GenerationConfig

from trl import (
    LogCompletionsCallback,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from trl.experimental.gold import GOLDConfig
from opsd_trainer import OPSDTrainer
from dataclasses import dataclass, field

_relax_peft_torchao_check()

# Enable logging in a Hugging Face Space
os.environ.setdefault("TRACKIO_SPACE_ID", "trl-trackio")


@dataclass
class CustomScriptArguments(ScriptArguments):
    """Extended script arguments with Thinking Machines loss option."""

    train_dataset_path: str | None = field(
        default=None,
        metadata={"help": "Optional local training dataset in Parquet format. When omitted, use the official DASH dataset."},
    )
    eval_dataset_path: str | None = field(
        default=None,
        metadata={"help": "Optional validation path kept for run bookkeeping; OPSD does not evaluate in this entry point."},
    )

    use_tinker_loss: bool = field(
        default=False,
        metadata={
            "help": "Use Thinking Machines style on-policy reverse KL loss instead of GKD's full-vocab JSD loss. "
            "This is much more memory efficient (O(1) vs O(vocab_size) per token)."
        },
    )
    fixed_teacher: bool = field(
        default=False,
        metadata={
            "help": "Use the initial policy (step 0) as a fixed teacher. Only works with use_peft=True. "
            "The teacher will use the base model without LoRA adapters, while the student updates."
        },
    )
    run_config: str = field(
        default=None,
        metadata={
            "help": "Run name for this experiment. Will be used for both the output directory "
            "(appended to output_dir) and WandB run name. If not specified, will generate "
            "automatic name based on hyperparameters."
        },
    )
    presence_penalty: float = field(
        default=0.0,
        metadata={
            "help": "Float that penalizes new tokens based on whether they appear in the generated text so far. "
            "Values > 0 encourage the model to use new tokens, while values < 0 encourage the model to repeat tokens."
        },
    )
    reason_first: bool = field(
        default=False,
        metadata={
            "help": "Let the teacher model first rationalize (generate rationalization explictly) about the given reasoning first then act as teacher."
        },
    )
    top_k_loss: int = field(
        default=0,
        metadata={
            "help": "Restrict the JSD loss to only the top-k tokens of the teacher distribution. Both student and "
            "teacher distributions are renormalized over these k tokens before computing JSD. "
            "Set to 0 (default) to use the full vocabulary."
        },
    )
    jsd_token_clip: float = field(
        default=0.05,
        metadata={
            "help": "Clip the JSD loss for each token to a maximum value. This can improve stability by preventing "
            "extremely high-loss stylistic tokens from dominating the training signal. Set to 0 for no clipping."
        },
    )

    use_ema_teacher: bool = field(
        default=False,
        metadata={
            "help": "Use an exponential moving average (EMA) of student weights as the teacher. "
            "The EMA teacher is a smoothly-lagged version of the student, avoiding the teacher "
            "collapsing to the current policy (dynamic) or staying frozen (fixed_teacher). "
            "Mutually exclusive with fixed_teacher."
        },
    )
    ema_decay: float = field(
        default=0.999,
        metadata={
            "help": "EMA decay factor. Higher values make the teacher change more slowly. "
            "Typical range: 0.99–0.9999. Only used when use_ema_teacher=True."
        },
    )
    student_thinking: bool = field(
        default=False,
        metadata={
            "help": "Whether to enable Qwen3 thinking mode for the student during rollout. "
            "Default False (matches the main OPSD setup: student rolls out without <think>)."
        },
    )
    teacher_thinking: bool = field(
        default=True,
        metadata={
            "help": "Whether to enable Qwen3 thinking mode for the teacher when scoring student tokens. "
            "Default True. Set to False for the matched non-thinking ablation (both nonthink)."
        },
    )
    td_lambda: float = field(
        default=-1.0,
        metadata={
            "help": "Enable TD(λ) credit assignment over per-token signal (JSD on the default "
            "path, teacher-student log-prob gap on the tinker_loss/PG path). Value in [0,1] "
            "enables; -1.0 (default) disables. λ=0 collapses to per-token mean."
        },
    )
    td_gamma: float = field(
        default=1.0,
        metadata={
            "help": "Discount γ for TD(λ). Default 1.0 (no temporal discount). Only used when td_lambda >= 0."
        },
    )
    td_alpha: float = field(
        default=-1.0,
        metadata={
            "help": "EMA value-baseline decay α for the credit-assignment pipeline. "
            "Value in (0,1) enables V_t = α·r_{t+1} + (1-α)·V_{t+1}; V is detached. Default -1.0 "
            "→ V_t = 0, i.e. A_t = Σ_k (γλ)^k r_{t+k}. Only used when td_lambda >= 0."
        },
    )
    grpo_lambda: float = field(
        default=-1.0,
        metadata={
            "help": "GRPO-λ backward log-prob eligibility trace (arxiv:2510.00194). Value in [0,1] "
            "enables per-token weighting: w_i = Σ_{k≤i} λ^{i-k}·|log π_student(y_k)| (normalized "
            "per-sample so loss scale matches vanilla). Multiplies per-token JSD (JSD path) or "
            "per-token advantage (PG path) before reduction. Default -1.0 (disabled). Takes "
            "precedence over --td_lambda if both set."
        },
    )
    jsd_add_tail: bool = field(
        default=False,
        metadata={
            "help": "SDPO-style top-k JSD with tail mass (arxiv:2601.20802 self-distill). Only "
            "effective when --top_k_loss > 0. Replaces legacy 'renormalize-over-top-k' (which "
            "discards tail prob) with 'absolute log-probs + log(1 - Σ p_topk) bucket', preserving "
            "full distribution info. Default False (legacy behavior)."
        },
    )
    adaptive_lambda_method: str = field(
        default="none",
        metadata={
            "help": "Adaptive propagation gates. 'none' (default) → fixed --td_lambda. SOFT per-token λ: "
            "'entropy' → λ_i=σ(β·(H_i-H_mean)); 'gap' → λ_i=σ(-β·(gap_i-gap_mean)). "
            "KEY-TOKEN variant: 'entropy_topk' / 'gap_topk' → full-λ downstream "
            "propagation, then keep the credit-assigned signal ONLY at the top-ρ% (--keytoken_frac) "
            "'turning' tokens by entropy/gap. Requires --td_lambda >= 0 and the JSD path."
        },
    )
    adaptive_lambda_beta: float = field(
        default=1.0,
        metadata={
            "help": "Sharpness β for the soft adaptive-λ sigmoid ('entropy'/'gap'/'soft_or')."
        },
    )
    lambda_sign: float = field(
        default=-1.0,
        metadata={
            "help": "Sign in the Soft-OR λ sigmoid: λ_t=σ(sign·β·(s_t-s̄)). -1 (default) → "
            "high-importance (Q1/Q3) tokens get SMALL λ (trust local); +1 flips it (ablation). "
            "Only used by --adaptive_lambda_method soft_or."
        },
    )
    jsd_global_scale: float = field(
        default=1.0,
        metadata={
            "help": "Scale-matching control: multiply the vanilla-JSD loss by this constant to "
            "build a Loss-Scale-Matched baseline (α·L_JSD) with the same overall loss/gradient "
            "budget as the TD method but NO token reweighting. Set α=E[m_loss] from an instrumented "
            "TD run. Only affects the non-TD (vanilla) path. Default 1.0 = off."
        },
    )
    normalize_td_weights: bool = field(
        default=False,
        metadata={
            "help": "Scale-matching control: divide the TD(λ) loss by detach(m_loss) so the overall "
            "scale matches vanilla JSD while the RELATIVE per-token reweighting structure is kept. "
            "Isolates the structure's contribution from the scale-inflation. Default False."
        },
    )
    pg_fkl_td_coef: float = field(
        default=0.0,
        metadata={
            "help": "PG-FKL-TD add-on to the dense-JSD anchor: single sampled-token PG whose "
            "advantage Â_t = adaptive-gap TD(λ) of the per-token forward-KL over teacher top-k "
            "(detached signal; grad flows only through logπ_S(a_t^sampled)). 0 disables (default)."
        },
    )
    pg_fkl_td_topk: int = field(
        default=100,
        metadata={"help": "top-k for the forward-KL signal in the PG-FKL-TD add-on (default 100)."},
    )
    eopd_fkl_coef: float = field(
        default=0.0,
        metadata={
            "help": "EOPD (arxiv:2603.07079): coefficient α for the high-entropy forward-KL term "
            "added to the PG (reverse-KL) base. 0 disables (default). Requires --use_tinker_loss."
        },
    )
    eopd_entropy_threshold: float = field(
        default=0.8,
        metadata={"help": "EOPD teacher-entropy threshold τ (nats); FKL applied only where H_te>τ."},
    )
    eopd_fkl_topk: int = field(
        default=16,
        metadata={"help": "EOPD: top-k teacher tokens (renormalized) used for the forward-KL term."},
    )
    eopd_fkl_td: bool = field(
        default=True,
        metadata={"help": "EOPD: apply TD(λ) credit assignment to the forward-KL signal "
                  "(uses td_lambda/td_gamma/td_alpha; gap-adaptive λ from FKL magnitude). "
                  "False = flat forward-KL."},
    )
    eopd_fkl_beta: float = field(
        default=5.0,
        metadata={"help": "EOPD: sigmoid sharpness β for the FKL's gap-adaptive λ "
                  "(independent of the base --adaptive_lambda_beta)."},
    )
    eopd_use_jsd: bool = field(
        default=False,
        metadata={"help": "EOPD add-on uses JSD (symmetric) instead of forward-KL on high-entropy tokens."},
    )
    pg_signed_jsd: bool = field(
        default=False,
        metadata={"help": "PG base advantage = sign(logπ_T(x_t)−logπ_S(x_t))·JSD_t (signed-JSD PG), "
                  "gap-adaptive TD(λ), loss=−Â_t·logπ_S(x_t). Requires --use_tinker_loss."},
    )
    pg_adv_clip: float = field(
        default=0.0,
        metadata={"help": "advtd only: clip per-token advantage_t (=-KL ≤0) to [-pg_adv_clip, 0] "
                  "BEFORE TD(λ), mirroring the main configuration's jsd_token_clip=0.05. Caps KL-weight on "
                  "high-divergence tokens (anti-overshoot). 0 = off. Try 0.05."},
    )
    pg_adv_norm: bool = field(
        default=False,
        metadata={"help": "advtd only: per-sequence standardize advantage_t (=-KL) → (A-mean)/std "
                  "before adaptive-λ/TD. GRPO-style; tames the heavy KL tail relative to the bulk "
                  "without discarding it (unlike clip). Makes the advantage signed."},
    )
    pg_adv_jsd: bool = field(
        default=False,
        metadata={"help": "advtd only: use A_t = -JSD_t (bounded ∈[-ln2,0]) as the advantage instead "
                  "of -KL (unbounded). Naturally no heavy tail/overshoot. Unsigned; pair with EMA-V "
                  "(td_alpha>0) if you want signed advantages."},
    )
    rlvr_coef: float = field(
        default=0.0,
        metadata={"help": "RLVR (v1): weight of the correctness policy-gradient term added to the JSD "
                  "loss. L = L_JSD - rlvr_coef·mean_t[(R-baseline)·logπ_S(a_t)]. R=1{boxed answer correct}. "
                  "0 = off (pure distillation). Try 0.1~1.0."},
    )
    rlvr_baseline: str = field(
        default="batchmean",
        metadata={"help": "RLVR v1 baseline for advantage R-b: 'batchmean' or 'ema'. "
                  "Ignored when rlvr_num_gen>1 (GRPO group baseline used instead)."},
    )
    rlvr_num_gen: int = field(
        default=1,
        metadata={"help": "RLVR v2 (GRPO): K completions per prompt (group size). >1 → group-relative "
                  "advantage (R-mean_K)/(std_K), aligned with grpo_train.py. Effective rows/device = "
                  "per_device_train_batch_size × K, so keep batch small (1-2) when K=4."},
    )
    rlvr_scale_rewards: bool = field(
        default=True,
        metadata={"help": "GRPO: divide group advantage by group std (True) or not (Dr.GRPO-style, False)."},
    )
    rlvr_gamma: float = field(
        default=1.0,
        metadata={"help": "RLVR v3 TD(λ) credit: discount γ for spreading the terminal correctness "
                  "reward over tokens. 1.0 = uniform (GRPO); <1 weights later tokens more."},
    )
    rlvr_lambda: float = field(
        default=1.0,
        metadata={"help": "RLVR v3 TD(λ) credit: λ for the λ-return. 1.0 = uniform; <1 → TD credit shaping."},
    )
    rlvr_td_alpha: float = field(
        default=-1.0,
        metadata={"help": "RLVR v3: EMA-V baseline α for GAE-style credit (<=0 → V=0). >0 gives a "
                  "proper value baseline on the correctness reward."},
    )
    keytoken_frac: float = field(
        default=0.2,
        metadata={
            "help": "ρ for key-token TD(λ) ('entropy_topk'/'gap_topk'): fraction of valid tokens "
            "per sequence kept as 'key/turning' tokens (top-ρ% by the signal). Default 0.2."
        },
    )
    pg_topk_td_on_advantage: bool = field(
        default=False,
        metadata={
            "help": "PG top-k+tail path only (requires --use_tinker_loss + --top_k_loss>0 + --jsd_add_tail). "
            "When True, factor the rich signal into a per-token DETACHED advantage and a differentiable "
            "score, and apply TD(λ)/GRPO-λ to the ADVANTAGE (principled PG credit assignment) instead of "
            "to the advantage·score product. Collapses per-vocab advantage to a per-token scalar."
        },
    )
    avsd: bool = field(
        default=False,
        metadata={
            "help": "AVSD multi-view self-distillation (arxiv:2605.20643): M=3 privileged views "
            "(full solution / partial solution / final answer), reconstruct a gated consensus+residual "
            "teacher target and distill via reverse-KL. Self-contained loss path (ignores PG/JSD flags)."
        },
    )
    avsd_partial_frac: float = field(
        default=0.5, metadata={"help": "AVSD partial-solution view: fraction of the solution lines to keep."}
    )
    pw_opsd: bool = field(
        default=False,
        metadata={"help": "PW-OPSD (arxiv:2605.21606): position-weighted clipped forward-KL. "
        "Multiplies each token's forward-KL by an increasing sigmoid position weight, per-sequence mean. "
        "Use with --beta 0 + --jsd_token_clip; disables TD/adaptive. Self-contained in generalized_jsd_loss."},
    )
    pw_min: float = field(default=0.25, metadata={"help": "PW-OPSD floor weight w_min (Eq.5)."})
    pw_tau: float = field(default=0.30, metadata={"help": "PW-OPSD transition center tau (Eq.5)."})
    pw_s: float = field(default=0.10, metadata={"help": "PW-OPSD steepness s (Eq.5; smaller=sharper)."})


if __name__ == "__main__":
    parser = TrlParser((CustomScriptArguments, GOLDConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()

    ################
    # WandB Run Name & Output Directory
    ################
    # Format learning rate (e.g., 2e-4 -> "2e-4" or 0.0002 -> "2e-4")
    lr_str = f"{training_args.learning_rate:.0e}".replace("e-0", "e-")

    # Get number of processes from environment (set by accelerate launch)
    num_processes = int(os.environ.get("WORLD_SIZE", 1))

    # Calculate effective batch size
    effective_batch_size = (
        training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps * num_processes
    )

    # Use custom run_config if provided, otherwise generate automatic name
    if script_args.run_config:
        full_wandb_run_config = f"{script_args.run_config}_lr{lr_str}_bs{effective_batch_size}"
        # Append run_config to output_dir if it doesn't already end with it
        if not training_args.output_dir.endswith(script_args.run_config):
            from pathlib import Path

            training_args.output_dir = str(Path(training_args.output_dir) / script_args.run_config)
    else:
        # Extract model name from path (e.g., "Qwen3-1.7B" from "Qwen/Qwen3-1.7B")
        model_name = model_args.model_name_or_path.split("/")[-1]

        # Create concise run name
        full_wandb_run_config = (
            f"opsd_{model_name}_"
            f"lr{lr_str}_"
            f"bs{effective_batch_size}_"
            f"tok{training_args.max_completion_length}"
        )

        # Add fixed_teacher to wandb name if enabled
        if script_args.fixed_teacher:
            full_wandb_run_config += "_fixteach"

    is_main_process = os.environ.get("LOCAL_RANK", "0") == "0"
    if is_main_process:
        print(f"\n{'='*80}")
        print("RUN CONFIGURATION")
        print(f"{'='*80}")
        print(f"Run Name: {full_wandb_run_config}")
        print(f"Output Directory: {training_args.output_dir}")
        print(f"{'='*80}\n")

    ################
    # WandB Initialization
    ################
    # Validate fixed_teacher argument
    if script_args.fixed_teacher and not model_args.use_peft:
        raise ValueError(
            "fixed_teacher=True requires use_peft=True. As the fixed teacher is implemented by disabling LoRA adapters."
        )

    # Only initialize wandb on main process (LOCAL_RANK 0 or not set)
    if is_main_process and os.environ.get("WANDB_MODE", "offline").lower() != "disabled":
        wandb.init(
            entity=training_args.wandb_entity,
            project=training_args.wandb_project,
            name=full_wandb_run_config,
            config={
                "model_name": model_args.model_name_or_path,
                "learning_rate": training_args.learning_rate,
                "per_device_train_batch_size": training_args.per_device_train_batch_size,
                "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
                "effective_batch_size": effective_batch_size,
                "num_train_epochs": training_args.num_train_epochs,
                "max_completion_length": training_args.max_completion_length,
                "temperature": training_args.temperature,
                "beta": training_args.beta,
                "lmbda": training_args.lmbda,
                "max_length": training_args.max_length,
                "use_peft": model_args.use_peft,
                "lora_r": model_args.lora_r if model_args.use_peft else None,
                "lora_alpha": model_args.lora_alpha if model_args.use_peft else None,
                "gradient_checkpointing": training_args.gradient_checkpointing,
                "num_processes": num_processes,
                "use_tinker_loss": script_args.use_tinker_loss,
                "fixed_teacher": script_args.fixed_teacher,
                "top_k_loss": script_args.top_k_loss if script_args.top_k_loss > 0 else None,
                "use_ema_teacher": script_args.use_ema_teacher,
                "ema_decay": script_args.ema_decay if script_args.use_ema_teacher else None,
                "td_lambda": script_args.td_lambda if script_args.td_lambda >= 0 else None,
                "td_gamma": script_args.td_gamma if script_args.td_lambda >= 0 else None,
                "td_alpha": script_args.td_alpha if (script_args.td_lambda >= 0 and 0 < script_args.td_alpha < 1) else None,
                "grpo_lambda": script_args.grpo_lambda if 0 <= script_args.grpo_lambda <= 1 else None,
                "jsd_add_tail": script_args.jsd_add_tail,
                "adaptive_lambda_method": (
                    script_args.adaptive_lambda_method
                    if script_args.adaptive_lambda_method not in (None, "none")
                    else None
                ),
                "adaptive_lambda_beta": (
                    script_args.adaptive_lambda_beta
                    if script_args.adaptive_lambda_method not in (None, "none")
                    else None
                ),
            },
        )

    ################
    # Model & Tokenizer
    ################
    import torch

    # Determine dtype - handle both old torch_dtype and new dtype attributes
    if hasattr(model_args, "torch_dtype") and model_args.torch_dtype is not None:
        if isinstance(model_args.torch_dtype, str):
            dtype_map = {
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float16": torch.float16,
                "fp16": torch.float16,
                "float32": torch.float32,
                "fp32": torch.float32,
            }
            model_dtype = dtype_map.get(model_args.torch_dtype.lower(), torch.bfloat16)
        else:
            model_dtype = model_args.torch_dtype
    elif hasattr(model_args, "dtype") and model_args.dtype is not None:
        model_dtype = model_args.dtype
    else:
        model_dtype = torch.bfloat16

    if is_main_process:
        print(f"\n{'='*80}")
        print(f"Loading model with dtype: {model_dtype}")
        print(f"Using attention implementation: {model_args.attn_implementation or 'flash_attention_2'}")
        print(f"{'='*80}\n")

    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation or "flash_attention_2",
        torch_dtype=model_dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
    )
    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        # Passing None would not be treated the same as omitting the argument, so we include it only when valid.
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config

    training_args.model_init_kwargs = model_kwargs

    # No separate teacher model needed - we use the same model with privileged info

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ################
    # Dataset
    ################
    # Load the math dataset with ground truth solutions
    ################
    # Training
    ################
    # Add presence_penalty to training_args so it can be accessed in the trainer
    training_args.presence_penalty = script_args.presence_penalty
    # OPSD produces its own student rollouts and labels in OPSDTrainer.  Newer TRL
    # SFTTrainer otherwise tries to tokenize the raw dataset as supervised
    # prompt/completion data before our collator runs, which is both unnecessary and
    # incompatible with the LIMO prompt/teacher_prompt schema.
    training_args.dataset_kwargs = {
        **(training_args.dataset_kwargs or {}),
        "skip_prepare_dataset": True,
    }

    if script_args.train_dataset_path:
        if not os.path.isfile(script_args.train_dataset_path):
            raise FileNotFoundError(f"Training Parquet was not found: {script_args.train_dataset_path}")
        if is_main_process:
            print(f"Loading local training Parquet: {script_args.train_dataset_path}")
        dataset = load_dataset("parquet", data_files={"train": script_args.train_dataset_path})
        if script_args.eval_dataset_path:
            if is_main_process:
                print(f"Validation is disabled; placeholder path not loaded: {script_args.eval_dataset_path}")
    else:
        dataset = load_dataset("siyanzhao/Openthoughts_math_30k_opsd")
    train_dataset = dataset["train"]
    _relax_peft_torchao_check()

    trainer = OPSDTrainer(
        model=model_args.model_name_or_path,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=None,
        processing_class=tokenizer,
        peft_config=get_peft_config(model_args),
        use_thinking_machines_loss=script_args.use_tinker_loss,
        fixed_teacher=script_args.fixed_teacher,
        reason_first=script_args.reason_first,
        top_k_loss=script_args.top_k_loss if script_args.top_k_loss > 0 else None,
        jsd_token_clip=script_args.jsd_token_clip if script_args.jsd_token_clip > 0 else None,
        use_ema_teacher=script_args.use_ema_teacher,
        ema_decay=script_args.ema_decay,
        student_thinking=script_args.student_thinking,
        teacher_thinking=script_args.teacher_thinking,
        td_lambda=script_args.td_lambda if script_args.td_lambda >= 0 else None,
        td_gamma=script_args.td_gamma,
        td_alpha=script_args.td_alpha if 0 < script_args.td_alpha < 1 else None,
        grpo_lambda=script_args.grpo_lambda if 0 <= script_args.grpo_lambda <= 1 else None,
        jsd_add_tail=script_args.jsd_add_tail,
        adaptive_lambda_method=script_args.adaptive_lambda_method,
        adaptive_lambda_beta=script_args.adaptive_lambda_beta,
        lambda_sign=script_args.lambda_sign,
        eopd_fkl_coef=script_args.eopd_fkl_coef,
        eopd_entropy_threshold=script_args.eopd_entropy_threshold,
        eopd_fkl_topk=script_args.eopd_fkl_topk,
        eopd_fkl_td=script_args.eopd_fkl_td,
        eopd_fkl_beta=script_args.eopd_fkl_beta,
        eopd_use_jsd=script_args.eopd_use_jsd,
        pg_signed_jsd=script_args.pg_signed_jsd,
        pg_adv_clip=script_args.pg_adv_clip if script_args.pg_adv_clip > 0 else None,
        pg_adv_norm=script_args.pg_adv_norm,
        pg_adv_jsd=script_args.pg_adv_jsd,
        rlvr_coef=script_args.rlvr_coef,
        rlvr_baseline=script_args.rlvr_baseline,
        rlvr_num_gen=script_args.rlvr_num_gen,
        rlvr_scale_rewards=script_args.rlvr_scale_rewards,
        rlvr_gamma=script_args.rlvr_gamma,
        rlvr_lambda=script_args.rlvr_lambda,
        rlvr_td_alpha=script_args.rlvr_td_alpha if script_args.rlvr_td_alpha > 0 else None,
        keytoken_frac=script_args.keytoken_frac,
        jsd_global_scale=script_args.jsd_global_scale,
        normalize_td_weights=script_args.normalize_td_weights,
        pg_fkl_td_coef=script_args.pg_fkl_td_coef,
        pg_fkl_td_topk=script_args.pg_fkl_td_topk,
        pg_topk_td_on_advantage=script_args.pg_topk_td_on_advantage,
        avsd=script_args.avsd,
        avsd_partial_frac=script_args.avsd_partial_frac,
        pw_opsd=script_args.pw_opsd,
        pw_min=script_args.pw_min,
        pw_tau=script_args.pw_tau,
        pw_s=script_args.pw_s,
    )

    if training_args.eval_strategy != "no":
        generation_config = GenerationConfig(
            max_new_tokens=training_args.max_completion_length,
            do_sample=True,
            temperature=training_args.temperature,
        )
        completions_callback = LogCompletionsCallback(trainer, generation_config, num_prompts=8)
        trainer.add_callback(completions_callback)

    # Resume from a checkpoint when --resume_from_checkpoint is set (path or True).
    # HF Trainer.train() does NOT auto-read the TrainingArguments field, so pass it explicitly.
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint or None)

    trainer.save_model(training_args.output_dir)
