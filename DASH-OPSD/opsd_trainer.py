# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import os
import random
import textwrap
import warnings
from collections import defaultdict, deque
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from accelerate import PartialState
from accelerate.utils import DistributedType, broadcast_object_list, gather_object, is_peft_model
from datasets import Dataset, IterableDataset
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers.data.data_collator import DataCollator
from transformers.feature_extraction_utils import FeatureExtractionMixin
from transformers.generation.configuration_utils import GenerationConfig
from transformers.image_processing_utils import BaseImageProcessor
from transformers.integrations.integration_utils import is_wandb_available
from transformers.modeling_utils import PreTrainedModel
from transformers.processing_utils import ProcessorMixin
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.trainer_callback import TrainerCallback, TrainerControl, TrainerState
from transformers.trainer_utils import EvalPrediction
from transformers.utils import (
    is_flash_attn_2_available,
    is_liger_kernel_available,
    is_peft_available,
    is_rich_available,
)

from trl.data_utils import is_conversational, maybe_convert_to_chatml, pack_dataset, truncate_dataset
from trl.extras.profiling import profiling_decorator
from trl.extras.vllm_client import VLLMClient
from trl.import_utils import is_vllm_available
from trl.models import prepare_deepspeed
from trl.models.utils import unwrap_model_for_generation
from trl.trainer.sft_trainer import SFTTrainer
from trl.trainer.utils import (
    DataCollatorForChatML,
    disable_dropout_in_model,
    empty_cache,
    ensure_master_addr_port,
    pad,
)
from trl.experimental.gold.gold_config import GOLDConfig
from data_collator import SelfDistillationDataCollator


if is_peft_available():
    from peft import PeftConfig

if is_wandb_available():
    import wandb

if is_vllm_available():
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams

if is_rich_available():
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text


class EMAUpdateCallback(TrainerCallback):
    """Update EMA teacher weights after each optimizer step."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        # Only update when the optimizer actually stepped (end of a gradient accumulation cycle)
        if self.trainer.use_ema_teacher and self.trainer.accelerator.sync_gradients:
            self.trainer._update_ema()


class GOLDVLLMSyncCallback(TrainerCallback):
    """Sync the model weights to vLLM after training steps when it's safe to do so."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """Sync weights after training step when DeepSpeed is stable."""
        if (
            self.trainer.use_vllm
            and state.global_step != self.trainer._last_vllm_sync_step
            and state.global_step % self.trainer.vllm_sync_frequency == 0
        ):
            # Check if this is a step where gradients are synchronized
            # This happens at the end of gradient accumulation cycles
            if (
                hasattr(self.trainer.accelerator, "sync_gradients")
                and self.trainer.accelerator.sync_gradients
            ):
                self.trainer._move_model_to_vllm()
                self.trainer._last_vllm_sync_step = state.global_step


class OPSDTrainer(SFTTrainer):
    _tag_names = ["trl", "opsd"]
    _name = "OPSD"

    def __init__(
        self,
        model: PreTrainedModel | nn.Module | str | None = None,
        args: GOLDConfig | None = None,
        data_collator: DataCollator | None = None,  # type: ignore
        train_dataset: Dataset | None = None,
        eval_dataset: Dataset | dict[str, Dataset] | None = None,
        processing_class: (
            PreTrainedTokenizerBase | BaseImageProcessor | FeatureExtractionMixin | ProcessorMixin | None
        ) = None,
        compute_metrics: Callable[[EvalPrediction], dict] | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None),
        preprocess_logits_for_metrics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        peft_config: Optional["PeftConfig"] = None,
        use_thinking_machines_loss: bool = False,
        fixed_teacher: bool = False,
        reason_first: bool = False,
        top_k_loss: int | None = None,
        jsd_token_clip: float | None = None,
        use_ema_teacher: bool = False,
        ema_decay: float = 0.999,
        student_thinking: bool = False,
        teacher_thinking: bool = True,
        td_lambda: float | None = None,
        td_gamma: float = 1.0,
        td_alpha: float | None = None,
        grpo_lambda: float | None = None,
        jsd_add_tail: bool = False,
        adaptive_lambda_method: str | None = None,
        adaptive_lambda_beta: float = 1.0,
        keytoken_frac: float = 0.2,
        lambda_sign: float = -1.0,
        jsd_global_scale: float = 1.0,
        normalize_td_weights: bool = False,
        pg_fkl_td_coef: float = 0.0,
        pg_fkl_td_topk: int = 100,
        pg_topk_td_on_advantage: bool = False,
        eopd_fkl_coef: float = 0.0,
        eopd_entropy_threshold: float = 0.8,
        eopd_fkl_topk: int = 16,
        eopd_fkl_td: bool = True,
        eopd_fkl_beta: float = 5.0,
        eopd_use_jsd: bool = False,
        pg_signed_jsd: bool = False,
        pg_adv_clip: float | None = None,
        pg_adv_norm: bool = False,
        pg_adv_jsd: bool = False,
        rlvr_coef: float = 0.0,
        rlvr_baseline: str = "batchmean",
        rlvr_num_gen: int = 1,
        rlvr_scale_rewards: bool = True,
        rlvr_gamma: float = 1.0,
        rlvr_lambda: float = 1.0,
        rlvr_td_alpha: float | None = None,
        avsd: bool = False,
        avsd_partial_frac: float = 0.5,
        avsd_eps: float = 1e-8,
        pw_opsd: bool = False,
        pw_min: float = 0.25,
        pw_tau: float = 0.30,
        pw_s: float = 0.10,
    ):
        self.model_name_or_path = model if isinstance(model, str) else model.config._name_or_path
        self.model_revision = getattr(args, "student_model_revision", None)
        if isinstance(model, str) and self.model_revision is not None:
            args.model_init_kwargs = args.model_init_kwargs or {}
            args.model_init_kwargs.setdefault("revision", self.model_revision)

        # Custom data collator for self-distillation
        if data_collator is None:
            data_collator = SelfDistillationDataCollator(
                tokenizer=processing_class,
                max_length=args.max_length,
                reason_first=reason_first,
                student_thinking=student_thinking,
                teacher_thinking=teacher_thinking,
                avsd=avsd,
                avsd_partial_frac=avsd_partial_frac,
            )

        super().__init__(
            model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
            peft_config=peft_config,
        )

        if args.disable_dropout:
            disable_dropout_in_model(self.model)

        self.lmbda = args.lmbda
        self.beta = args.beta
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.seq_kd = args.seq_kd
        self.use_thinking_machines_loss = use_thinking_machines_loss
        self.fixed_teacher = fixed_teacher
        self.reason_first = reason_first
        self.top_k_loss = top_k_loss
        self.jsd_token_clip = jsd_token_clip
        self.use_ema_teacher = use_ema_teacher
        self.ema_decay = ema_decay
        self._ema_params = None  # lazily initialized on first optimizer step
        # SDPO-style top-k+tail JSD: keep absolute log-probs at top-k positions (relative
        # to full V), append a single "tail" bucket = log(1 - Σ p_topk). Preserves full
        # distribution information density (K+1 vs OPSD legacy K with renormalization).
        self.jsd_add_tail = jsd_add_tail
        # GRPO-λ style backward log-prob eligibility trace (arxiv:2510.00194).
        # When set, per-token signal (JSD on JSD path, advantage on PG path) is multiplied
        # by w_i = Σ_{k≤i} λ^{i-k} · |log π_student(y_k)| (forward scan over sampled tokens),
        # then per-sample normalized so loss scale matches vanilla.
        self.grpo_lambda = grpo_lambda
        # TD(λ) credit assignment. None disables; value in [0,1] enables.
        # td_alpha is None  → V_t = 0 baseline.
        # td_alpha in (0,1) → V_t is an EMA over forward rewards (full Section 3 pipeline:
        #                     EMA-V → TD-error → GAE-style advantage). V is detached so this
        #                     reduces variance for the PG path without biasing JSD-path gradients.
        self.td_lambda = td_lambda
        self.td_gamma = td_gamma
        self.td_alpha = td_alpha
        # PG top-k+tail path only: when True, factor the rich signal into a per-token
        # DETACHED advantage and a differentiable score, and apply TD(λ)/GRPO-λ to the
        # ADVANTAGE (principled PG credit assignment) instead of to the advantage·score
        # product. Collapses the per-vocab advantage to a per-token scalar.
        self.pg_topk_td_on_advantage = pg_topk_td_on_advantage
        # EOPD (arxiv:2603.07079): add α·I[H_te>τ]·forward-KL(top-k) on high-teacher-entropy
        # tokens, on top of the PG (reverse-KL) base. coef=0 disables (default).
        self.eopd_fkl_coef = eopd_fkl_coef
        self.eopd_entropy_threshold = eopd_entropy_threshold
        self.eopd_fkl_topk = eopd_fkl_topk
        # Apply TD(λ) credit assignment to the EOPD forward-KL per-token signal (uses the
        # same td_lambda/td_gamma/td_alpha; gap-adaptive λ derived from the FKL magnitude).
        self.eopd_fkl_td = eopd_fkl_td
        self.eopd_fkl_beta = eopd_fkl_beta
        # EOPD add-on divergence: JSD (symmetric) instead of forward-KL when True.
        self.eopd_use_jsd = eopd_use_jsd
        # PG base advantage = sign(logπ_T(x_t)−logπ_S(x_t)) · JSD_t  (signed-JSD PG),
        # gap-adaptive TD(λ), loss = −Â_t·logπ_S(x_t). Mode-seeking base to complement
        # the high-entropy mode-covering add-on.
        self.pg_signed_jsd = pg_signed_jsd
        # advtd advantage clip: clamp the per-token advantage_t (=-KL ≤ 0) to [-pg_adv_clip, 0]
        # BEFORE TD(λ), mirroring the main configuration's jsd_token_clip=0.05. Caps the KL-magnitude weight on
        # high-divergence (style) tokens so they don't dominate / overshoot. None/<=0 = off.
        self.pg_adv_clip = pg_adv_clip
        # advtd advantage normalize: per-sequence standardize advantage_t (=-KL) over valid tokens
        # → (A-mean)/std. Centers it (becomes SIGNED, GRPO-style) and unit-variance, taming the
        # heavy KL tail relative to the bulk WITHOUT discarding it (unlike clip). Before adaptive-λ/TD.
        self.pg_adv_norm = pg_adv_norm
        # advtd advantage = -JSD_t instead of -KL: JSD ∈ [0, ln2] is naturally BOUNDED → no heavy
        # tail / overshoot. Unsigned (direction still via dense score_t; pair with EMA-V for signs).
        self.pg_adv_jsd = pg_adv_jsd
        # RLVR (v1): add a correctness-reward policy-gradient term to the JSD loss.
        #   L = L_JSD  -  rlvr_coef · mean_t[ (R - baseline) · logπ_S(a_t^sampled) ]
        # R = 1{final boxed answer correct}. v1: batch-mean baseline, uniform advantage (γ=λ=1,
        # i.e. REINFORCE-with-baseline / RFT-adjacent — NOT group-relative GRPO). 0 = off.
        self.rlvr_coef = rlvr_coef
        self.rlvr_baseline = rlvr_baseline
        # RLVR v2 (GRPO-aligned): rlvr_num_gen = K completions per prompt (group);
        # advantage = (R - group_mean)/(group_std+eps) if rlvr_scale_rewards else (R - group_mean),
        # matching TRL GRPOTrainer / grpo_train.py. K=1 → falls back to v1 batch-mean baseline.
        self.rlvr_num_gen = rlvr_num_gen
        self.rlvr_scale_rewards = rlvr_scale_rewards
        # RLVR v3 (TD(λ) credit assignment of the TERMINAL correctness reward, our TD idea):
        # place group-advantage A_i at the last token, run λ-return → per-token Â_t. With V=0
        # (rlvr_td_alpha=None) and γ,λ<1 this exponentially weights later tokens; γ=λ=1 → uniform
        # (=v2 GRPO). rlvr_td_alpha>0 uses the EMA-V baseline for a proper GAE-style credit.
        self.rlvr_gamma = rlvr_gamma
        self.rlvr_lambda = rlvr_lambda
        self.rlvr_td_alpha = rlvr_td_alpha
        # AVSD multi-view self-distillation (arxiv:2605.20643): M=3 privileged views, reconstruct a
        # gated consensus+residual teacher target, distill via reverse-KL. Independent of the PG/JSD
        # paths above — takes its own branch in compute_loss.
        self.avsd = avsd
        self.avsd_partial_frac = avsd_partial_frac
        self.avsd_eps = avsd_eps
        # PW-OPSD (arxiv:2605.21606): position-weighted clipped forward-KL (no TD/adaptive).
        self.pw_opsd = pw_opsd
        self.pw_min = pw_min
        self.pw_tau = pw_tau
        self.pw_s = pw_s
        # Adaptive gates: per-token λ driven by entropy or gap. Only active on the
        # JSD path and only when td_lambda is enabled (>=0); replaces the scalar λ in the GAE scan.
        self.adaptive_lambda_method = (
            adaptive_lambda_method if adaptive_lambda_method not in (None, "none") else None
        )
        self.adaptive_lambda_beta = adaptive_lambda_beta
        self.keytoken_frac = keytoken_frac
        self.lambda_sign = lambda_sign
        # JSD scale-matching controls (disentangle token-reweighting structure from overall
        # loss/gradient-scale inflation). jsd_global_scale: α·L_JSD scale-matched baseline.
        # normalize_td_weights: divide TD loss by detach(m_loss) → keep structure, match scale.
        self.jsd_global_scale = jsd_global_scale
        self.normalize_td_weights = normalize_td_weights
        # PG-FKL-TD add-on: single-token PG with advantage = adaptive-gap TD(λ)(forward-KL top-k),
        # added to the dense-JSD anchor. coef=0 disables.
        self.pg_fkl_td_coef = pg_fkl_td_coef
        self.pg_fkl_td_topk = pg_fkl_td_topk
        _valid_adaptive = ("entropy", "gap", "entropy_topk", "gap_topk", "soft_or")
        if self.adaptive_lambda_method is not None:
            if self.adaptive_lambda_method not in _valid_adaptive:
                raise ValueError(
                    f"adaptive_lambda_method must be one of {_valid_adaptive}, got "
                    f"{self.adaptive_lambda_method!r}."
                )
            if self.td_lambda is None:
                raise ValueError(
                    "adaptive_lambda_method requires TD(λ) enabled (--td_lambda >= 0); "
                    "the adaptive/key-token λ builds on the GAE scan."
                )
            _is_topk = self.adaptive_lambda_method.endswith("_topk")
            # Adaptive λ on the PG path is supported through the advtd route
            # (--pg_topk_td_on_advantage) OR the signed-JSD route (--pg_signed_jsd),
            # and only the soft methods ('entropy'/'gap'); the key-token (_topk)
            # variants are JSD-only for now.
            _pg_adaptive_ok = (pg_topk_td_on_advantage or pg_signed_jsd) and not _is_topk
            if use_thinking_machines_loss and not _pg_adaptive_ok:
                raise ValueError(
                    "Adaptive gates on the PG path require --pg_topk_td_on_advantage "
                    "or --pg_signed_jsd, and a soft method ('entropy'/'gap'); "
                    "the JSD path supports all methods. "
                    f"Got use_tinker_loss with method={self.adaptive_lambda_method!r}, "
                    f"pg_topk_td_on_advantage={pg_topk_td_on_advantage}."
                )
            print(f"\n{'='*80}")
            print("ADAPTIVE GATES ENABLED" + ("  [key-token variant]" if _is_topk else ""))
            print(f"  method = {self.adaptive_lambda_method}  beta = {self.adaptive_lambda_beta}")
            if _is_topk:
                print(f"  keytoken_frac (top-ρ%) = {self.keytoken_frac}  "
                      f"(full-λ propagation, signal kept only at key tokens)")
            print(f"  base td_lambda = {self.td_lambda}")
            print(f"{'='*80}\n")

        # Validate fixed_teacher option
        if self.fixed_teacher and peft_config is None:
            raise ValueError(
                "fixed_teacher=True requires a PEFT config (use_peft=True). "
                "The fixed teacher is implemented by disabling LoRA adapters during teacher forward passes."
            )

        if self.use_ema_teacher and self.fixed_teacher:
            raise ValueError(
                "use_ema_teacher=True and fixed_teacher=True are mutually exclusive teacher strategies."
            )

        if self.use_ema_teacher:
            self.add_callback(EMAUpdateCallback(self))
            print(f"\n{'='*80}")
            print("EMA TEACHER MODE ENABLED")
            print(f"EMA decay: {self.ema_decay}")
            print("Teacher is an exponential moving average of the student weights.")
            print("EMA parameters are initialized on the first optimizer step.")
            print(f"{'='*80}\n")

        if self.fixed_teacher:
            print(f"\n{'='*80}")
            print("FIXED TEACHER MODE ENABLED")
            print("Teacher will use the initial policy (base model without LoRA adapters)")
            print("Student will update with LoRA adapters")
            print(f"{'='*80}\n")

        if self.reason_first:
            print(f"\n{'='*80}")
            print("REASON FIRST MODE ENABLED")
            print("Teacher will first reason about the privileged solution, then evaluate student's response")
            print(f"{'='*80}\n")

        # Track per-step loss statistics for on/off-policy batches (used in logging)
        self._on_policy_loss_total = 0.0
        self._off_policy_loss_total = 0.0
        self._on_policy_step_equiv = 0.0
        self._off_policy_step_equiv = 0.0

        self.use_transformers_paged = args.use_transformers_paged or False

        # Track generation outputs for saving
        self._generation_outputs_buffer = []
        self._generation_save_frequency = 5  # Save every 5 steps

        self.generation_config = GenerationConfig(
            max_new_tokens=args.max_completion_length,
            temperature=args.temperature,
            top_p=args.top_p,
            do_sample=True,
            top_k=args.top_k,
            pad_token_id=self.processing_class.pad_token_id,
            use_cache=True,
        )
        if (
            hasattr(self.model.generation_config, "eos_token_id")
            and self.model.generation_config.eos_token_id is not None
        ):
            self.generation_config.eos_token_id = self.model.generation_config.eos_token_id

        # Generation config for reasoning phase (when reason_first=True)
        max_reasoning_length = getattr(args, "max_reasoning_length", 4096)
        self.reasoning_generation_config = GenerationConfig(
            max_new_tokens=max_reasoning_length,
            temperature=args.temperature,
            top_p=args.top_p,
            do_sample=True,
            top_k=args.top_k,
            pad_token_id=self.processing_class.pad_token_id,
            use_cache=True,
        )
        if (
            hasattr(self.model.generation_config, "eos_token_id")
            and self.model.generation_config.eos_token_id is not None
        ):
            self.reasoning_generation_config.eos_token_id = self.model.generation_config.eos_token_id

        # Initialize the metrics
        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        self._total_train_tokens = 0
        self.log_completions = args.log_completions
        self.log_completion_steps = args.log_completions_steps
        self.wandb_log_unique_prompts = args.wandb_log_unique_prompts
        self.num_completions_to_print = args.num_completions_to_print
        # maxlen is set to the total number of forward passes per step. This value of `maxlen` ensures we log only the
        # final optimization step.
        maxlen = self.accelerator.num_processes * args.per_device_train_batch_size * args.steps_per_generation
        self._textual_logs = {
            "prompt": deque(maxlen=maxlen),
            "completion": deque(maxlen=maxlen),
            "rewards": defaultdict(lambda: deque(maxlen=maxlen)),
            "advantages": deque(maxlen=maxlen),
        }

        self.use_vllm = args.use_vllm
        if self.use_vllm:
            if not is_vllm_available():
                raise ImportError(
                    "vLLM is not available and use_vllm is set to True. Please install vLLM with "
                    "`pip install vllm` to use it."
                )
            self.vllm_mode = args.vllm_mode
            self.vllm_tensor_parallel_size = args.vllm_tensor_parallel_size
            self.vllm_gpu_memory_utilization = args.vllm_gpu_memory_utilization
            self.vllm_enable_sleep_mode = args.vllm_enable_sleep_mode
            if self.vllm_mode == "server":
                if self.accelerator.is_main_process:
                    self.vllm_client = VLLMClient(
                        host=args.vllm_server_host,
                        server_port=args.vllm_server_port,
                        connection_timeout=args.vllm_server_timeout,
                    )
                    self.vllm_client.init_communicator()
            elif self.vllm_mode == "colocate":
                student_model_name_or_path = self.model_name_or_path

                # Make sure tensor_parallel_size divides world size evenly
                if not self.accelerator.num_processes % self.vllm_tensor_parallel_size == 0:
                    raise ValueError(
                        f"vllm_tensor_parallel_size ({self.vllm_tensor_parallel_size}) must divide world size "
                        f"({self.accelerator.num_processes}) evenly."
                    )

                if self.vllm_tensor_parallel_size > 1:
                    # Create subgroups of ranks for TP
                    self.vllm_tp_group, _ = torch.distributed.new_subgroups_by_enumeration(
                        [
                            list(
                                range(
                                    i * self.vllm_tensor_parallel_size,
                                    (i + 1) * self.vllm_tensor_parallel_size,
                                )
                            )
                            for i in range(self.accelerator.num_processes // self.vllm_tensor_parallel_size)
                        ]
                    )

                # vLLM requires the environment variables to be set for distributed training.
                os.environ["RANK"] = str(self.accelerator.process_index)
                os.environ["LOCAL_RANK"] = str(self.accelerator.local_process_index)
                os.environ["WORLD_SIZE"] = str(self.accelerator.num_processes)
                ensure_master_addr_port()

                self.vllm_engine = LLM(
                    model=student_model_name_or_path,
                    revision=self.model_revision,
                    tensor_parallel_size=self.vllm_tensor_parallel_size,
                    gpu_memory_utilization=self.vllm_gpu_memory_utilization,
                    max_num_seqs=self.args.per_device_train_batch_size
                    * self.args.gradient_accumulation_steps,
                    max_model_len=args.max_length,
                    distributed_executor_backend="external_launcher",
                    # Feed identical seed for tp groups to ensure sampling results are the same across workers
                    seed=self.accelerator.process_index // self.vllm_tensor_parallel_size,
                    enable_sleep_mode=self.vllm_enable_sleep_mode,
                )

                if self.vllm_enable_sleep_mode:
                    self.vllm_engine.sleep(level=2)

                # When using vLLM, the main process is responsible for loading the model weights. This can cause process
                # desynchronization and seems to lead to DeepSpeed hanging during initialization. To prevent this, we
                # synchronize all processes after vLLM has been fully initialized.
                self.accelerator.wait_for_everyone()
            else:
                raise ValueError(f"Unknown vllm_mode: {self.vllm_mode}")
            self.vllm_guided_decoding_regex = args.vllm_guided_decoding_regex
            self.vllm_sync_frequency = args.vllm_sync_frequency
            self._last_vllm_sync_step = -1

            self.add_callback(GOLDVLLMSyncCallback(self))

    def _set_signature_columns_if_needed(self):
        super()._set_signature_columns_if_needed()
        required_columns = [
            "problem",
            "solution",
            "Answer",   # ground-truth final answer, for RLVR correctness reward
            "prompt",
            "teacher_prompt",
            "reward_model",
        ]
        if self._signature_columns is None:
            self._signature_columns = required_columns
        else:
            for column in required_columns:
                if column not in self._signature_columns:
                    self._signature_columns.append(column)

    @staticmethod
    def _pg_topk_tail_logps(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        top_k: int,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shared top-k+tail log-prob building blocks for the PG-form losses.

        Selects teacher's top-k tokens, gathers both models' absolute log-probs at
        those positions (normalized over the FULL vocab via logsumexp), and appends a
        single tail bucket = log(1 - Σ p_topk) so the K+1 entries form a complete
        distribution.

        Args:
            student_logits / teacher_logits: [B, T, V]
            top_k:       K (vocab size of top-k mode); K+1 includes the tail bucket
            temperature: softmax temperature applied to both before log_softmax

        Returns:
            (teacher_prob_full, student_logp_full, teacher_logp_full) — each [B, T, K+1].
            teacher_prob_full and teacher_logp_full are DETACHED; student_logp_full
            carries the gradient pathway.
        """
        K = top_k
        # Top-k by teacher logits
        _, top_k_idx = torch.topk(teacher_logits, k=K, dim=-1)
        # Partition functions (over full V)
        student_logZ = torch.logsumexp(student_logits / temperature, dim=-1, keepdim=True)
        teacher_logZ = torch.logsumexp(teacher_logits / temperature, dim=-1, keepdim=True)
        # Gather + absolute log-probs (relative to full V distribution)
        student_logp_topk = (torch.gather(student_logits, dim=-1, index=top_k_idx) / temperature) - student_logZ
        teacher_logp_topk = (torch.gather(teacher_logits, dim=-1, index=top_k_idx) / temperature) - teacher_logZ
        # Tail bucket via log(1 - Σ p_topk), numerically stable
        def _append_tail(lp: torch.Tensor) -> torch.Tensor:
            log_s = torch.logsumexp(lp, dim=-1, keepdim=True).clamp(max=-1e-7)
            return torch.cat([lp, torch.log(-torch.expm1(log_s))], dim=-1)

        student_logp_full = _append_tail(student_logp_topk)
        teacher_logp_full = _append_tail(teacher_logp_topk).detach()
        teacher_prob_full = torch.exp(teacher_logp_full)  # π_T(v), detached IS weight
        return teacher_prob_full, student_logp_full, teacher_logp_full

    @staticmethod
    def _pg_topk_tail_per_token_loss(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        top_k: int,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """True PG-form per-token loss with top-k+tail rich signal.

        L_t = Σ_v π_T(v) · (log π_S(v) - log π_T(v)).detach() · log π_S(v)

        - π_T(v): teacher's IS weight (detached)
        - (log_ratio_v).detach(): per-vocab signed advantage (detached scalar per v)
        - log π_S(v): differentiable gradient pathway (K+1 dims)

        Generalises SDPO sampled-token PG (one-hot teacher → 1-position sum)
        to a K+1 weighted expectation over teacher's top-k + tail bucket.

        Args:
            student_logits / teacher_logits: [B, T, V]
            top_k:       K (vocab size of top-k mode); K+1 includes the tail bucket
            temperature: softmax temperature applied to both before log_softmax

        Returns:
            per_token_loss: [B, T] — caller multiplies by mask and reduces.
        """
        teacher_prob_full, student_logp_full, teacher_logp_full = OPSDTrainer._pg_topk_tail_logps(
            student_logits, teacher_logits, top_k, temperature
        )
        # PG-form: IS-weighted, detached advantage, gradient only through student log-probs
        log_ratio_v = (student_logp_full - teacher_logp_full).detach()
        return (teacher_prob_full * log_ratio_v * student_logp_full).sum(dim=-1)

    @staticmethod
    def _pg_topk_tail_adv_and_score(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        top_k: int,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Split the top-k+tail PG signal into a per-token DETACHED advantage and a
        differentiable score, so TD(λ) / GRPO-λ can credit-assign the ADVANTAGE (the
        principled PG form) instead of the advantage·score product.

            advantage_t = Σ_v π_T(v) · (log π_S(v) - log π_T(v))   (detached)  = -KL(π_T‖π_S)_t
            score_t     = Σ_v π_T(v) ·  log π_S(v)                 (differentiable)

        The principled PG loss is then  Â_t · score_t  with  Â_t = TD(λ)(advantage_t).
        NOTE: this collapses the per-vocab advantage of `_pg_topk_tail_per_token_loss`
        to a per-token scalar (required to run a per-token λ-return over the time axis);
        the per-vocab advantage weighting is the accepted tradeoff for proper temporal
        credit assignment.

        Also returns the per-token student entropy over the top-k+tail buckets, used to
        drive adaptive λ ('entropy' mode) on the PG path.

        Returns:
            (advantage_t, score_t, student_entropy_t) — each [B, T]. advantage_t and
            student_entropy_t are DETACHED (signals, not grad paths); score_t is differentiable.
        """
        if top_k is None or top_k <= 0:
            # FULL-VOCAB path: no top-k gather / tail bucket — Σ over the entire vocab,
            # exactly like the JSD/forward-KL path. student carries grad; teacher detached.
            student_logp_full = F.log_softmax(student_logits / temperature, dim=-1)
            teacher_logp_full = F.log_softmax(teacher_logits / temperature, dim=-1).detach()
            teacher_prob_full = teacher_logp_full.exp()
        else:
            teacher_prob_full, student_logp_full, teacher_logp_full = OPSDTrainer._pg_topk_tail_logps(
                student_logits, teacher_logits, top_k, temperature
            )
        advantage_t = (teacher_prob_full * (student_logp_full - teacher_logp_full)).sum(dim=-1).detach()
        score_t = (teacher_prob_full * student_logp_full).sum(dim=-1)
        student_entropy_t = -(student_logp_full.exp() * student_logp_full).sum(dim=-1).detach()
        return advantage_t, score_t, student_entropy_t

    @staticmethod
    def _grpo_lambda_weight(log_probs_sampled, mask, grpo_lambda):
        """Backward eligibility-trace weight from GRPO-λ (arxiv:2510.00194).

        w_i = Σ_{k=0}^{i} λ^{i-k} · NLL(y_k),  NLL = -log π_student(y_k|y_<k) ≥ 0.

        Computed by forward scan (over t) with detached log-probs: trace stays a pure
        weighting signal — gradients flow only through the per-token JSD / advantage
        that this weight multiplies, not through the trace itself.

        Per-sample normalized so mean(w * mask) / sum(mask) = 1 ⇒ loss scale unchanged
        relative to vanilla, only the within-sequence reweighting changes.

        Args:
            log_probs_sampled: [B, T] student log π at sampled token (≤ 0). Will be detached.
            mask:              [B, T] float, 1.0 = valid token.
            grpo_lambda:       λ ∈ [0, 1].

        Returns:
            w: [B, T] non-negative weight, zero at padding.
        """
        nll = (-log_probs_sampled.detach()) * mask  # [B, T] ≥ 0
        B, T = nll.shape
        w_list: list[torch.Tensor] = [None] * T  # type: ignore[list-item]
        prev = torch.zeros(B, dtype=nll.dtype, device=nll.device)
        for t in range(T):
            w_t = grpo_lambda * prev + nll[..., t]
            w_t = w_t * mask[..., t]
            w_list[t] = w_t
            prev = w_t
        w = torch.stack(w_list, dim=-1)
        # Per-sample normalize: mean over valid positions = 1
        denom = (w * mask).sum(dim=-1, keepdim=True).clamp_min(1e-8)
        num = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return (w * num / denom) * mask

    @staticmethod
    def _td_lambda_advantage(r, mask, td_lambda, td_gamma=1.0, td_alpha=None, lambda_per_token=None):
        """TD(λ) λ-return / GAE-style advantage with optional EMA value baseline.

        Two configurations:
          - td_alpha is None  → V_t = 0.
                                Equivalent to A_t = Σ_k (γλ)^k · r_{t+k}.
          - td_alpha in (0,1) → V is an EMA over forward rewards, detached from the graph:
                                V_{T-1} = 0; V_t = α·r_{t+1} + (1-α)·V_{t+1}  for t < T-1.
                                δ_t = r_t + γ·V_{t+1} - V_t.
                                A_t = δ_t + γλ·A_{t+1}.
        V is always detached so the baseline reduces PG variance without biasing gradients
        through r (for the JSD path, this means gradients are gradient-equivalent to the V=0
        form; the loss value differs only by a detached constant).

        Adaptive λ: when `lambda_per_token` ([B, T], detached, values in (0,1)) is supplied
        it REPLACES the scalar `td_lambda` inside the GAE backward scan at each position:
        A_t = δ_t + γ·λ_t·A_{t+1}. This is the adaptive-gate core change — confident /
        low-entropy positions get a small λ (trust the local teacher-student gap), uncertain /
        high-entropy positions get a large λ (look further downstream). The scalar `td_lambda`
        must still be enabled (>=0) to route through this method; λ_t then overrides it.

        Args:
            r:    [B, T] per-token signal (cost for JSD path, advantage for PG path).
            mask: [B, T] float in {0., 1.}, 1.0 = valid token.
            lambda_per_token: optional [B, T] per-token λ (detached) overriding td_lambda.

        Returns:
            A: [B, T] (zero at padded positions; padded positions do not propagate signal).
        """
        r = r * mask
        B, T = r.shape
        device, dtype = r.device, r.dtype

        # Value baseline V (always detached).
        if td_alpha is None or td_alpha == 0.0:
            V = torch.zeros_like(r)
        else:
            r_det = r.detach()
            V_list: list[torch.Tensor] = [None] * T  # type: ignore[list-item]
            V_next = torch.zeros(B, dtype=dtype, device=device)
            for t in range(T - 1, -1, -1):
                if t == T - 1:
                    V_t = torch.zeros(B, dtype=dtype, device=device)
                else:
                    V_t = td_alpha * r_det[..., t + 1] + (1.0 - td_alpha) * V_next
                    V_t = V_t * mask[..., t + 1]
                V_list[t] = V_t
                V_next = V_t
            V = torch.stack(V_list, dim=-1)

        # TD error δ_t = r_t + γ V_{t+1} - V_t  (V_T = 0 by zero-padding the shift)
        V_next_shift = torch.cat([V[..., 1:], torch.zeros_like(V[..., :1])], dim=-1)
        delta = (r + td_gamma * V_next_shift - V) * mask

        # GAE backward scan: A_t = δ_t + γ·λ_t·A_{t+1}
        # λ_t is the per-token adaptive λ when provided (detached), else the scalar td_lambda.
        if lambda_per_token is not None:
            lam = lambda_per_token.detach() * mask
        A_list: list[torch.Tensor] = [None] * T  # type: ignore[list-item]
        A_next = torch.zeros(B, dtype=dtype, device=device)
        for t in range(T - 1, -1, -1):
            lam_t = lam[..., t] if lambda_per_token is not None else td_lambda
            A_t = delta[..., t] + td_gamma * lam_t * A_next
            A_list[t] = A_t
            A_next = A_t * mask[..., t]
        return torch.stack(A_list, dim=-1)

    @staticmethod
    def _compute_adaptive_lambda(signal, mask, method, beta, lambda_sign=-1.0):
        """Per-token adaptive gate λ ∈ (0,1).

        Centers a per-position `signal` by its per-sequence mean over valid tokens, then maps
        through a sigmoid. Two drivers:
          - "entropy": λ_i = σ(β·(H_i - H_mean)).  High-entropy (uncertain) positions → large λ
                       (propagate more downstream credit); confident positions → small λ.
          - "gap":     λ_i = σ(-β·(gap_i - gap_mean)). Large local teacher-student gap → small λ
                       (trust the local signal); small gap → large λ (defer to downstream).

        Args:
            signal: [B, T] per-token entropy (entropy mode) or per-token JSD gap (gap mode).
            mask:   [B, T] float in {0.,1.}, 1.0 = valid token.
            method: "entropy" | "gap".
            beta:   adaptive sharpness β >= 0.

        Returns:
            lambda_per_token: [B, T] in (0,1), zeroed at padding. Detached (a weight, not a grad path).
        """
        signal = signal.detach()
        denom = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean = (signal * mask).sum(dim=-1, keepdim=True) / denom
        centered = (signal - mean) * mask
        if method == "entropy":
            lam = torch.sigmoid(beta * centered)
        elif method == "gap":
            # lambda_sign=-1 (default): small gap → large λ (defer downstream, GET credit) = standard.
            # lambda_sign=+1: INVERTED (small gap → small λ, no credit) — causal control that the
            # gain comes specifically from boosting small-gap tokens' advantage via downstream credit.
            lam = torch.sigmoid(lambda_sign * beta * centered)
        else:
            raise ValueError(f"Unknown adaptive_lambda_method: {method!r} (expected 'entropy' or 'gap').")
        return lam * mask

    @staticmethod
    def _soft_or_lambda(student_log_probs, jsd_pt, mask, beta, lambda_sign=-1.0, eps=1e-8):
        """Two-axis Soft-OR adaptive λ (Q3-aware), JSD path.

        Combines the student-confidence axis and the teacher-student divergence axis
        via a noisy-OR, so a token is 'important' if it is uncertain OR divergent —
        which surfaces the Q3 'confident-but-disagrees' tokens that entropy-only misses:
          h_t = -Σ_v P_S(v) log P_S(v) / log(V)     normalized student entropy ∈ [0,1]
          δ_t = jsd_pt                               per-token JSD (divergence axis)
          ĥ, δ̂  = min-max over VALID tokens (global, TIP-aligned)
          s_t   = 1 - (1-ĥ)(1-δ̂)                     noisy-OR: high if either axis high
          λ_t   = σ(lambda_sign · β · (s_t - s̄))     lambda_sign=-1 → high-s → small λ

        Fully detached (a weight, not a grad path). Returns [B, T], zeroed at padding.
        """
        with torch.no_grad():
            m = mask.bool()
            V = student_log_probs.size(-1)
            slp = student_log_probs.detach()
            p = slp.exp()
            h = -(p * slp).sum(dim=-1) / math.log(V)  # [B, T] ∈ [0,1]

            def minmax(x):
                xv = x[m]
                if xv.numel() == 0:
                    return torch.zeros_like(x)
                lo, hi = xv.min(), xv.max()
                return (x - lo) / (hi - lo + eps)

            h_hat = minmax(h)
            d_hat = minmax(jsd_pt.detach())
            s = 1.0 - (1.0 - h_hat) * (1.0 - d_hat)
            s_bar = s[m].mean() if m.any() else s.mean()
            lam = torch.sigmoid(lambda_sign * beta * (s - s_bar))
            return lam * mask

    @staticmethod
    def _topk_key_mask(signal, mask, frac):
        """Per-sequence top-`frac` binary 'key/turning-token' mask (key-token selector).

        For each sequence, marks the top ceil(frac · n_valid) positions by `signal` (among
        valid tokens) as key tokens (1.0), the rest 0.0. These are the sparse pivot/decision
        tokens that will RECEIVE the credit-assigned signal in the key-token TD(λ) variant.

        Args:
            signal: [B, T] per-token score (entropy or gap). Detached.
            mask:   [B, T] float in {0.,1.}, 1.0 = valid token.
            frac:   fraction ρ in (0,1] of valid tokens to keep per sequence.

        Returns:
            key: [B, T] in {0.,1.}, 1.0 at the top-ρ% positions per sequence.
        """
        signal = signal.detach()
        B, T = signal.shape
        neg_inf = torch.finfo(signal.dtype).min
        masked_sig = torch.where(mask > 0, signal, torch.full_like(signal, neg_inf))
        key = torch.zeros_like(mask)
        for b in range(B):
            n_valid = int(mask[b].sum().item())
            if n_valid == 0:
                continue
            k = int(frac * n_valid + 0.9999)  # ceil
            k = max(1, min(k, n_valid))
            idx = torch.topk(masked_sig[b], k).indices
            key[b, idx] = 1.0
        return key * mask

    @staticmethod
    def _position_weight(mask, w_min=0.25, tau=0.30, s=0.10):
        """PW-OPSD (arxiv:2605.21606 Eq.5) oriented within-sequence position weight.

        w_{i,t} = w_min + (1-w_min)*sigmoid((r_{i,t}-tau)/s),  r_{i,t} = (t-0.5)/L_i
        Increasing sigmoid of normalized position: early tokens floor at w_min, late -> 1.
        t = rank among VALID tokens (mask cumsum); L_i = valid count. Detached, zeroed at pad.
        """
        pos = mask.cumsum(dim=-1)
        L = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        r = (pos - 0.5) / L
        w = w_min + (1.0 - w_min) * torch.sigmoid((r - tau) / s)
        return (w * mask).detach()

    @staticmethod
    def generalized_jsd_loss(
        student_logits,
        teacher_logits,
        labels=None,
        beta=0.5,
        temperature=1.0,
        reduction="batchmean",
        logits_are_probs=False,
        top_k=None,
        token_clip=None,
        td_lambda: float | None = None,
        td_gamma: float = 1.0,
        td_alpha: float | None = None,
        per_token_weight=None,
        jsd_add_tail: bool = False,
        adaptive_lambda_method: str | None = None,
        adaptive_lambda_beta: float = 1.0,
        keytoken_frac: float = 0.2,
        lambda_sign: float = -1.0,
        metrics_sink: dict | None = None,
        jsd_global_scale: float = 1.0,
        normalize_td_weights: bool = False,
        pw_opsd: bool = False,
        pw_min: float = 0.25,
        pw_tau: float = 0.30,
        pw_s: float = 0.10,
    ):
        """
        Compute the generalized Jensen-Shannon Divergence loss for knowledge distillation using F.kl_div. See Eq. (1)
        of https://huggingface.co/papers/2306.13649 for the definition.

        Args:
            student_logits:
                Tensor of shape (batch_size, sequence_length, vocab_size)
            teacher_logits:
                Tensor of shape (batch_size, sequence_length, vocab_size)
            labels:
                Tensor of shape (batch_size, sequence_length) with -100 for padding tokens to ignore when computing
                loss
            beta:
                Interpolation coefficient between 0 and 1 (default: 0.5)
            temperature:
                Softmax temperature (default: 1.0)
            reduction:
                Specifies the reduction to apply to the output (default: 'batchmean')
            top_k:
                If set, restricts the loss to only the top-k tokens of the teacher distribution. Both student and
                teacher distributions are renormalized over these k tokens before computing JSD. This reduces memory
                and focuses distillation on the teacher's most probable tokens. (default: None = full vocabulary)
            token_clip:
                if set, clips per-token divergence values to this maximum before reduction. Prevents style tokens from dominating the gradient signal over math tokens.

        Returns:
            loss: Scalar tensor with the generalized JSD loss
        """

        if logits_are_probs:
            student_log_probs = torch.log(student_logits.clamp_min(1e-8))
            teacher_log_probs = torch.log(teacher_logits.clamp_min(1e-8))
        else:
            # Apply temperature scaling to logits before computing probabilities
            student_logits = student_logits / temperature
            teacher_logits = teacher_logits / temperature

            if top_k is not None and top_k > 0:
                # Restrict to top-k tokens of the teacher distribution.
                # Shape: [batch, seq_len, top_k]
                _, top_k_indices = torch.topk(teacher_logits, k=top_k, dim=-1)
                student_logits_topk = torch.gather(student_logits, dim=-1, index=top_k_indices)
                teacher_logits_topk = torch.gather(teacher_logits, dim=-1, index=top_k_indices)

                if jsd_add_tail:
                    # SDPO-style (arxiv:2601.20802 self-distill): keep ABSOLUTE log-probs
                    # (relative to full V) and append a single "tail" bucket for the residual mass.
                    # log p_i = logits_i - logsumexp(logits_full),  tail = log(1 - Σ p_topk).
                    # log(1 - exp(x)) computed as log(-expm1(x)) for numerical stability.
                    student_logZ = torch.logsumexp(student_logits, dim=-1, keepdim=True)
                    teacher_logZ = torch.logsumexp(teacher_logits, dim=-1, keepdim=True)
                    student_log_probs_topk = student_logits_topk - student_logZ
                    teacher_log_probs_topk = teacher_logits_topk - teacher_logZ

                    def _append_tail(lp: torch.Tensor) -> torch.Tensor:
                        log_s = torch.logsumexp(lp, dim=-1, keepdim=True).clamp(max=-1e-7)
                        tail_log = torch.log(-torch.expm1(log_s))
                        return torch.cat([lp, tail_log], dim=-1)

                    student_log_probs = _append_tail(student_log_probs_topk)
                    teacher_log_probs = _append_tail(teacher_log_probs_topk)
                else:
                    # Legacy OPSD top-k: renormalize over top-k only (drops tail mass).
                    student_log_probs = F.log_softmax(student_logits_topk, dim=-1)
                    teacher_log_probs = F.log_softmax(teacher_logits_topk, dim=-1)
            else:
                # Full vocab path
                student_log_probs = F.log_softmax(student_logits, dim=-1)
                teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)

        if beta == 0:
            jsd = F.kl_div(student_log_probs, teacher_log_probs, reduction="none", log_target=True)
        elif beta == 1:
            jsd = F.kl_div(teacher_log_probs, student_log_probs, reduction="none", log_target=True)
        else:
            # Compute the log of the mixture distribution
            # log(a + b) = log(exp(log(a)) + exp(log(b))) -> for mixture
            beta = torch.tensor(beta, dtype=student_log_probs.dtype, device=student_log_probs.device)
            # logaddexp avoids materializing the [2, B, T, V] stack that torch.stack+logsumexp
            # would (a ~5GB full-vocab spike at BS=4) — same result, much lower peak memory.
            mixture_log_probs = torch.logaddexp(
                student_log_probs + torch.log1p(-beta),
                teacher_log_probs + torch.log(beta),
            )

            # Compute KL divergences using F.kl_div
            # PyTorch differs from the standard mathematical definition, so the order of the probability distributions is swapped compared to that defined in the paper.
            kl_teacher = F.kl_div(mixture_log_probs, teacher_log_probs, reduction="none", log_target=True)
            kl_student = F.kl_div(mixture_log_probs, student_log_probs, reduction="none", log_target=True)

            # Compute the Generalized Jensen-Shannon Divergence
            jsd = beta * kl_teacher + (1 - beta) * kl_student

        # Per-token clipping: cap each token's divergence value
        if token_clip is not None:
            jsd = jsd.clamp(max=token_clip)

        # Log the OPD gap (per-token distillation divergence, training-consistent: clipped, not floored)
        # for BOTH the vanilla and the TD paths, before any reduction/early-return. Two views:
        #   opd_gap_batch_mean : mean over ALL valid tokens in the batch (token-pooled)
        #   opd_gap_seq_mean   : mean of per-sequence mean gaps (each sequence weighted equally)
        if metrics_sink is not None:
            with torch.no_grad():
                _gp = jsd.sum(dim=-1)                                         # [B,T] per-token gap
                _m = (labels != -100).to(_gp.dtype) if labels is not None else torch.ones_like(_gp)
                metrics_sink["opd_gap_batch_mean"] = ((_gp * _m).sum() / _m.sum().clamp_min(1.0)).item()
                _seq = (_gp * _m).sum(dim=-1) / _m.sum(dim=-1).clamp_min(1.0)  # [B] per-seq mean gap
                metrics_sink["opd_gap_seq_mean"] = _seq.mean().item()

        # PW-OPSD (arxiv:2605.21606): position-weighted clipped forward-KL. Multiply each token's
        # (clipped) forward-KL by an increasing position weight w_t, then per-sequence mean (Eq.6).
        # Use with beta=0 (forward-KL) + token_clip; no TD/adaptive.
        if pw_opsd:
            jsd_pt = jsd.sum(dim=-1)
            mask = (labels != -100).to(jsd_pt.dtype) if labels is not None else torch.ones_like(jsd_pt)
            w = OPSDTrainer._position_weight(mask, pw_min, pw_tau, pw_s)
            num = (w * jsd_pt * mask).sum(dim=-1)           # [B] weighted sum per sequence
            Lseq = mask.sum(dim=-1).clamp_min(1.0)          # [B] valid-token count
            if metrics_sink is not None:
                with torch.no_grad():
                    metrics_sink["pw_weight_mean"] = ((w * mask).sum() / mask.sum().clamp_min(1.0)).item()
            return (num / Lseq).mean() * jsd_global_scale

        # GRPO-λ weighting path: pre-aggregate to per-token JSD then weight by w_i, then mean.
        # Mutually exclusive with TD(λ) path; if both somehow set, GRPO-λ wins here (TD-λ skipped).
        if per_token_weight is not None:
            jsd_pt = jsd.sum(dim=-1)
            if labels is not None:
                mask = (labels != -100).to(jsd_pt.dtype)
            else:
                mask = torch.ones_like(jsd_pt)
            valid = mask.sum().clamp_min(1.0)
            return (per_token_weight * jsd_pt * mask).sum() / valid

        # TD(λ) credit assignment on per-token JSD.
        # Treats jsd_t as the per-token "distillation reward"; routes through
        # _td_lambda_advantage to get A_t, then averages over valid tokens.
        # With detached V baseline, A_t differs from the V=0 form only by a detached
        # constant — gradient identical, loss value smoothed/centered.
        if td_lambda is not None:
            jsd_pt = jsd.sum(dim=-1)  # [B, T]
            if labels is not None:
                mask = (labels != -100).to(jsd_pt.dtype)
            else:
                mask = torch.ones_like(jsd_pt)

            # Key-token TD(λ): propagate downstream credit with CONSTANT λ
            # (so credit flows across all tokens, including non-key ones), then KEEP the
            # credit-assigned signal only at the sparse top-ρ% "turning/key" tokens. Trains
            # only the pivot tokens, each carrying full downstream credit. Normalized by the
            # number of key tokens so the per-key-token gradient scale stays sensible.
            if adaptive_lambda_method in ("entropy_topk", "gap_topk"):
                if adaptive_lambda_method == "entropy_topk":
                    p = student_log_probs.exp()
                    signal = -(p * student_log_probs).sum(dim=-1)
                    del p
                else:  # gap_topk
                    signal = jsd_pt
                key = OPSDTrainer._topk_key_mask(signal, mask, keytoken_frac)
                A_full = OPSDTrainer._td_lambda_advantage(
                    jsd_pt, mask, td_lambda=td_lambda, td_gamma=td_gamma, td_alpha=td_alpha
                )  # constant-λ full propagation (credit crosses non-key tokens)
                A = A_full * key  # keep signal only at key tokens
                if metrics_sink is not None:
                    with torch.no_grad():
                        metrics_sink["keytoken_frac_actual"] = (
                            key.sum() / mask.sum().clamp_min(1.0)
                        ).item()
                valid = key.sum().clamp_min(1.0)  # normalize by # key tokens
                return (A * mask).sum() / valid

            # Adaptive gates: compute a per-token λ from entropy or gap.
            lambda_per_token = None
            if adaptive_lambda_method not in (None, "none"):
                if adaptive_lambda_method == "soft_or":
                    # Two-axis Soft-OR: student entropy OR teacher-student divergence.
                    lambda_per_token = OPSDTrainer._soft_or_lambda(
                        student_log_probs, jsd_pt, mask, adaptive_lambda_beta, lambda_sign
                    )
                else:
                    if adaptive_lambda_method == "entropy":
                        # Top-k (or full-vocab) approximate Shannon entropy of the student
                        # distribution at each position; student_log_probs is [B, T, K(+1)|V].
                        p = student_log_probs.exp()
                        signal = -(p * student_log_probs).sum(dim=-1)  # [B, T]
                        del p
                    elif adaptive_lambda_method == "gap":
                        signal = jsd_pt  # per-token teacher-student gap magnitude
                    else:
                        raise ValueError(
                            f"Unknown adaptive_lambda_method: {adaptive_lambda_method!r}."
                        )
                    lambda_per_token = OPSDTrainer._compute_adaptive_lambda(
                        signal, mask, adaptive_lambda_method, adaptive_lambda_beta,
                        lambda_sign=lambda_sign,
                    )
                if metrics_sink is not None:
                    with torch.no_grad():
                        valid_n = mask.sum().clamp_min(1.0)
                        lm = (lambda_per_token * mask).sum() / valid_n
                        lv = ((lambda_per_token - lm) ** 2 * mask).sum() / valid_n
                        masked_lam = lambda_per_token[mask > 0]
                        metrics_sink["adaptive_lambda_mean"] = lm.item()
                        metrics_sink["adaptive_lambda_std"] = lv.clamp_min(0).sqrt().item()
                        if masked_lam.numel() > 0:
                            metrics_sink["adaptive_lambda_min"] = masked_lam.min().item()
                            metrics_sink["adaptive_lambda_max"] = masked_lam.max().item()
                        # Fraction of positions assigned a "large" λ (> 0.5).
                        metrics_sink["adaptive_lambda_frac_high"] = (
                            (masked_lam > 0.5).float().mean().item() if masked_lam.numel() > 0 else 0.0
                        )

            A = OPSDTrainer._td_lambda_advantage(
                jsd_pt, mask, td_lambda=td_lambda, td_gamma=td_gamma, td_alpha=td_alpha,
                lambda_per_token=lambda_per_token,
            )
            valid = mask.sum().clamp_min(1.0)
            loss_td = (A * mask).sum() / valid

            # Scale-matching control (see JSD-scale doc): TD(λ) is a deterministic per-token
            # reweighting L = Σ w_j·jsd_j with effective weight w_j = Σ_{t≤j}(γλ)^{j-t} ≥ 1, so it
            # BOTH reshapes relative token weights AND inflates the overall gradient scale by ~c̄.
            # We compute the mean effective weight c̄ EXACTLY by running the SAME TD recursion on an
            # all-ones signal: Σ_t A_t(1) = Σ_j w_j, so c̄ = Σ_t A_t(1)/valid. This is robust (≥1,
            # sign-independent) — unlike Σ A/Σ jsd, whose denominator ≈ 0 under token_clip because
            # per-token jsd has clipped-positive + unclipped-negative elements that nearly cancel.
            with torch.no_grad():
                # td_alpha=None (V=0) on purpose: the GRADIENT weight w_j=Σ(γλ)^{j-t} is
                # V-independent (the EMA baseline is detached, so it never enters the gradient).
                # Using V=0 here gives exactly the mean gradient-weight, correct even for EMA-V runs.
                A_ones = OPSDTrainer._td_lambda_advantage(
                    mask, mask, td_lambda=td_lambda, td_gamma=td_gamma, td_alpha=None,
                    lambda_per_token=lambda_per_token,
                )
                cbar = ((A_ones * mask).sum() / valid).clamp_min(1e-6)
            if metrics_sink is not None:
                metrics_sink["jsd_scale_cbar"] = cbar.item()  # α for the scale-matched baseline
            # normalize_td_weights: divide by detach(c̄) → mean effective weight becomes 1, i.e.
            # keep the RELATIVE per-token structure but pull the overall scale back to vanilla JSD.
            if normalize_td_weights:
                loss_td = loss_td / cbar
            return loss_td

        # Masking
        if labels is not None:
            mask = labels != -100
            jsd = jsd[mask]

        # Apply reduction. jsd_global_scale (default 1.0) uniformly scales the vanilla-JSD loss —
        # used to build a Loss-Scale-Matched JSD baseline (α·L_JSD) that has the same overall
        # loss/gradient budget as the TD method but NO token-level reweighting structure.
        if reduction == "batchmean":
            out = jsd.sum() / mask.sum() if labels is not None else jsd.sum() / jsd.size(0)
        elif reduction == "sum":
            out = jsd.sum()
        elif reduction == "mean":
            out = jsd.mean()
        else:
            return jsd * jsd_global_scale
        return out * jsd_global_scale

    def _update_ema(self):
        """Update EMA parameters after an optimizer step.

        On the very first call this lazily initializes the EMA state as an exact copy of the
        current (trainable) model parameters, then returns without applying a decay step.
        Subsequent calls apply: ema = decay * ema + (1 - decay) * student.

        Only trainable parameters are tracked (i.e. LoRA adapter weights for PEFT models,
        or all parameters for full fine-tuning).

        ZeRO-3 note: with ZeRO-3 each rank only holds a shard of every parameter.
        We use `deepspeed.zero.GatheredParameters` (read-only, modifier_rank=None) so that
        every rank sees the full parameter tensor when snapshotting / updating the EMA.
        The EMA tensors are therefore full-sized copies, which is also required by
        `_ema_teacher_context` when it swaps the gathered student weights with EMA values.
        """
        decay = self.ema_decay
        unwrapped = self.accelerator.unwrap_model(self.model)

        # Detect ZeRO-3 (same pattern used elsewhere in this file)
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3

        if zero_stage_3:
            import deepspeed

            trainable = [(name, param) for name, param in unwrapped.named_parameters() if param.requires_grad]
            params_list = [p for _, p in trainable]

            # modifier_rank=None → read-only gather; original partitions are restored on exit.
            with deepspeed.zero.GatheredParameters(params_list):
                if self._ema_params is None:
                    self._ema_params = {name: param.data.clone().detach() for name, param in trainable}
                    n_tensors = len(self._ema_params)
                    n_params = sum(p.numel() for p in self._ema_params.values())
                    print(
                        f"\nEMA teacher initialized: {n_tensors} tensors, {n_params:,} parameters "
                        f"(decay={decay})"
                    )
                    return  # first call = initialization only, no decay update

                for name, param in trainable:
                    if name not in self._ema_params:
                        continue
                    ema = self._ema_params[name]
                    if ema.device != param.data.device:
                        ema = ema.to(param.data.device)
                        self._ema_params[name] = ema
                    ema.mul_(decay).add_(param.data, alpha=1.0 - decay)
        else:
            if self._ema_params is None:
                # Lazy init: snapshot the current weights as the initial EMA state.
                self._ema_params = {
                    name: param.data.clone().detach()
                    for name, param in unwrapped.named_parameters()
                    if param.requires_grad
                }
                n_tensors = len(self._ema_params)
                n_params = sum(p.numel() for p in self._ema_params.values())
                print(
                    f"\nEMA teacher initialized: {n_tensors} tensors, {n_params:,} parameters "
                    f"(decay={decay})"
                )
                return  # first call = initialization only, no decay update

            for name, param in unwrapped.named_parameters():
                if not param.requires_grad or name not in self._ema_params:
                    continue
                ema = self._ema_params[name]
                # Move EMA buffer to the same device as the live param (handles multi-GPU setups)
                if ema.device != param.data.device:
                    ema = ema.to(param.data.device)
                    self._ema_params[name] = ema
                ema.mul_(decay).add_(param.data, alpha=1.0 - decay)

    @contextmanager
    def _ema_teacher_context(self, model):
        """Context manager that temporarily loads EMA weights for the teacher forward pass.

        Swaps `param.data` of every tracked (trainable) parameter with its EMA counterpart,
        runs the body (teacher forward), then restores the student weights unconditionally.
        Safe to use inside `torch.no_grad()`.  If EMA has not been initialized yet (step 0),
        this is a no-op and the current student weights are used instead.

        ZeRO-3 note: direct `param.data` assignment bypasses ZeRO-3's shard lifecycle and
        corrupts its internal state, causing size-mismatch errors during gradient-checkpoint
        recomputation.  When ZeRO-3 is active we therefore wrap the swap inside
        `deepspeed.zero.GatheredParameters` so the parameters are fully materialised on every
        rank before we touch them, and ZeRO-3 re-partitions cleanly when the context exits.
        """
        if self._ema_params is None:
            yield  # EMA not yet initialized; fall back to current weights
            return

        unwrapped = self.accelerator.unwrap_model(model)

        # Detect ZeRO-3 (same pattern used elsewhere in this file)
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3

        if zero_stage_3:
            import deepspeed

            name_to_param = {
                name: param
                for name, param in unwrapped.named_parameters()
                if param.requires_grad and name in self._ema_params
            }
            params_list = list(name_to_param.values())

            # modifier_rank=0 causes ZeRO-3 to re-partition from rank-0's param.data on exit,
            # which will be the restored student weights.
            with deepspeed.zero.GatheredParameters(params_list, modifier_rank=0):
                saved = {}
                for name, param in name_to_param.items():
                    ema = self._ema_params[name]
                    if ema.device != param.data.device:
                        ema = ema.to(param.data.device)
                        self._ema_params[name] = ema
                    saved[name] = param.data.clone()
                    param.data.copy_(ema)
                try:
                    yield
                finally:
                    for name, param in name_to_param.items():
                        if name in saved:
                            param.data.copy_(saved[name])
        else:
            saved = {}
            for name, param in unwrapped.named_parameters():
                if not param.requires_grad or name not in self._ema_params:
                    continue
                ema = self._ema_params[name]
                if ema.device != param.data.device:
                    ema = ema.to(param.data.device)
                    self._ema_params[name] = ema
                saved[name] = param.data
                param.data = ema
            try:
                yield
            finally:
                for name, param in unwrapped.named_parameters():
                    if name in saved:
                        param.data = saved[name]

    @staticmethod
    def _eopd_high_entropy_fkl(student_logits, teacher_logits, response_mask,
                               tau=0.8, topk=16, temperature=1.0):
        """EOPD term: forward-KL on high-teacher-entropy tokens (arxiv:2603.07079).

        Adds  α·I[H_te>τ]·L^FKL  to the PG (reverse-KL) base. Here we return the
        α-less term (caller multiplies by eopd_fkl_coef):

          H_te,t = -Σ_v π_te(v) log π_te(v)                 teacher entropy (nats, full vocab)
          mask_t = I[H_te,t > τ] · response_mask            high-entropy tokens only
          L^FKL_t = Σ_{v∈topk} π̃_te(v)·(log π̃_te(v) - log π_S(v))   (eq. 10; π̃_te renorm over top-k,
                                                                        π_S = student full-vocab prob)
          term   = Σ_t mask_t · L^FKL_t / Σ_t response_mask_t

        Teacher is detached; gradient flows only through the student log-probs.
        Returns (fkl, he_mask, stats):
          fkl:     [B,T] per-token forward-KL (differentiable) — caller may TD(λ)-wrap it;
          he_mask: [B,T] high-entropy × response_mask (for the final masked aggregation);
          stats:   detached diagnostics.
        """
        with torch.no_grad():
            # teacher entropy needs the full-vocab dist, but it's under no_grad and freed.
            t_lp_full = F.log_softmax(teacher_logits.detach() / temperature, dim=-1)
            H_te = -(t_lp_full.exp() * t_lp_full).sum(dim=-1)          # [B,T] nats
            he_mask = (H_te > tau).to(response_mask.dtype) * response_mask
            K = min(topk, teacher_logits.size(-1))
            _, idx = torch.topk(teacher_logits, k=K, dim=-1)
            t_top = torch.gather(t_lp_full, dim=-1, index=idx)        # teacher log π at top-k (full-norm)
            del t_lp_full
            t_top = t_top - torch.logsumexp(t_top, dim=-1, keepdim=True)  # renorm over top-k → log π̃_te
            t_p = t_top.exp()
        # student log-prob at teacher's top-k indices — LEAN: only a logsumexp reduction +
        # gather carry gradient, never materialize the full-vocab [B,T,V] log_softmax.
        s_logZ = torch.logsumexp(student_logits / temperature, dim=-1, keepdim=True)  # [B,T,1]
        s_top = (torch.gather(student_logits, dim=-1, index=idx) / temperature) - s_logZ  # [B,T,K]
        fkl = (t_p * (t_top - s_top)).sum(dim=-1)                      # [B,T] forward KL over top-k
        with torch.no_grad():
            tv = response_mask.sum().clamp_min(1.0)
            stats = {
                "eopd_high_entropy_ratio": (he_mask.sum() / tv).item(),
                "eopd_fkl_raw": ((fkl.detach() * he_mask).sum() / tv).item(),
            }
        return fkl, he_mask, stats

    @staticmethod
    def _per_token_jsd(student_logits, teacher_logits, top_k=None, temperature=1.0):
        """Per-token JSD over teacher top-k (renormalized), differentiable through student.

        JSD_t = ½·KL(π_S‖M) + ½·KL(π_T‖M),  M = ½(π_S+π_T).  Returns [B,T] ≥ 0.
        Teacher detached; gradient flows through student log-probs. Used both as the
        signed-PG advantage magnitude (caller detaches) and as the high-entropy add-on loss.
        """
        s = student_logits / temperature
        t = (teacher_logits / temperature).detach()
        if top_k is not None and top_k > 0 and top_k < s.size(-1):
            _, idx = torch.topk(t, k=top_k, dim=-1)
            s = torch.gather(s, dim=-1, index=idx)
            t = torch.gather(t, dim=-1, index=idx)
        slp = F.log_softmax(s, dim=-1)
        tlp = F.log_softmax(t, dim=-1)
        sp, tp = slp.exp(), tlp.exp()
        m = 0.5 * (sp + tp)
        logm = m.clamp_min(1e-8).log()
        jsd = 0.5 * (sp * (slp - logm)).sum(dim=-1) + 0.5 * (tp * (tlp - logm)).sum(dim=-1)
        return jsd.clamp_min(0.0)

    def _rlvr_pg_term(self, logp_sampled, sampled_token_ids, shifted_labels, ground_truth):
        """RLVR correctness policy-gradient term added to the JSD path.

        R_i = reward_correctness (thinking-aware boxed + math_verify), terminal reward.
        Advantage, broadcast uniformly over tokens (γ=λ=1):
          - v2 GRPO (rlvr_num_gen K>1): group the batch into P groups of K contiguous rows
            (from repeat_interleave in training_step); A = (R - mean_K)/(std_K+eps) if
            rlvr_scale_rewards else (R - mean_K).  ← aligned with grpo_train.py / TRL GRPOTrainer.
          - v1 (K=1): A = R - batchmean (or EMA).
        Returns scalar PG loss -mean_t[A_i · logπ_S(a_t^sampled)] (scaled by rlvr_coef, added to JSD).
        """
        from rlvr_reward import reward_correctness

        # logp_sampled is authoritative for shape [B, T]. Align mask, completions, ground_truth
        # to it defensively (upstream may hand mismatched row/col counts → scatter OOB / broadcast).
        B, Tn = logp_sampled.shape[0], logp_sampled.shape[1]
        mask = (shifted_labels != -100).to(logp_sampled.dtype)  # [Bm, Tm]
        if mask.shape != logp_sampled.shape:
            print(f"[RLVR][warn] shape mismatch: logp{tuple(logp_sampled.shape)} "
                  f"mask{tuple(mask.shape)} sampled{tuple(sampled_token_ids.shape)} "
                  f"gt_len={len(ground_truth) if ground_truth is not None else None}", flush=True)
            _m = torch.zeros_like(logp_sampled)
            r0, c0 = min(mask.shape[0], B), min(mask.shape[1], Tn)
            _m[:r0, :c0] = mask[:r0, :c0]
            mask = _m
        comps = self.processing_class.batch_decode(sampled_token_ids[:B], skip_special_tokens=True)
        gts = list(ground_truth)[:B]
        if len(gts) < B:
            gts = gts + [""] * (B - len(gts))  # pad → reward 0 (never truncate R below B)
        R = torch.tensor(
            reward_correctness(comps, gts),
            device=logp_sampled.device, dtype=logp_sampled.dtype,
        )  # [B] in {0,1}
        K = self.rlvr_num_gen

        if K > 1 and B % K == 0:
            # GRPO group-relative advantage (groups = contiguous K, from repeat_interleave).
            Rg = R.view(B // K, K)
            mean = Rg.mean(dim=1, keepdim=True)
            A = Rg - mean
            if self.rlvr_scale_rewards:
                A = A / (Rg.std(dim=1, keepdim=True) + 1e-6)
            A = A.reshape(B).detach()
            grp_solved = (Rg.max(dim=1).values > 0).float().mean().item()  # frac groups with ≥1 correct
        else:
            # v1: batch-mean (or EMA) baseline.
            if self.rlvr_baseline == "ema":
                cur = R.mean().item()
                prev = getattr(self, "_rlvr_ema", None)
                self._rlvr_ema = cur if prev is None else 0.9 * prev + 0.1 * cur
                b = self._rlvr_ema
            else:
                b = R.mean()
            A = (R - b).detach()
            grp_solved = float("nan")

        # A: [B] per-sequence (trajectory) advantage. Two credit schemes:
        if self.rlvr_gamma >= 1.0 and self.rlvr_lambda >= 1.0 and (self.rlvr_td_alpha is None):
            # v1/v2: uniform broadcast to all tokens (GRPO trajectory-level credit).
            A_t = A.unsqueeze(1)
        else:
            # v3 (TD(λ) credit): terminal reward = A_i at the last valid token, 0 elsewhere;
            # λ-return spreads it back over tokens (later tokens weighted more when γλ<1).
            Tn = logp_sampled.shape[1]
            r_term = torch.zeros_like(logp_sampled)  # [B,T]
            # CAST TO long BEFORE arithmetic: mask is bf16, and Tn-1 (e.g. 1023) is NOT exactly
            # representable in bf16 → it rounds to Tn, so a bf16 clamp lets the index reach Tn (OOB).
            # Integer arithmetic makes clamp(0, Tn-1) exact.
            last_idx = (mask.sum(dim=1).long() - 1).clamp(0, Tn - 1).unsqueeze(1)  # [B,1]
            r_term.scatter_(1, last_idx, A.unsqueeze(1).to(r_term.dtype))
            A_t = self._td_lambda_advantage(
                r_term, mask, td_lambda=self.rlvr_lambda,
                td_gamma=self.rlvr_gamma, td_alpha=self.rlvr_td_alpha,
            ).detach()

        pg = -(A_t * logp_sampled * mask).sum() / mask.sum().clamp_min(1.0)

        self._metrics["train"]["rollout_acc"].append(R.mean().item())
        self._metrics["train"]["rlvr_adv_absmean"].append(A.abs().mean().item())
        if K > 1:
            self._metrics["train"]["rlvr_group_solved"].append(grp_solved)
        return pg

    def _pg_fkl_td_term(self, student_logits, teacher_logits, sampled_token_ids, shifted_labels, topk=100):
        """Single-token PG add-on with advantage Â_t = adaptive-gap TD(λ) of the per-token
        forward-KL over the teacher's top-k (a DETACHED signal). Gradient flows ONLY through the
        sampled-token student log-prob; the anchor stays the dense JSD. This is the "on-policy,
        credit-assigned" distillation PG variant (highest-variance rung of the estimator ladder).

          FKL_t = Σ_{v∈topk} π̃_T(v)·(log π̃_T(v) − log π_S(v))     (π̃_T renorm over teacher top-k)
          λ_t   = adaptive gap λ from FKL_t                          (same β/sign as the main config)
          Â_t   = TD(λ)(FKL_t)  (detached)                           (downstream KL credit)
          pg    = − mean_t[ Â_t · log π_S(a_t^sampled) ]             (a_t^sampled = student rollout)
        """
        temp = self.temperature
        mask = (shifted_labels != -100).to(student_logits.dtype)  # [B,T]
        s_logZ = torch.logsumexp(student_logits / temp, dim=-1, keepdim=True)  # [B,T,1]
        # DIFFERENTIABLE sampled-token log-prob (the only grad path).
        logp_sampled = (
            torch.gather(student_logits, dim=-1, index=sampled_token_ids.unsqueeze(-1)).squeeze(-1) / temp
        ) - s_logZ.squeeze(-1)
        # DETACHED advantage from forward-KL over teacher top-k + adaptive-gap TD(λ).
        with torch.no_grad():
            K = min(topk, teacher_logits.size(-1))
            t_lp_full = F.log_softmax(teacher_logits / temp, dim=-1)
            _, idx = torch.topk(teacher_logits, k=K, dim=-1)
            t_top = torch.gather(t_lp_full, dim=-1, index=idx)
            del t_lp_full
            t_top = t_top - torch.logsumexp(t_top, dim=-1, keepdim=True)  # renorm over top-k → log π̃_T
            t_p = t_top.exp()
            s_top = (torch.gather(student_logits, dim=-1, index=idx) / temp) - s_logZ  # student logp @ teacher top-k
            fkl = (t_p * (t_top - s_top)).sum(dim=-1)  # [B,T] forward-KL ≥ 0
            lam = OPSDTrainer._compute_adaptive_lambda(
                fkl, mask, "gap", self.adaptive_lambda_beta, lambda_sign=self.lambda_sign,
            )
            A = OPSDTrainer._td_lambda_advantage(
                fkl, mask, td_lambda=self.td_lambda, td_gamma=self.td_gamma, td_alpha=self.td_alpha,
                lambda_per_token=lam,
            ).detach()
        self._metrics["train"]["pgfkl_adv_absmean"].append((A * mask).abs().sum().item() / mask.sum().clamp_min(1.0).item())
        return -(A * logp_sampled * mask).sum() / mask.sum().clamp_min(1.0)

    def _avsd_teacher_logprobs(self, model, ids, mask, prompt_len):
        """One teacher forward (LoRA disabled = base model) for a privileged view; return the
        response-token full-vocab log-probs [B, T, V], detached. Frees the logits immediately."""
        if self.fixed_teacher and is_peft_model(model):
            ctx = self.accelerator.unwrap_model(model).disable_adapter()
        else:
            ctx = nullcontext()
        with torch.no_grad(), ctx:
            out = model(input_ids=ids, attention_mask=mask)
            logits = out.logits[:, prompt_len - 1 : -1, :]
            lq = F.log_softmax(logits / self.temperature, dim=-1)
            del out, logits
        empty_cache()
        return lq

    def _compute_avsd_loss(self, model, inputs, student_prompt_len, shifted_labels):
        """AVSD (arxiv:2605.20643): reconstruct a gated consensus+residual teacher target from M=3
        privileged-view teachers on the shared student rollout, then distill via reverse-KL.

        For each view m: q^(m) = softmax(teacher_m logits). Then (all in log-space over the vocab,
        teacher side detached, student p carries the gradient):
          log q̃^G = mean_m log q^(m)            (unnormalized geometric consensus)
          log q^A = logsumexp_m log q^(m) - log M (arithmetic marginal)
          J       = log q^A - log q̃^G  ≥ 0        (cross-view residual)
          Δ^(m)   = log q^(m) - log p,  A^G = mean_m Δ^(m) = log q̃^G - log p
          C       = |A^G| / (mean_m|Δ^(m)| + ε)     (alignment gate ∈[0,1])
          R       = |A^G| / (|A^G| + J + ε)          (magnitude gate ∈[0,1])
          λ       = C·R,   log q* = log_softmax(log q̃^G + λ·J)
        Loss = reverse-KL(p ‖ sg[q*]) averaged over response tokens.
        """
        eps = self.avsd_eps
        # --- student forward (full-vocab log-probs, carries grad) ---
        out_s = model(input_ids=inputs["student_input_ids"], attention_mask=inputs["student_attention_mask"])
        student_logits = out_s.logits[:, student_prompt_len - 1 : -1, :]
        lp = F.log_softmax(student_logits / self.temperature, dim=-1)      # [B,T,V] grad
        del out_s, student_logits
        empty_cache()
        lp_det = lp.detach()

        # --- M teacher views (view0 = full solution, v1 = partial, v2 = final answer) ---
        views = [("teacher_input_ids", "teacher_attention_mask", inputs["teacher_prompt_length"])]
        for k in (1, 2):
            views.append((f"teacher_input_ids_v{k}", f"teacher_attention_mask_v{k}",
                          inputs[f"teacher_prompt_length_v{k}"]))
        lq_list = [self._avsd_teacher_logprobs(model, inputs[a], inputs[b], pl) for (a, b, pl) in views]
        M = len(lq_list)

        # --- pooled targets ---
        lqG = torch.stack(lq_list, 0).mean(0)                              # log q̃^G  [B,T,V]
        lqA = torch.logsumexp(torch.stack(lq_list, 0), 0) - math.log(M)    # log q^A
        J = (lqA - lqG).clamp_min(0.0)                                     # residual ≥0
        AG = lqG - lp_det                                                  # = mean_m Δ^(m)
        mean_abs = torch.stack([(lq - lp_det).abs() for lq in lq_list], 0).mean(0)
        C = AG.abs() / (mean_abs + eps)                                    # alignment ∈[0,1]
        R = AG.abs() / (AG.abs() + J + eps)                                # magnitude ∈[0,1]
        lam = (C * R)                                                      # gate ∈[0,1]
        log_qstar = F.log_softmax(lqG + lam * J, dim=-1).detach()          # reconstructed target
        del lq_list, lqG, lqA, AG, mean_abs, C, R

        # --- reverse-KL(p ‖ q*) over response tokens ---
        p = lp.exp()
        rkl = (p * (lp - log_qstar)).sum(dim=-1)                           # [B,T]
        mask = ((shifted_labels != -100).to(rkl.dtype)
                if shifted_labels is not None else torch.ones_like(rkl))
        loss = (rkl * mask).sum() / mask.sum().clamp_min(1.0)

        # --- metrics: gate-open rate (paper Table 5 ≈21-27%) + mean residual/λ over response tokens ---
        with torch.no_grad():
            pw = p * mask.unsqueeze(-1)                                    # prob mass on response tokens
            denom = pw.sum().clamp_min(1.0)
            self._metrics["train"]["avsd_lambda_mean"].append(((lam * pw).sum() / denom).item())
            self._metrics["train"]["avsd_residual_mean"].append(((J * pw).sum() / denom).item())
            tok_gate = ((lam * p).sum(-1) * mask)                          # per-token expected λ
            self._metrics["train"]["avsd_gate_open"].append(
                ((tok_gate > 0.5).to(rkl.dtype) * mask).sum().item() / mask.sum().clamp_min(1.0).item())
        return loss

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute the self-distillation loss with memory-efficient log-prob extraction.

        Memory optimization: Extract only needed log-probs immediately and free large tensors.
        """
        # Get batch-level prompt lengths
        student_prompt_len = inputs["student_prompt_length"]
        teacher_prompt_len = inputs["teacher_prompt_length"]
        sampled_token_ids = inputs["student_input_ids"][:, student_prompt_len:]
        shifted_labels = inputs["labels"][:, student_prompt_len:]

        # === AVSD multi-view self-distillation (arxiv:2605.20643) ===
        if self.avsd:
            loss = self._compute_avsd_loss(model, inputs, student_prompt_len, shifted_labels)
            if return_outputs:
                class _MO:
                    pass
                mo = _MO(); mo.loss = loss
                return loss, mo
            return loss

        # === STUDENT FORWARD - Extract log-probs immediately ===
        outputs_student = model(
            input_ids=inputs["student_input_ids"],
            attention_mask=inputs["student_attention_mask"],
        )

        # Extract only what we need and convert to log-probs immediately
        student_logits = outputs_student.logits[:, student_prompt_len - 1 : -1, :]

        # When PG path is asked for top-k+tail (SDPO-style richer signal), we keep
        # the full-V student logits so generalized_jsd_loss can do the top-k gather.
        pg_topk_tail_mode = (
            self.use_thinking_machines_loss
            and self.top_k_loss is not None and self.top_k_loss > 0
            and self.jsd_add_tail
        )
        # EOPD high-entropy forward-KL add-on needs full-vocab teacher+student logits.
        eopd_on = self.use_thinking_machines_loss and self.eopd_fkl_coef and self.eopd_fkl_coef > 0
        # advtd needs the full student/teacher logits in BOTH modes: top-k+tail (gather) and
        # full-vocab (top_k_loss=None → Σ over entire vocab, mirroring the main forward-KL path).
        advtd_on = self.use_thinking_machines_loss and self.pg_topk_td_on_advantage
        need_full_logits = eopd_on or self.pg_signed_jsd or advtd_on  # all need full-vocab logits
        if self.use_thinking_machines_loss:
            # For reverse KL, we only need log-probs of sampled tokens
            student_log_probs = F.log_softmax(student_logits / self.temperature, dim=-1)
            student_log_probs_sampled = torch.gather(
                student_log_probs, dim=-1, index=sampled_token_ids.unsqueeze(-1)
            ).squeeze(-1)
            del student_log_probs  # always free the V-sized log_probs
            if pg_topk_tail_mode or need_full_logits:
                # Keep student_logits for top-k+tail JSD and/or EOPD forward-KL below.
                student_logits_for_loss = student_logits
            else:
                del student_logits  # original PG memory-efficient path
        else:
            # For JSD, keep logits (temperature will be applied in generalized_jsd_loss).
            # If GRPO-λ is enabled, also extract student log-probs at sampled tokens for the
            # eligibility trace (detached, only used as weights — no autograd path).
            student_logits_for_loss = student_logits
            if self.grpo_lambda is not None:
                with torch.no_grad():
                    _slp = F.log_softmax(student_logits / self.temperature, dim=-1)
                    student_log_probs_sampled_detached = torch.gather(
                        _slp, dim=-1, index=sampled_token_ids.unsqueeze(-1)
                    ).squeeze(-1)
                    del _slp
            else:
                student_log_probs_sampled_detached = None
            del student_logits

        # Free the full outputs (but keep reference for return_outputs if needed)
        if return_outputs:
            # Create a minimal output object to return (just the loss, no logits)
            class MinimalOutput:
                def __init__(self):
                    self.loss = None

            minimal_output = MinimalOutput()

        del outputs_student
        empty_cache()

        # === TEACHER FORWARD - Extract log-probs immediately ===
        # Choose teacher context based on mode:
        #   use_ema_teacher  → swap in EMA weights temporarily
        #   fixed_teacher    → disable LoRA adapters (base model = initial policy)
        #   default (dynamic)→ no-op, use current student weights
        if self.use_ema_teacher:
            adapter_context = self._ema_teacher_context(model)
        elif self.fixed_teacher and is_peft_model(model):
            adapter_context = self.accelerator.unwrap_model(model).disable_adapter()
        else:
            adapter_context = nullcontext()

        with torch.no_grad(), adapter_context:
            outputs_teacher = model(
                input_ids=inputs["teacher_input_ids"],
                attention_mask=inputs["teacher_attention_mask"],
            )

            teacher_logits = outputs_teacher.logits[:, teacher_prompt_len - 1 : -1, :]

            if self.use_thinking_machines_loss:
                teacher_log_probs = F.log_softmax(teacher_logits / self.temperature, dim=-1)
                teacher_log_probs_sampled = torch.gather(
                    teacher_log_probs, dim=-1, index=sampled_token_ids.unsqueeze(-1)
                ).squeeze(-1)
                del teacher_log_probs
                if pg_topk_tail_mode or need_full_logits:
                    # Keep teacher_logits for top-k+tail JSD and/or EOPD forward-KL below.
                    teacher_logits_for_loss = teacher_logits
                else:
                    del teacher_logits  # original PG memory-efficient path
            else:
                teacher_logits_for_loss = teacher_logits
                del teacher_logits

            del outputs_teacher
            empty_cache()

        # === COMPUTE LOSS with only small tensors ===
        if self.use_thinking_machines_loss:
            # Thinking Machines uses RL-style policy gradient:
            # Advantage = log π_teacher(x) - log π_student(x)
            # Loss = -E[Advantage * log π_student(x)]
            #
            # CRITICAL: advantage must be detached to prevent gradients flowing through it.
            # We want: ∇θ L = -E[A(x) * ∇θ log π_student(x)]
            # NOT: ∇θ L = -E[(T(x) - S(x)) * ∇θ S(x)] where both terms differentiate

            # EOPD add-on: compute the high-entropy forward-KL term NOW (full logits still
            # alive; the sub-forms below consume/free them). Added to the PG base loss at the end.
            eopd_term = None
            if eopd_on:
                eopd_rmask = (
                    (shifted_labels != -100).to(student_logits_for_loss.dtype)
                    if shifted_labels is not None
                    else torch.ones(student_logits_for_loss.shape[:2],
                                    device=student_logits_for_loss.device,
                                    dtype=student_logits_for_loss.dtype)
                )
                fkl_pt, he_mask, eopd_stats = self._eopd_high_entropy_fkl(
                    student_logits_for_loss, teacher_logits_for_loss, eopd_rmask,
                    tau=self.eopd_entropy_threshold, topk=self.eopd_fkl_topk, temperature=self.temperature,
                )
                # add-on divergence: JSD (symmetric) if eopd_use_jsd, else forward-KL.
                signal_pt = (
                    self._per_token_jsd(student_logits_for_loss, teacher_logits_for_loss,
                                        self.eopd_fkl_topk, self.temperature)
                    if self.eopd_use_jsd else fkl_pt
                )
                # TD(λ) on the divergence signal (scan over full response so downstream credit
                # flows; aggregate only on high-entropy tokens). gap-adaptive λ from its magnitude.
                add_signal = signal_pt
                if self.eopd_fkl_td and self.td_lambda is not None:
                    add_lambda = self._compute_adaptive_lambda(
                        signal_pt.detach(), eopd_rmask, "gap", self.eopd_fkl_beta
                    )
                    add_signal = self._td_lambda_advantage(
                        signal_pt, eopd_rmask, td_lambda=self.td_lambda,
                        td_gamma=self.td_gamma, td_alpha=self.td_alpha, lambda_per_token=add_lambda,
                    )
                eopd_term = (add_signal * he_mask).sum() / eopd_rmask.sum().clamp_min(1.0)
                for _k, _v in eopd_stats.items():
                    self._metrics["train"][_k].append(_v)

            if self.pg_signed_jsd:
                # SIGNED-JSD PG advantage: A_t = sign(logπ_T(x_t)−logπ_S(x_t)) · JSD_t.
                # JSD gives a rich low-variance magnitude; the sampled-token log-ratio gives
                # the ± direction (mode-seeking). gap-adaptive TD(λ) on the signed advantage;
                # gradient only through the sampled-token student log-prob.
                jsd_pt = self._per_token_jsd(
                    student_logits_for_loss, teacher_logits_for_loss, self.top_k_loss, self.temperature
                )  # [B,T]
                del student_logits_for_loss, teacher_logits_for_loss
                mask_f = (
                    (shifted_labels != -100).to(jsd_pt.dtype)
                    if shifted_labels is not None else torch.ones_like(jsd_pt)
                )
                sign_t = torch.sign(teacher_log_probs_sampled - student_log_probs_sampled.detach())
                A_t = (sign_t * jsd_pt.detach())                       # signed advantage, detached
                lam = None
                if self.adaptive_lambda_method is not None:
                    lam = self._compute_adaptive_lambda(jsd_pt.detach(), mask_f, "gap", self.adaptive_lambda_beta)
                if self.td_lambda is not None:
                    A_t = self._td_lambda_advantage(
                        A_t, mask_f, td_lambda=self.td_lambda, td_gamma=self.td_gamma,
                        td_alpha=self.td_alpha, lambda_per_token=lam,
                    )
                loss = -(A_t.detach() * student_log_probs_sampled * mask_f).sum() / mask_f.sum().clamp_min(1.0)
                del (student_log_probs_sampled, teacher_log_probs_sampled, jsd_pt, mask_f, A_t, sign_t)

            elif self.pg_topk_td_on_advantage:
                # PRINCIPLED PG credit assignment: split the signal into a per-token DETACHED
                # advantage and a differentiable score, then apply TD(λ)/GRPO-λ to the ADVANTAGE
                # (not the advantage·score product). The credit-assigned Â_t multiplies score_t;
                # gradient flows only through score_t. See `_pg_topk_tail_adv_and_score`.
                # top_k_loss=None → FULL-VOCAB (mirrors the main config); >0 → top-k+tail.
                advantage_t, score_t, student_entropy_t = self._pg_topk_tail_adv_and_score(
                    student_logits_for_loss, teacher_logits_for_loss,
                    top_k=self.top_k_loss, temperature=self.temperature,
                )
                if self.pg_adv_jsd:
                    # Bounded advantage: A_t = -JSD_t (∈[-ln2, 0]). Direction still via dense score_t
                    # (forward-KL); JSD only sets the per-token weight, but bounded → no overshoot.
                    # Computed under no_grad (advantage is detached anyway) so the full-vocab JSD
                    # doesn't build an autograd graph → avoids the OOM spike on top of score_t.
                    with torch.no_grad():
                        jsd_pt = self._per_token_jsd(
                            student_logits_for_loss, teacher_logits_for_loss, self.top_k_loss, self.temperature
                        )
                    advantage_t = (-jsd_pt)   # already no-grad
                    del jsd_pt
                del student_logits_for_loss, teacher_logits_for_loss

                # Log the RAW per-token |advantage|=KL distribution (mean / p90 / p95 / max) so the
                # right pg_adv_clip can be set data-drivenly. Cheap: reductions on a [B,T] tensor.
                with torch.no_grad():
                    _rm = (shifted_labels != -100) if shifted_labels is not None else torch.ones_like(advantage_t, dtype=torch.bool)
                    _kl = (-advantage_t)[_rm]
                    if _kl.numel() > 0:
                        _q = torch.quantile(_kl.float(), torch.tensor([0.90, 0.95, 0.99], device=_kl.device))
                        self._metrics["train"]["advtd_kl_mean"].append(_kl.mean().item())
                        self._metrics["train"]["advtd_kl_p90"].append(_q[0].item())
                        self._metrics["train"]["advtd_kl_p95"].append(_q[1].item())
                        self._metrics["train"]["advtd_kl_p99"].append(_q[2].item())
                        self._metrics["train"]["advtd_kl_max"].append(_kl.max().item())

                # Advantage clip: cap |advantage_t|=KL at pg_adv_clip so
                # high-divergence (style) tokens can't dominate/overshoot. advantage_t ≤ 0,
                # so clamp its lower bound. Applied BEFORE adaptive-λ / TD(λ).
                if self.pg_adv_clip is not None and self.pg_adv_clip > 0:
                    advantage_t = advantage_t.clamp(min=-self.pg_adv_clip)

                mask_f = (
                    (shifted_labels != -100).to(score_t.dtype)
                    if shifted_labels is not None
                    else torch.ones_like(score_t)
                )
                # Advantage normalize (GRPO-style): per-sequence standardize over valid tokens.
                # Centers (→ signed) + unit-variance; tames the heavy KL tail relative to the bulk
                # without discarding the signal. advantage_t is detached, so this stays a weight.
                if self.pg_adv_norm:
                    _cnt = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    _mean = (advantage_t * mask_f).sum(dim=-1, keepdim=True) / _cnt
                    _var = (((advantage_t - _mean) ** 2) * mask_f).sum(dim=-1, keepdim=True) / _cnt
                    advantage_t = ((advantage_t - _mean) / (_var.sqrt() + 1e-6)) * mask_f
                # Adaptive gates on the PG path: per-token λ from the local gap
                # (|advantage| = KL magnitude) or the student entropy over the top-k+tail
                # buckets. Replaces the scalar λ inside the GAE scan (detached weighting).
                lambda_per_token = None
                if self.adaptive_lambda_method is not None:
                    if self.adaptive_lambda_method == "gap":
                        signal = advantage_t.abs()          # large gap → small λ (trust local)
                    elif self.adaptive_lambda_method == "entropy":
                        signal = student_entropy_t          # high entropy → large λ (defer downstream)
                    else:
                        raise ValueError(
                            "PG adaptive λ supports 'entropy'/'gap' only; got "
                            f"{self.adaptive_lambda_method!r}."
                        )
                    lambda_per_token = self._compute_adaptive_lambda(
                        signal, mask_f, self.adaptive_lambda_method, self.adaptive_lambda_beta
                    )
                # Â_t = λ-return over downstream advantages (V detached). advantage_t is
                # already detached, so Â_t stays a pure (detached) weighting signal.
                if self.td_lambda is not None:
                    advantage_t = self._td_lambda_advantage(
                        advantage_t,
                        mask_f,
                        td_lambda=self.td_lambda,
                        td_gamma=self.td_gamma,
                        td_alpha=self.td_alpha,
                        lambda_per_token=lambda_per_token,
                    )
                if self.grpo_lambda is not None:
                    w = self._grpo_lambda_weight(student_log_probs_sampled, mask_f, self.grpo_lambda)
                    advantage_t = advantage_t * w
                    del w
                per_token_loss = advantage_t.detach() * score_t
                loss = (per_token_loss * mask_f).sum() / mask_f.sum().clamp_min(1.0)
                del (student_log_probs_sampled, teacher_log_probs_sampled,
                     per_token_loss, mask_f, advantage_t, score_t, student_entropy_t)

            elif pg_topk_tail_mode:
                # TRUE PG-form with top-k+tail richer signal. NOT JSD-form, NOT going through
                # generalized_jsd_loss. See `_pg_topk_tail_per_token_loss` docstring for the
                # exact formula. Gradient flows only through log π_S(v) (K+1 differentiable
                # log-probs); IS weight π_T(v) and per-vocab advantage log_ratio_v are detached.
                per_token_loss = self._pg_topk_tail_per_token_loss(
                    student_logits_for_loss, teacher_logits_for_loss,
                    top_k=self.top_k_loss, temperature=self.temperature,
                )
                del student_logits_for_loss, teacher_logits_for_loss

                mask_f = (
                    (shifted_labels != -100).to(per_token_loss.dtype)
                    if shifted_labels is not None
                    else torch.ones_like(per_token_loss)
                )
                # Optional TD(λ) forward-GAE wrapping on per-token PG-form loss.
                # r_t = per_token_loss[t], A_t = r_t + γλ·A_{t+1} (V detached).
                # Gradient flows through r_t (which carries the student log-prob gradient).
                if self.td_lambda is not None:
                    per_token_loss = self._td_lambda_advantage(
                        per_token_loss,
                        mask_f,
                        td_lambda=self.td_lambda,
                        td_gamma=self.td_gamma,
                        td_alpha=self.td_alpha,
                    )
                if self.grpo_lambda is not None:
                    w = self._grpo_lambda_weight(student_log_probs_sampled, mask_f, self.grpo_lambda)
                    per_token_loss = per_token_loss * w
                    del w
                loss = (per_token_loss * mask_f).sum() / mask_f.sum().clamp_min(1.0)
                del student_log_probs_sampled, teacher_log_probs_sampled, per_token_loss, mask_f

            else:
                advantage = (teacher_log_probs_sampled - student_log_probs_sampled).detach()

                if self.grpo_lambda is not None:
                    # GRPO-λ on PG path: weight per-token advantage by backward log-prob trace.
                    mask_f = (
                        (shifted_labels != -100).to(advantage.dtype)
                        if shifted_labels is not None
                        else torch.ones_like(advantage)
                    )
                    w = self._grpo_lambda_weight(student_log_probs_sampled, mask_f, self.grpo_lambda)
                    advantage = (advantage * w).detach()
                    loss = -(advantage * student_log_probs_sampled * mask_f).sum() / mask_f.sum().clamp_min(1.0)
                    del student_log_probs_sampled, teacher_log_probs_sampled, advantage, mask_f, w
                elif self.td_lambda is not None:
                    # Credit assignment on the PG path: treat per-token (teacher_logp - student_logp) as
                    # r_t^distill, then run TD(λ) credit assignment so each token's PG signal
                    # also accounts for downstream tokens' teacher-student gap.
                    mask_f = (
                        (shifted_labels != -100).to(advantage.dtype)
                        if shifted_labels is not None
                        else torch.ones_like(advantage)
                    )
                    advantage = self._td_lambda_advantage(
                        advantage,
                        mask_f,
                        td_lambda=self.td_lambda,
                        td_gamma=self.td_gamma,
                        td_alpha=self.td_alpha,
                    )
                    loss = -(advantage * student_log_probs_sampled * mask_f).sum() / mask_f.sum().clamp_min(1.0)
                    del student_log_probs_sampled, teacher_log_probs_sampled, advantage, mask_f
                else:
                    # Apply masking before computing loss
                    if shifted_labels is not None:
                        mask = shifted_labels != -100
                        advantage = advantage[mask]
                        student_log_probs_sampled_masked = student_log_probs_sampled[mask]
                    else:
                        student_log_probs_sampled_masked = student_log_probs_sampled

                    # Policy gradient loss: -advantage * log π_student
                    # Negative because we minimize loss (gradient descent), but want to maximize reward
                    loss = -(advantage * student_log_probs_sampled_masked).mean()

                    del (
                        student_log_probs_sampled,
                        teacher_log_probs_sampled,
                        advantage,
                        student_log_probs_sampled_masked,
                    )

            # EOPD: add α·I[H_te>τ]·forward-KL(top-k) on high-entropy tokens to the PG base.
            if eopd_term is not None:
                loss = loss + self.eopd_fkl_coef * eopd_term
        else:
            # RLVR (v1): gather the DIFFERENTIABLE sampled-token log-prob for the correctness PG
            # term BEFORE generalized_jsd_loss frees the logits. [B,T], carries gradient.
            rlvr_logp = None
            if self.rlvr_coef and self.rlvr_coef > 0 and inputs.get("ground_truth") is not None:
                _slp = F.log_softmax(student_logits_for_loss / self.temperature, dim=-1)
                rlvr_logp = torch.gather(
                    _slp, dim=-1, index=sampled_token_ids.unsqueeze(-1)
                ).squeeze(-1)
                del _slp
            # GRPO-λ pre-compute on JSD path: backward log-prob trace weight, passed in as
            # per_token_weight (multiplies per-token JSD before mean reduction).
            per_token_weight = None
            if self.grpo_lambda is not None and student_log_probs_sampled_detached is not None:
                mask_f = (shifted_labels != -100).to(student_log_probs_sampled_detached.dtype)
                per_token_weight = self._grpo_lambda_weight(
                    student_log_probs_sampled_detached, mask_f, self.grpo_lambda
                )
                del mask_f
            # Adaptive-gate diagnostics are filled in by generalized_jsd_loss and merged
            # into the trainer metrics below (logged to wandb as train/adaptive_lambda_*).
            adaptive_metrics = {}   # always a dict: opd_gap_* (all runs) + adaptive_lambda_* (adaptive runs)
            # Temperature is applied inside generalized_jsd_loss
            loss = self.generalized_jsd_loss(
                student_logits=student_logits_for_loss,
                teacher_logits=teacher_logits_for_loss,
                labels=shifted_labels,
                beta=self.beta,
                temperature=self.temperature,  # Let the function handle temperature
                top_k=self.top_k_loss,
                token_clip=self.jsd_token_clip,
                td_lambda=self.td_lambda,
                td_gamma=self.td_gamma,
                td_alpha=self.td_alpha,
                per_token_weight=per_token_weight,
                jsd_add_tail=self.jsd_add_tail,
                adaptive_lambda_method=self.adaptive_lambda_method,
                adaptive_lambda_beta=self.adaptive_lambda_beta,
                keytoken_frac=self.keytoken_frac,
                lambda_sign=self.lambda_sign,
                metrics_sink=adaptive_metrics,
                jsd_global_scale=self.jsd_global_scale,
                normalize_td_weights=self.normalize_td_weights,
                pw_opsd=self.pw_opsd,
                pw_min=self.pw_min,
                pw_tau=self.pw_tau,
                pw_s=self.pw_s,
            )
            if adaptive_metrics:
                for k, v in adaptive_metrics.items():
                    self._metrics["train"][k].append(v)
            if student_log_probs_sampled_detached is not None:
                del student_log_probs_sampled_detached
            if per_token_weight is not None:
                del per_token_weight
            # PG-FKL-TD add-on: single-token PG, advantage = adaptive-gap TD(λ)(forward-KL top-k).
            # Computed BEFORE the logits are freed; added to the dense-JSD anchor loss.
            if getattr(self, "pg_fkl_td_coef", 0.0) and self.pg_fkl_td_coef > 0:
                pg_fkl = self._pg_fkl_td_term(
                    student_logits_for_loss, teacher_logits_for_loss,
                    sampled_token_ids, shifted_labels, topk=self.pg_fkl_td_topk,
                )
                loss = loss + self.pg_fkl_td_coef * pg_fkl
                del pg_fkl
            del student_logits_for_loss, teacher_logits_for_loss

            # RLVR (v1): add the correctness policy-gradient term to the JSD anchor.
            if rlvr_logp is not None:
                rlvr_pg = self._rlvr_pg_term(
                    rlvr_logp, sampled_token_ids, shifted_labels, inputs["ground_truth"]
                )
                loss = loss + self.rlvr_coef * rlvr_pg
                del rlvr_logp, rlvr_pg

        empty_cache()

        if return_outputs:
            minimal_output.loss = loss
            return (loss, minimal_output)
        else:
            return loss

    def generate_teacher_reasoning(
        self, model, teacher_reasoning_prompts, teacher_reasoning_attention_mask=None
    ):
        """Generate teacher's reasoning about the solution."""
        if self.use_vllm:
            # Use vLLM for fast reasoning generation
            return self._generate_teacher_reasoning_vllm(teacher_reasoning_prompts)
        else:
            # Use transformers generation (slower)
            with torch.no_grad():
                # Temporarily enable KV cache
                original_use_cache = model.config.use_cache
                original_gen_use_cache = self.reasoning_generation_config.use_cache

                model.config.use_cache = True
                self.reasoning_generation_config.use_cache = True

                # If fixed_teacher=True, disable LoRA adapters
                adapter_context = (
                    self.accelerator.unwrap_model(model).disable_adapter()
                    if self.fixed_teacher and is_peft_model(model)
                    else nullcontext()
                )

                try:
                    with adapter_context:
                        reasoning_outputs = model.generate(
                            input_ids=teacher_reasoning_prompts,
                            attention_mask=teacher_reasoning_attention_mask,
                            generation_config=self.reasoning_generation_config,
                            return_dict_in_generate=True,
                            use_cache=True,
                        )
                        reasoning_ids = reasoning_outputs.sequences
                finally:
                    model.config.use_cache = original_use_cache
                    self.reasoning_generation_config.use_cache = original_gen_use_cache

                return reasoning_ids

    def generate_on_policy_outputs(self, model, inputs, generation_config, pad_token_id=None):
        """Generate on-policy outputs from student prompts only."""
        import time

        start_time = time.time()

        # Temporarily enable KV cache for generation if it was disabled for training
        original_use_cache = model.config.use_cache
        original_gen_use_cache = generation_config.use_cache

        model.config.use_cache = True
        generation_config.use_cache = True

        print(f"\n{'='*80}")
        print(f"GENERATION DEBUG INFO:")
        print(f"  Model dtype: {model.dtype}")
        print(f"  Model config use_cache: {model.config.use_cache}")
        print(f"  Attention implementation: {getattr(model.config, '_attn_implementation', 'unknown')}")
        print(f"  Generation config use_cache: {generation_config.use_cache}")
        print(f"  Batch size: {inputs['student_prompts'].shape[0]}")
        print(f"  Prompt length: {inputs['student_prompts'].shape[1]}")
        print(f"  Max new tokens: {generation_config.max_new_tokens}")
        print(f"{'='*80}\n")

        # Generate output with respect to the student prompt only
        try:
            generated_outputs = model.generate(
                input_ids=inputs["student_prompts"],
                attention_mask=inputs.get("student_prompt_attention_mask", None),
                generation_config=generation_config,
                return_dict_in_generate=True,
                use_cache=True,
            )
            # Get the generated token IDs
            generated_tokens = generated_outputs.sequences
        finally:
            # Restore original settings
            model.config.use_cache = original_use_cache
            generation_config.use_cache = original_gen_use_cache

        elapsed_time = time.time() - start_time
        num_prompts = generated_tokens.shape[0]
        total_completion_tokens = generated_tokens.shape[1] - inputs["student_prompts"].shape[1]
        num_tokens = total_completion_tokens * num_prompts
        avg_completion_length = total_completion_tokens
        tokens_per_sec = num_tokens / elapsed_time if elapsed_time > 0 else 0
        print(
            f"generation done - elapsed time: {elapsed_time:.2f}s, prompts: {num_prompts}, total tokens: {num_tokens}, avg length: {avg_completion_length}, speed: {tokens_per_sec:.1f} tok/s"
        )

        new_attention_mask = torch.ones_like(generated_tokens)
        new_labels = generated_tokens.clone()

        if pad_token_id is not None:
            new_labels[new_labels == pad_token_id] = -100
            new_attention_mask[generated_tokens == pad_token_id] = 0

        return generated_tokens, new_attention_mask, new_labels

    @profiling_decorator
    def _generate_on_policy_outputs_vllm(self, inputs, generation_config, pad_token_id=None):
        """Generate on-policy outputs from student prompts using vLLM."""
        import time

        device = self.accelerator.device

        prompts_text_for_vllm = self.processing_class.batch_decode(
            inputs["student_prompts"],
            skip_special_tokens=False,
        )
        # Remove padding token text if it appears, as vLLM expects clean prompts
        if self.processing_class.pad_token:
            prompts_text_for_vllm = [
                p.replace(self.processing_class.pad_token, "") for p in prompts_text_for_vllm
            ]

        # Also decode prompts WITH special tokens for logging
        prompts_text_with_special = self.processing_class.batch_decode(
            inputs["student_prompts"],
            skip_special_tokens=False,
        )

        # system_prompt = "Please reason step by step, and put your final answer within \\boxed{}."
        # target_system_prompt = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
        # prompts_text = [p.replace(target_system_prompt, system_prompt) for p in prompts_text]
        # Add system prompt to prompts

        max_completion_length = generation_config.max_new_tokens
        temperature = generation_config.temperature
        # vLLM uses top_k=-1 for no top_k, transformers uses 0 or None.
        top_k = generation_config.top_k if generation_config.top_k and generation_config.top_k > 0 else -1
        # top_p, repetition_penalty, min_p, presence_penalty are not directly in generation_config, get from trainer args
        top_p = self.args.top_p if hasattr(self.args, "top_p") else 1.0
        repetition_penalty = self.args.repetition_penalty if hasattr(self.args, "repetition_penalty") else 1.0
        min_p = self.args.min_p if hasattr(self.args, "min_p") else 0.0
        presence_penalty = self.args.presence_penalty if hasattr(self.args, "presence_penalty") else 0.0

        # Start timing for vLLM generation
        start_time = time.time()

        if self.vllm_mode == "server":
            all_prompts_text = gather_object(prompts_text_for_vllm)
            if self.accelerator.is_main_process:
                completion_ids = self.vllm_client.generate(
                    prompts=all_prompts_text,
                    n=1,  # In GKD, we generate 1 completion per prompt from student
                    repetition_penalty=repetition_penalty,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    max_tokens=max_completion_length,
                    presence_penalty=presence_penalty,
                    guided_decoding_regex=self.vllm_guided_decoding_regex,
                )
            else:
                completion_ids = [None] * len(all_prompts_text)
            completion_ids = broadcast_object_list(completion_ids, from_process=0)
            process_slice = slice(
                self.accelerator.process_index * len(prompts_text_for_vllm),
                (self.accelerator.process_index + 1) * len(prompts_text_for_vllm),
            )
            completion_ids = completion_ids[process_slice]
        elif self.vllm_mode == "colocate":
            if self.vllm_guided_decoding_regex:
                guided_decoding = GuidedDecodingParams(
                    backend="outlines", regex=self.vllm_guided_decoding_regex
                )
            else:
                guided_decoding = None
            sampling_params = SamplingParams(
                n=1,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                max_tokens=max_completion_length,
                presence_penalty=presence_penalty,
                guided_decoding=guided_decoding,
            )

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                # Gather prompts from all ranks in the TP group and flatten.
                # Each rank starts with its own prompts; after gathering, all ranks see the full group set.
                orig_size = len(prompts_text_for_vllm)
                gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                torch.distributed.all_gather_object(
                    gathered_prompts, prompts_text_for_vllm, group=self.vllm_tp_group
                )
                all_prompts_text = [p for sublist in gathered_prompts for p in sublist]
            else:
                all_prompts_text = prompts_text_for_vllm

            all_outputs = self.vllm_engine.generate(
                all_prompts_text, sampling_params=sampling_params, use_tqdm=False
            )
            completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                # Slice completions for this rank within its TP group.
                # Each rank generates all outputs — we keep only our share.
                local_rank_in_group = torch.distributed.get_rank(group=self.vllm_tp_group)
                tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
                completion_ids = completion_ids[tp_slice]

            if self.vllm_enable_sleep_mode:
                self.vllm_engine.sleep(level=2)
        else:
            raise ValueError(f"Unknown vllm_mode: {self.vllm_mode}")

        # Calculate and print vLLM generation statistics
        elapsed_time = time.time() - start_time
        total_completion_tokens = sum(len(ids) for ids in completion_ids)
        num_prompts = len(completion_ids)
        avg_completion_length = total_completion_tokens / num_prompts if num_prompts > 0 else 0
        tokens_per_sec = total_completion_tokens / elapsed_time if elapsed_time > 0 else 0
        print(
            f"vLLM generation done - elapsed time: {elapsed_time:.2f}s, prompts: {num_prompts}, total tokens: {total_completion_tokens}, avg length: {avg_completion_length:.1f}, speed: {tokens_per_sec:.1f} tok/s"
        )

        # We need to combine prompt and completion for new_input_ids
        # Tokenize prompts again to get prompt_ids on the correct device and format
        # Use prompts_text_for_vllm (without special tokens) for tokenization since vLLM expects clean text
        # Ensure add_special_tokens=False as vLLM typically handles prompts as raw text
        # Calculate max_length for prompts, ensuring it's positive
        prompt_max_length = (
            max(1, self.args.max_length - max_completion_length) if self.args.max_length else None
        )
        prompt_tokenized = self.processing_class(
            prompts_text_for_vllm,
            return_tensors="pt",
            padding="longest",
            truncation=True if prompt_max_length else False,
            max_length=prompt_max_length,
            add_special_tokens=False,
        ).to(device)
        prompt_ids = prompt_tokenized.input_ids

        completion_ids_tensors = [torch.tensor(ids, device=device) for ids in completion_ids]
        # Manually pad/truncate completions to max_completion_length length before using pad function
        padded_completion_ids_list = []
        for completion_tensor in completion_ids_tensors:
            if len(completion_tensor) > max_completion_length:
                # Truncate if longer than max_completion_length
                padded_completion_ids_list.append(completion_tensor[:max_completion_length])
            elif len(completion_tensor) < max_completion_length:
                # Pad if shorter than max_completion_length
                padding_needed = max_completion_length - len(completion_tensor)
                padded_tensor = torch.cat(
                    [
                        completion_tensor,
                        torch.full(
                            (padding_needed,), pad_token_id, device=device, dtype=completion_tensor.dtype
                        ),
                    ]
                )
                padded_completion_ids_list.append(padded_tensor)
            else:
                # Already the right length
                padded_completion_ids_list.append(completion_tensor)

        # Now all tensors are the same length, so we can stack them
        padded_completion_ids = torch.stack(padded_completion_ids_list)

        # Ensure prompt_ids and padded_completion_ids are 2D
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        if padded_completion_ids.ndim == 1:
            padded_completion_ids = padded_completion_ids.unsqueeze(0)

        new_input_ids = torch.cat([prompt_ids, padded_completion_ids], dim=1)

        new_attention_mask = torch.ones_like(new_input_ids, device=device)
        new_labels = new_input_ids.clone()

        if pad_token_id is not None:
            new_labels[new_labels == pad_token_id] = -100
            new_attention_mask[new_input_ids == pad_token_id] = 0

        # Extract completion texts from the generated completion IDs
        completion_texts = []
        for comp_ids in completion_ids:
            completion_text = self.processing_class.decode(comp_ids, skip_special_tokens=False)
            completion_texts.append(completion_text)

        return new_input_ids, new_attention_mask, new_labels, prompts_text_with_special, completion_texts

    def _generate_teacher_reasoning_vllm(
        self, teacher_reasoning_prompts, teacher_reasoning_attention_mask=None
    ):
        """Generate teacher's reasoning using vLLM."""
        import time

        device = self.accelerator.device

        # Decode prompts for vLLM
        prompts_text = self.processing_class.batch_decode(
            teacher_reasoning_prompts,
            skip_special_tokens=True,
        )
        if self.processing_class.pad_token:
            prompts_text = [p.replace(self.processing_class.pad_token, "") for p in prompts_text]

        max_reasoning_length = self.reasoning_generation_config.max_new_tokens
        temperature = self.reasoning_generation_config.temperature
        top_k = (
            self.reasoning_generation_config.top_k
            if self.reasoning_generation_config.top_k and self.reasoning_generation_config.top_k > 0
            else -1
        )
        top_p = self.args.top_p if hasattr(self.args, "top_p") else 1.0

        start_time = time.time()

        if self.vllm_mode == "server":
            all_prompts_text = gather_object(prompts_text)
            if self.accelerator.is_main_process:
                completion_ids = self.vllm_client.generate(
                    prompts=all_prompts_text,
                    n=1,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    max_tokens=max_reasoning_length,
                )
            else:
                completion_ids = [None] * len(all_prompts_text)
            completion_ids = broadcast_object_list(completion_ids, from_process=0)
            process_slice = slice(
                self.accelerator.process_index * len(prompts_text),
                (self.accelerator.process_index + 1) * len(prompts_text),
            )
            completion_ids = completion_ids[process_slice]

        elif self.vllm_mode == "colocate":
            sampling_params = SamplingParams(
                n=1,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_tokens=max_reasoning_length,
            )

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                orig_size = len(prompts_text)
                gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                torch.distributed.all_gather_object(gathered_prompts, prompts_text, group=self.vllm_tp_group)
                all_prompts_text = [p for sublist in gathered_prompts for p in sublist]
            else:
                all_prompts_text = prompts_text

            all_outputs = self.vllm_engine.generate(
                all_prompts_text, sampling_params=sampling_params, use_tqdm=False
            )
            completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                local_rank_in_group = torch.distributed.get_rank(group=self.vllm_tp_group)
                tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
                completion_ids = completion_ids[tp_slice]

            if self.vllm_enable_sleep_mode:
                self.vllm_engine.sleep(level=2)

        elapsed_time = time.time() - start_time
        total_tokens = sum(len(ids) for ids in completion_ids)
        num_prompts = len(completion_ids)
        print(
            f"vLLM teacher reasoning generation done - elapsed: {elapsed_time:.2f}s, prompts: {num_prompts}, tokens: {total_tokens}, speed: {total_tokens/elapsed_time:.1f} tok/s"
        )

        # Combine prompt + completion
        prompt_tokenized = self.processing_class(
            prompts_text,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            add_special_tokens=False,
        ).to(device)
        prompt_ids = prompt_tokenized.input_ids

        completion_ids_tensors = [torch.tensor(ids, device=device) for ids in completion_ids]
        padded_completions = pad(
            completion_ids_tensors, padding_value=self.processing_class.pad_token_id, padding_side="right"
        )

        reasoning_ids = torch.cat([prompt_ids, padded_completions], dim=1)

        return reasoning_ids

    def _sync_fsdp_params_to_vllm(self, module: nn.Module, prefix: str = "", visited=None):
        """Memory-efficient post-order traversal of FSDP modules to extract full parameters and sync with student vLLM."""
        if visited is None:
            visited = set()

        for child_name, child_module in module.named_children():
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            # recurse into the child
            self._sync_fsdp_params_to_vllm(child_module, prefix=child_prefix, visited=visited)

        if isinstance(module, FSDP):
            with FSDP.summon_full_params(module, recurse=False, writeback=False):
                for param_name, param in module.named_parameters():
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    for extra in ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module."):
                        full_name = full_name.replace(extra, "")

                    if full_name in visited:
                        continue  # skip FSDP subtrees already traversed
                    visited.add(full_name)

                    if self.vllm_mode == "server" and self.accelerator.is_main_process:
                        self.vllm_client.update_named_param(full_name, param.data)
                    elif self.vllm_mode == "colocate":
                        llm_model = (
                            self.vllm_engine.llm_engine.model_executor.driver_worker.model_runner.model
                        )
                        llm_model.load_weights([(full_name, param.data)])

    def _move_model_to_vllm(self):
        """Synchronize student model weights to vLLM engine."""
        # For DeepSpeed ZeRO-3 and FSDP, we need to gather all parameters before operations
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3
        if zero_stage_3:
            import deepspeed

            gather_if_zero3 = deepspeed.zero.GatheredParameters
        else:
            gather_if_zero3 = nullcontext

        if self.vllm_mode == "colocate" and self.vllm_enable_sleep_mode:
            empty_cache()
            self.vllm_engine.wake_up(tags=["weights"])

        if is_peft_model(self.model):
            # With PEFT and FSDP/DeepSpeed ZeRO Stage 3, we must gather the full model at once before merging, as
            # merging adapters in a sharded manner is not supported.
            with gather_if_zero3(list(self.model.parameters())):
                self.model.merge_adapter()

                # Update vLLM weights while parameters are gathered
                if self.is_fsdp_enabled:  # note if using FSDP, gather_if_zero3 is nullcontext
                    # Update vLLM weights while parameters are gathered
                    # For PEFT with FSDP we need to use the memory efficient post-order traversal
                    self._sync_fsdp_params_to_vllm(self.model)
                else:
                    # DeepSpeed ZeRO-3 with PEFT
                    for name, param in self.model.named_parameters():
                        # When using PEFT, we need to recover the original parameter name and discard some parameters
                        name = name.removeprefix("base_model.model.").replace(".base_layer", "")
                        if self.model.prefix in name:
                            continue
                        # When module to save, remove its prefix and discard the original module
                        if "original_module" in name:
                            continue
                        name = name.replace("modules_to_save.default.", "")

                        if self.vllm_mode == "server" and self.accelerator.is_main_process:
                            self.vllm_client.update_named_param(name, param.data)
                        elif self.vllm_mode == "colocate":
                            llm_model = (
                                self.vllm_engine.llm_engine.model_executor.driver_worker.model_runner.model
                            )
                            llm_model.load_weights([(name, param.data)])
                # Unmerge adapters while parameters are still gathered
                self.model.unmerge_adapter()
                # Parameters will automatically be repartitioned when exiting the context
        else:
            # For non-PEFT models, simply gather (if needed) and update each parameter individually.
            if self.is_fsdp_enabled:
                # use memory-efficient post-order traversal for FSDP
                self._sync_fsdp_params_to_vllm(self.model)
            else:
                # For DeepSpeed ZeRO-3, gather each parameter individually like GRPO trainer
                for name, param in self.model.named_parameters():
                    with gather_if_zero3([param]):
                        if self.vllm_mode == "server" and self.accelerator.is_main_process:
                            self.vllm_client.update_named_param(name, param.data)
                        elif self.vllm_mode == "colocate":
                            llm_model = (
                                self.vllm_engine.llm_engine.model_executor.driver_worker.model_runner.model
                            )
                            llm_model.load_weights([(name, param.data)])

        # Reset cache on vLLM
        if self.vllm_mode == "server" and self.accelerator.is_main_process:
            self.vllm_client.reset_prefix_cache()
        elif self.vllm_mode == "colocate":
            self.vllm_engine.reset_prefix_cache()

    def _wake_vllm_if_needed(self):
        if self.vllm_mode == "colocate" and self.vllm_enable_sleep_mode:
            empty_cache()
            self.vllm_engine.wake_up(tags=["kv_cache"])

    def _save_generation_outputs(self, step: int):
        """Save generation outputs to disk."""
        if not self.accelerator.is_main_process:
            return

        if len(self._generation_outputs_buffer) == 0:
            return

        import json
        from pathlib import Path

        # Create generations directory in output_dir
        generations_dir = Path(self.args.output_dir) / "generations"
        generations_dir.mkdir(parents=True, exist_ok=True)

        # Save to JSON file
        output_file = generations_dir / f"generations_step_{step}.json"

        output_data = {
            "step": step,
            "num_samples": len(self._generation_outputs_buffer),
            "generations": self._generation_outputs_buffer,
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        print(f"\n{'='*80}")
        print(f"Saved {len(self._generation_outputs_buffer)} generation outputs to:")
        print(f"  {output_file}")
        print(f"{'='*80}\n")

        # Clear buffer after saving
        self._generation_outputs_buffer.clear()

    @profiling_decorator
    def training_step(
        self, model: nn.Module, inputs: dict[str, torch.Tensor | Any], num_items_in_batch: int | None = None
    ) -> torch.Tensor:
        """
        Perform a training step with self-distillation.

        If reason_first=True:
        1. Generate teacher's reasoning about the solution
        2. Append reasoning to teacher prompt
        3. Generate completions from student prompts
        4. Compute JSD loss

        Otherwise:
        1. Generate completions from student prompts
        2. Construct full sequences for both student and teacher with the generation
        3. Compute JSD loss on the generation tokens
        """
        on_policy = True

        # === RLVR/GRPO K-per-prompt (v2) ===
        # Repeat each prompt K times (contiguously) BEFORE generation so vLLM samples K
        # completions per prompt (temp>0). Downstream everything runs on B·K rows; groups are
        # contiguous K → _rlvr_pg_term does group-relative advantage. NOTE: effective rows per
        # device = per_device_train_batch_size × K → keep per_device_train_batch_size small
        # (e.g. 1–2) when K=4 to fit memory.
        if self.rlvr_coef and self.rlvr_coef > 0 and self.rlvr_num_gen > 1:
            K = self.rlvr_num_gen
            for _k in [
                "student_prompts", "student_prompt_attention_mask",
                "student_prompt_lengths_per_example", "teacher_prompts",
                "teacher_prompt_attention_mask", "teacher_reasoning_prompts",
                "teacher_reasoning_attention_mask", "teacher_transition_tokens",
            ]:
                _v = inputs.get(_k)
                if isinstance(_v, torch.Tensor):
                    inputs[_k] = _v.repeat_interleave(K, dim=0)
            if inputs.get("ground_truth") is not None:
                inputs["ground_truth"] = [g for g in inputs["ground_truth"] for _ in range(K)]

        # === REASONING PHASE (if enabled) ===
        if self.reason_first:
            print(f"\n{'='*80}")
            print("REASONING PHASE: Teacher analyzing solution...")
            print(f"{'='*80}\n")

            with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
                # Generate teacher's reasoning
                teacher_reasoning_ids = self.generate_teacher_reasoning(
                    unwrapped_model,
                    inputs["teacher_reasoning_prompts"],
                    inputs.get("teacher_reasoning_attention_mask"),
                )

                # Decode reasoning
                reasoning_prompt_len = inputs["teacher_reasoning_prompt_length"]
                reasoning_completions = teacher_reasoning_ids[:, reasoning_prompt_len:]
                reasoning_texts = self.processing_class.batch_decode(
                    reasoning_completions, skip_special_tokens=True
                )

                # Occasionally print reasoning
                if random.random() < 0.01:
                    print(f"\n{'='*80}")
                    print(f"TEACHER REASONING SAMPLE (Step {self.state.global_step}):")
                    print(f"{'='*80}")
                    sample_idx = random.randint(0, len(reasoning_texts) - 1)
                    print(f"\n{'='*80}")
                    # Decode the prompt from token IDs to text
                    sample_prompt = self.processing_class.decode(
                        inputs["teacher_reasoning_prompts"][sample_idx], skip_special_tokens=False
                    )
                    print(f"PROMPT:\n{sample_prompt}")
                    print(f"\nReasoning:\n{reasoning_texts[sample_idx]}")
                    print(f"{'='*80}\n")

                # Update teacher prompts with reasoning
                # Construct: [teacher_reasoning_prompt][reasoning][transition_to_teaching]
                teacher_prompts_with_reasoning = torch.cat(
                    [
                        inputs["teacher_reasoning_prompts"],
                        reasoning_completions,
                        inputs["teacher_transition_tokens"],
                    ],
                    dim=1,
                )

                # Update inputs with new teacher prompts
                inputs["teacher_prompts"] = teacher_prompts_with_reasoning
                teacher_attention_mask = torch.ones_like(teacher_prompts_with_reasoning)
                if self.processing_class.pad_token_id is not None:
                    teacher_attention_mask[
                        teacher_prompts_with_reasoning == self.processing_class.pad_token_id
                    ] = 0
                inputs["teacher_prompt_attention_mask"] = teacher_attention_mask
                inputs["teacher_prompt_length"] = teacher_prompts_with_reasoning.shape[1]

        # === GENERATION PHASE ===
        if self.use_vllm:
            self._wake_vllm_if_needed()
            result = self._generate_on_policy_outputs_vllm(
                inputs, self.generation_config, self.processing_class.pad_token_id
            )
            generated_ids, generated_attention_mask, _, prompt_texts, completion_texts = result
        else:
            with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
                result = self.generate_on_policy_outputs(
                    unwrapped_model, inputs, self.generation_config, self.processing_class.pad_token_id
                )
                generated_ids, generated_attention_mask, _ = result
                # Decode for logging
                prompt_texts = self.processing_class.batch_decode(
                    inputs["student_prompts"], skip_special_tokens=False
                )
                student_prompt_len = inputs["student_prompt_length"]
                completion_ids = generated_ids[:, student_prompt_len:]
                completion_texts = self.processing_class.batch_decode(
                    completion_ids, skip_special_tokens=False
                )

        # Get batch-level student prompt length
        student_prompt_len = inputs["student_prompt_length"]

        # Extract generation part (same slice for all examples since prompts are padded)
        generation_ids = generated_ids[:, student_prompt_len:]

        # Construct student full sequence: [student_prompt][generation]
        inputs["student_input_ids"] = generated_ids
        inputs["student_attention_mask"] = generated_attention_mask

        # Construct teacher full sequence: [teacher_prompt][generation]
        teacher_prompts = inputs["teacher_prompts"]
        teacher_full_ids = torch.cat([teacher_prompts, generation_ids], dim=1)

        # Create attention mask for teacher
        teacher_attention_mask = torch.ones_like(teacher_full_ids)
        if self.processing_class.pad_token_id is not None:
            teacher_attention_mask[teacher_full_ids == self.processing_class.pad_token_id] = 0

        inputs["teacher_input_ids"] = teacher_full_ids
        inputs["teacher_attention_mask"] = teacher_attention_mask

        # AVSD: build the teacher full sequence for the extra views (partial solution, final answer).
        # Each view differs only in its prompt prefix; the student generation is shared.
        if self.avsd:
            for k in (1, 2):
                tp_k = inputs[f"teacher_prompts_v{k}"]
                full_k = torch.cat([tp_k, generation_ids], dim=1)
                mask_k = torch.ones_like(full_k)
                if self.processing_class.pad_token_id is not None:
                    mask_k[full_k == self.processing_class.pad_token_id] = 0
                inputs[f"teacher_input_ids_v{k}"] = full_k
                inputs[f"teacher_attention_mask_v{k}"] = mask_k

        # Create labels for generation tokens
        # Mask prompt tokens (use per-example lengths for accurate masking)
        labels = generated_ids.clone()
        for i in range(labels.shape[0]):
            actual_prompt_len = inputs["student_prompt_lengths_per_example"][i].item()
            labels[i, :actual_prompt_len] = -100  # Mask actual prompt

        if self.processing_class.pad_token_id is not None:
            labels[labels == self.processing_class.pad_token_id] = -100

        inputs["labels"] = labels

        # Log prompt and completion texts
        self._textual_logs["prompt"].extend(gather_object(prompt_texts))
        self._textual_logs["completion"].extend(gather_object(completion_texts))

        # Collect generation outputs for saving
        for prompt, completion in zip(prompt_texts, completion_texts):
            self._generation_outputs_buffer.append(
                {"step": self.state.global_step, "prompt": prompt, "completion": completion}
            )

        # Occasionally print student's generation with 1% probability
        if random.random() < 0.01:
            print(f"\n{'='*80}")
            print(f"STUDENT GENERATION SAMPLE (Step {self.state.global_step}):")
            print(f"{'='*80}")
            sample_idx = random.randint(0, len(prompt_texts) - 1)
            print(f"\nPrompt:\n{prompt_texts[sample_idx]}")
            print(f"\nCompletion:\n{completion_texts[sample_idx]}")
            print(f"{'='*80}\n")

        loss = super().training_step(model, inputs, num_items_in_batch)

        # Save generation outputs every N steps
        if (
            self.state.global_step > 0
            and self.state.global_step % self._generation_save_frequency == 0
            and self.accelerator.sync_gradients
        ):
            self._save_generation_outputs(self.state.global_step)

        loss_scalar = float(loss.detach())
        ga = max(1, int(self.args.gradient_accumulation_steps))
        step_equiv = 1.0 / ga

        if on_policy:
            self._on_policy_loss_total += loss_scalar
            self._on_policy_step_equiv += step_equiv
        else:
            self._off_policy_loss_total += loss_scalar
            self._off_policy_step_equiv += step_equiv
        return loss

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        mode = "train" if self.model.training else "eval"
        metrics = {
            key: sum(val) / len(val) for key, val in self._metrics[mode].items()
        }  # average the metrics

        if mode == "train":
            device = self.accelerator.device if hasattr(self.accelerator, "device") else torch.device("cpu")
            # Track on/off-policy loss statistics
            vec = torch.tensor(
                [
                    self._on_policy_loss_total,
                    self._off_policy_loss_total,
                    self._on_policy_step_equiv,
                    self._off_policy_step_equiv,
                ],
                dtype=torch.float64,
                device=device,
            )

            # Sum across processes so we mirror Trainer's distributed reduction
            if (
                getattr(self.accelerator, "distributed_type", DistributedType.NO) != DistributedType.NO
                and dist.is_available()
                and dist.is_initialized()
            ):
                dist.all_reduce(vec, op=dist.ReduceOp.SUM)

            (
                on_sum,
                off_sum,
                on_eq,
                off_eq,
            ) = vec.tolist()

            # Compute category averages over the *same window* as Trainer's logs
            # (avoid div-by-zero if, e.g., no on-policy steps in the window)
            if on_eq > 0:
                logs["on_policy_loss"] = round(on_sum / on_eq, 4)
            if off_eq > 0:
                logs["off_policy_loss"] = round(off_sum / off_eq, 4)

            # Reset window accumulators after logging (just like Trainer resets its window)
            self._on_policy_loss_total = self._off_policy_loss_total = 0.0
            self._on_policy_step_equiv = self._off_policy_step_equiv = 0.0

        # This method can be called both in training and evaluation. When called in evaluation, the keys in `logs`
        # start with "eval_". We need to add the prefix "eval_" to the keys in `metrics` to match the format.
        if mode == "eval":
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = {**logs, **metrics}
        super().log(logs, start_time)
        self._metrics[mode].clear()

        if (
            self.accelerator.is_main_process
            and self.log_completions
            and ((self.state.global_step % self.log_completion_steps) == 0)
        ):

            if self.args.report_to and "wandb" in self.args.report_to and wandb.run is not None:
                import pandas as pd

                table = {
                    "step": [str(self.state.global_step)] * len(self._textual_logs["prompt"]),
                    "prompt": self._textual_logs["prompt"],
                    "completion": self._textual_logs["completion"],
                }
                df = pd.DataFrame(table)
                if self.wandb_log_unique_prompts:
                    df = df.drop_duplicates(subset=["prompt"])
                if self.num_completions_to_print and len(df) > 0:
                    df = df.sample(n=self.num_completions_to_print, random_state=42)
                wandb.log({"completions": wandb.Table(dataframe=df)})
