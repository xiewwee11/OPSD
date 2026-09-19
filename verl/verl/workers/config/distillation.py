# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import logging
import math
import os
from dataclasses import dataclass, field
from typing import Optional

from verl.base_config import BaseConfig
from verl.utils.config import omega_conf_to_dataclass

from .rollout import RolloutConfig

__all__ = [
    "DistillationTokenMaskConfig",
    "DistillationLossConfig",
    "DistillationContinuationConfig",
    "DistillationTeacherModelConfig",
    "DistillationConfig",
]

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@dataclass
class DistillationTokenMaskConfig(BaseConfig):
    """Configuration for optional per-token distillation loss masking."""

    mode: str = "none"
    threshold: Optional[float] = None
    undercoverage_topk: Optional[int] = None
    log_prob_gap_threshold: Optional[float] = None
    teacher_mass_threshold: Optional[float] = None

    def __post_init__(self):
        combined_mode = "kl_threshold_and_teacher_undercoverage"
        threshold_modes = {"kl_threshold", "abs_log_prob_gap_min", combined_mode}
        valid_modes = {"none", *threshold_modes}
        if self.mode not in valid_modes:
            raise ValueError(f"Unsupported token-mask mode: {self.mode}. Supported modes are: {sorted(valid_modes)}")
        if self.mode in threshold_modes:
            if self.threshold is None or not math.isfinite(self.threshold) or self.threshold < 0:
                raise ValueError(
                    "token_mask.threshold must be a finite non-negative number for the selected token-mask mode."
                )
        if self.mode == combined_mode:
            if (
                isinstance(self.undercoverage_topk, bool)
                or not isinstance(self.undercoverage_topk, int)
                or self.undercoverage_topk <= 0
            ):
                raise ValueError(
                    "token_mask.undercoverage_topk must be a positive integer when "
                    f"mode='{combined_mode}'."
                )
            if (
                self.log_prob_gap_threshold is None
                or not math.isfinite(self.log_prob_gap_threshold)
                or self.log_prob_gap_threshold < 0
            ):
                raise ValueError(
                    "token_mask.log_prob_gap_threshold must be a finite non-negative number when "
                    f"mode='{combined_mode}'."
                )
            if (
                self.teacher_mass_threshold is None
                or not math.isfinite(self.teacher_mass_threshold)
                or not 0 <= self.teacher_mass_threshold <= 1
            ):
                raise ValueError(
                    "token_mask.teacher_mass_threshold must be a finite number in [0, 1] when "
                    f"mode='{combined_mode}'."
                )


@dataclass
class DistillationLossConfig(BaseConfig):
    """Configuration for distillation loss settings.

    loss_mode (str):
        Distillation loss function to use.
    topk (int, optional):
        Number of top tokens to consider for top-k distillation losses.
    kl_temperature (float):
        Temperature applied to both student and teacher logits when computing
        student-top-k reverse KL. This is independent of rollout sampling temperature.
    use_task_rewards (bool):
        Whether to include task rewards alongside distillation loss.
    distillation_loss_coef (float):
        Coefficient for distillation loss when combined with task rewards.
    loss_agg_mode (str):
        Aggregation mode for distillation loss. This is independent of the actor
        policy-loss aggregation because distillation supervises token decisions.
    loss_max_clamp (float, optional):
        Maximum value to clamp distillation loss. If None, no clamping is applied.
    log_prob_min_clamp (float, optional):
        Minimum value to clamp log probabilities for stability, e.g., log q - log p where p or q are
        very close to zero. If None, no clamping is applied.
    renormalize_topk (bool):
        Whether to renormalize both distributions on the teacher-selected top-k
        support before computing forward KL. This matches OPSD's ``top_k_loss``
        objective and is only consumed by ``loss_mode='forward_kl_topk'``.
    teacher_logprob_temperature (float):
        Temperature applied to teacher prompt log probabilities before top-k
        renormalization. vLLM prompt scoring always returns temperature-1
        log probabilities, so set this to the student's rollout temperature to
        reproduce OPSD's shared loss/sampling temperature.
    use_policy_gradient (bool):
        Whether to incorporate distillation loss as a reward, as done
        by https://thinkingmachines.ai/blog/on-policy-distillation/. Recommended to use loss_mode=k1.
        Otherwise, distillation loss is directly backpropagated as a supervised loss,
        as in https://arxiv.org/abs/2306.13649. Recommended to use loss_mode=k3 or forward_kl_topk.
    policy_loss_mode (str):
        Name of the policy loss to use when use_policy_gradient is true.
    clip_ratio (float):
        PPO clipping ratio for policy loss.
    clip_ratio_low (float):
        Lower bound for PPO clipping ratio.
    clip_ratio_high (float):
        Upper bound for PPO clipping ratio.
    loss_settings (DistillationLossSettings, optional):
        Runtime-populated settings based on loss_mode. Not set by user.
    """

    loss_mode: str = "k3"
    topk: Optional[int] = 32
    kl_temperature: float = 1.0
    use_task_rewards: bool = True
    distillation_loss_coef: float = 1.0
    loss_agg_mode: str = "token-mean"
    loss_max_clamp: Optional[float] = 10.0
    log_prob_min_clamp: Optional[float] = -10.0
    token_mask: DistillationTokenMaskConfig = field(default_factory=DistillationTokenMaskConfig)

    # OPSD top-k loss: select the teacher's support, then normalize both
    # distributions within that support. Defaults off for backward compatibility
    # with verl's historical truncated-forward-KL behavior.
    renormalize_topk: bool = False
    teacher_logprob_temperature: float = 1.0

    # Chunked top-K log-probs (opt-in, avoids [B, T, V] log_softmax buffer
    # at long context). Only consumed by ``loss_mode='forward_kl_topk'``.
    # Default ``False`` to preserve short-context performance (chunked path
    # has ~6x time overhead at N=14K, V=152K). Set ``True`` when hitting OOM
    # at long context (>=64K tokens, V=152K) where the baseline path OOMs.
    use_chunked_topk: bool = False
    # Tokens per chunk along (B*T) when ``use_chunked_topk=True``. Larger
    # chunks reduce kernel-launch overhead but increase per-chunk memory;
    # smaller chunks reduce per-chunk memory but increase kernel-launch
    # overhead (saved-tensor total stays constant either way).
    chunked_topk_chunk_size: int = 4096

    use_policy_gradient: bool = True
    policy_loss_mode: str = "vanilla"
    clip_ratio: float = 0.2
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.2

    # Store global batch info for loss aggregation:
    # dp_size: data parallel size
    # batch_num_tokens: number of valid tokens in global batch
    # global_batch_size: global batch size
    global_batch_info: dict = field(default_factory=dict)

    # Store distillation loss settings for computing the specified loss_mode
    # Not set by user, populated at runtime
    loss_settings: Optional[dict] = None

    def __post_init__(self):
        self._mutable_fields.add("loss_settings")
        from verl.trainer.distillation.losses import DistillationLossSettings, get_distillation_loss_settings

        self.loss_settings: DistillationLossSettings = get_distillation_loss_settings(self.loss_mode)

        if self.policy_loss_mode != "vanilla":
            raise NotImplementedError(
                f"Only vanilla policy loss is currently supported when use_policy_gradient is True, "
                f"but got {self.policy_loss_mode}."
            )

        valid_loss_agg_modes = [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
        ]
        if self.loss_agg_mode not in valid_loss_agg_modes:
            raise ValueError(f"Invalid distillation loss_agg_mode: {self.loss_agg_mode}")

        if self.use_policy_gradient and self.loss_mode == "forward_kl_topk":
            print(
                "WARNING: forward_kl_topk is most effective as a supervised distillation loss "
                "(use_policy_gradient=False). With policy gradient, the update uses only the sampled"
                " token's logprob ∇logπ(a), so the top-k distributional signal (how non-sampled logits "
                "should move) is largely unused."
            )

        if not self.use_policy_gradient and self.loss_mode == "k1":
            raise ValueError(
                "Directly backpropagating k1 loss is incorrect since gradient of k1 loss"
                " wrt model weights does not depend on teacher log probabilities."
            )
        if self.loss_settings.use_topk and (self.topk is None or self.topk <= 0):
            raise ValueError(f"topk must be a positive integer for {self.loss_mode}, but got {self.topk}.")
        if (
            self.token_mask.mode == "kl_threshold_and_teacher_undercoverage"
            and self.topk is not None
            and self.token_mask.undercoverage_topk is not None
            and self.token_mask.undercoverage_topk > self.topk
        ):
            raise ValueError(
                "token_mask.undercoverage_topk must not exceed the distillation topk, but got "
                f"{self.token_mask.undercoverage_topk} > {self.topk}."
            )
        if self.kl_temperature <= 0:
            raise ValueError(f"kl_temperature must be positive, but got {self.kl_temperature}.")
        if self.teacher_logprob_temperature <= 0:
            raise ValueError(
                "teacher_logprob_temperature must be positive, but got "
                f"{self.teacher_logprob_temperature}."
            )
        if self.renormalize_topk and self.loss_mode != "forward_kl_topk":
            raise ValueError("renormalize_topk is only supported with loss_mode='forward_kl_topk'.")
        if self.loss_settings.use_student_topk and self.use_policy_gradient:
            raise ValueError("reverse_kl_topk must use direct distillation (use_policy_gradient=False).")
        if self.loss_settings.use_student_topk and self.use_task_rewards:
            raise ValueError("reverse_kl_topk selected-logits training requires use_task_rewards=False.")
        token_mask_mode = self.token_mask.mode
        if token_mask_mode == "abs_log_prob_gap_min":
            if self.loss_mode != "k1" or not self.use_policy_gradient or self.use_task_rewards:
                raise ValueError(
                    "token_mask.mode='abs_log_prob_gap_min' requires loss_mode='k1', "
                    "use_policy_gradient=True, and use_task_rewards=False."
                )
        elif token_mask_mode != "none":
            if self.loss_mode != "forward_kl_topk":
                raise ValueError("KL-based distillation token masking requires loss_mode='forward_kl_topk'.")
            if self.use_policy_gradient or self.use_task_rewards:
                raise ValueError(
                    "KL-based distillation token masking requires direct distillation with "
                    "use_policy_gradient=False and use_task_rewards=False."
                )


@dataclass
class DistillationContinuationConfig(BaseConfig):
    """Online teacher-continuation weighting for sampled-token PG-OPD.

    ``trigger_threshold`` applies to
    ``d_t = teacher_logp - student_logp`` and both inclusive tails trigger.
    For ``d_t >= threshold``, ``max_tokens`` counts the retained Student
    trigger plus at most ``max_tokens - 1`` Teacher-generated tokens. For
    ``d_t <= -threshold``, the Student trigger is discarded from the auxiliary
    branch and the Teacher greedily generates at most ``max_tokens`` tokens
    starting at the trigger position. In both cases the token at the trigger
    position is the branch anchor and is excluded from the continuation NLL;
    the NLL covers at most ``max_tokens - 1`` tokens after it. The main
    on-policy rollout is unchanged.
    ``positive_beta`` and ``negative_beta`` independently set the NLL where
    the peak-normalized weight ``(L / beta) * exp(1 - L / beta)`` reaches one
    for positive and negative ``d_t`` respectively. When either value is
    omitted, the legacy ``weight_peak_nll`` value is used for that side.

    ``max_in_flight`` is enforced per AgentLoopWorker and per independent
    Student/Teacher vLLM client. When both roles use the same client they share
    one limit.

    ``prompt_score_max_retries`` retries only prompt-scoring requests whose
    training-consumed log probabilities contain NaN or infinity.
    """

    enabled: bool = False
    trigger_threshold: float = 2.0
    max_tokens: int = 8
    weight_peak_nll: float = 2.5
    positive_beta: Optional[float] = None
    negative_beta: Optional[float] = None
    max_in_flight: int = 32
    prompt_score_max_retries: int = 1

    def __post_init__(self):
        if not math.isfinite(self.trigger_threshold) or self.trigger_threshold < 0:
            raise ValueError("continuation.trigger_threshold must be a finite non-negative number.")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens < 2:
            raise ValueError("continuation.max_tokens must be an integer of at least 2.")
        if (
            isinstance(self.weight_peak_nll, bool)
            or not math.isfinite(self.weight_peak_nll)
            or self.weight_peak_nll <= 0
        ):
            raise ValueError("continuation.weight_peak_nll must be a finite positive number.")
        for name, value in (("positive_beta", self.positive_beta), ("negative_beta", self.negative_beta)):
            if value is not None and (isinstance(value, bool) or not math.isfinite(value) or value <= 0):
                raise ValueError(f"continuation.{name} must be null or a finite positive number.")
        if isinstance(self.max_in_flight, bool) or not isinstance(self.max_in_flight, int) or self.max_in_flight <= 0:
            raise ValueError("continuation.max_in_flight must be a positive integer.")
        if (
            isinstance(self.prompt_score_max_retries, bool)
            or not isinstance(self.prompt_score_max_retries, int)
            or self.prompt_score_max_retries < 0
        ):
            raise ValueError("continuation.prompt_score_max_retries must be a non-negative integer.")

    def beta_for_gap(self, preference_gap: float) -> float:
        """Return the configured beta for the sign of ``teacher_logp - student_logp``."""
        if preference_gap > 0:
            return self.positive_beta if self.positive_beta is not None else self.weight_peak_nll
        if preference_gap < 0:
            return self.negative_beta if self.negative_beta is not None else self.weight_peak_nll
        return self.weight_peak_nll


@dataclass
class DistillationTeacherModelConfig(BaseConfig):
    """Configuration for on-policy distillation teacher.

    key (str, optional):
        Identifier to route examples to the teacher model in multi-teacher setting.
    model_path (str, optional):
        Model path for the teacher model. Can be a local path or a Hugging Face model
    apply_chat_template_kwargs (dict, optional):
        Teacher-specific keyword arguments for ``apply_chat_template``. When unset,
        the teacher inherits the student's resolved chat-template keyword arguments.
    inference (RolloutConfig):
        Rollout configuration for the teacher model inference during distillation.
    num_replicas (int):
        Number of inference replicas of this teacher to launch. Each replica occupies
        `per_replica_world_size` GPUs (= inference.data_parallel_size *
        inference.tensor_model_parallel_size * inference.pipeline_model_parallel_size),
        so the teacher's total GPU footprint is
        `num_replicas * per_replica_world_size`.
    """

    _mutable_fields = BaseConfig._mutable_fields | {"num_replicas", "key"}

    key: Optional[str] = None
    model_path: Optional[str] = None
    apply_chat_template_kwargs: Optional[dict] = None
    inference: RolloutConfig = field(default_factory=RolloutConfig)
    num_replicas: Optional[int] = 0

    @property
    def per_replica_world_size(self) -> int:
        return (
            self.inference.tensor_model_parallel_size
            * self.inference.data_parallel_size
            * self.inference.pipeline_model_parallel_size
        )

    @property
    def world_size(self) -> int:
        return self.num_replicas * self.per_replica_world_size

    def check_configured(self):
        if self.model_path is None:
            raise ValueError("model_path must be specified for distillation teacher model config.")
        if self.key is None:
            raise ValueError("key must be specified for distillation teacher model config.")
        if self.num_replicas is None:
            raise ValueError("num_replicas must be specified for distillation teacher model config.")

    def validate_and_prepare_for_distillation(self, use_topk: bool, topk: Optional[int]) -> None:
        # Prompt + Response from student are fed into teacher as context
        max_model_len = self.inference.max_model_len
        student_prompt_length = self.inference.prompt_length
        student_response_length = self.inference.response_length
        required_context_len = student_prompt_length + student_response_length + 1
        if max_model_len is not None and required_context_len > max_model_len:
            raise ValueError(
                "Distillation teacher inference requires room for the student prompt, the full student "
                f"response, and one generated token, but got {student_prompt_length=}, "
                f"{student_response_length=}, {required_context_len=}, {max_model_len=}."
            )
        self.inference.prompt_length = self.inference.prompt_length + self.inference.response_length
        self.inference.response_length = 1
        self._validate_topk_logprobs(use_topk=use_topk, topk=topk)

    def _validate_topk_logprobs(self, use_topk: bool, topk: Optional[int]) -> None:
        if not use_topk:
            return
        if topk is None:
            raise ValueError("topk must be specified when use_topk is True.")

        engine_name = self.inference.name
        engine_kwargs = self.inference.engine_kwargs
        match engine_name:
            case "vllm":
                vllm_engine_kwargs = dict(engine_kwargs.get("vllm", {}))
                max_logprobs = vllm_engine_kwargs.get("max_logprobs")
                if max_logprobs is None:
                    vllm_engine_kwargs["max_logprobs"] = topk
                    max_logprobs = topk
                if max_logprobs < topk:
                    raise ValueError(
                        f"VLLM max_logprobs ({max_logprobs}) must be >= distillation_loss topk "
                        f"({topk}) to enable distillation loss computation."
                    )
                engine_kwargs["vllm"] = vllm_engine_kwargs
            case "sglang":
                # SGLang's top_logprobs_num is a per-request parameter, so there is no
                # engine-boot cap to align (unlike vLLM's max_logprobs). The async
                # server translates sampling_params["prompt_logprobs"] into
                # return_logprob + logprob_start_len=0 + top_logprobs_num at call time.
                pass
            case _:
                raise NotImplementedError(
                    f"DistillationTeacherModelConfig does not support inference engine {engine_name}"
                )


@dataclass
class DistillationConfig(BaseConfig):
    """Configuration for on-policy distillation.

    enabled (bool):
        Whether on-policy distillation is enabled.
    n_gpus_per_node (int):
        Number of GPUs per node in the teacher resource pool.
    nnodes (int):
        Number of nodes in the teacher resource pool.
    teacher_models (dict[str, TeacherModelConfig]):
        Configurations for teacher models used for multi-teacher distillation.
    teacher_key (str):
        Key to route examples to the appropriate teacher model in multi-teacher setups. Should correspond to a field in
        the data proto, e.g., data_source.
    distillation_loss (DistillationLossConfig):
        Configuration for distillation loss settings.
    sync_teacher_weights (bool):
        Score with the current actor itself so the teacher is exactly synchronized
        after every update. Supported for student-top-k reverse KL and sampled-token
        k1 policy-gradient distillation. If false, use a separate frozen teacher.
    teacher_update_mode (str):
        Update policy for a separate inference-server teacher. ``fixed`` keeps the
        configured Teacher checkpoint frozen for the whole run. ``epoch`` keeps it
        frozen within each epoch and copies the Student actor weights to it after a
        complete epoch. This must remain ``fixed`` when ``sync_teacher_weights=true``.
    teacher_update_interval_epochs (int):
        Number of completed epochs between Student-to-Teacher updates when
        ``teacher_update_mode='epoch'``. Must be a positive integer and remains 1
        by default to preserve the once-per-epoch behavior.
    teacher_update_lr_multiplier (float):
        Student learning-rate multiplier applied after each successful epoch
        Teacher refresh. It must be in ``(0, 1]`` and remains 1 by default.

    NOTE: The `teacher_model` entry is in the `teacher_models` dict by default.
    Since it is popped when other teacher entries are added, using `teacher_model` as
    one of several keys silently drops it. For example, the following CLI overrides result
    in ONLY `teacher_model2` being used:

    ```bash
    distillation.teacher_models.teacher_model.key=openai/gsm8k
    distillation.teacher_models.teacher_model.model_path=Qwen/Qwen3-4B
    +distillation.teacher_models.teacher_model2.key=hiyouga/geometry3k
    +distillation.teacher_models.teacher_model2.model_path=Qwen/Qwen3-VL-4B-Instruct
    ```
    Instead, give the first teacher a different name:

    ```bash
    +distillation.teacher_models.teacher_model1.key=openai/gsm8k
    +distillation.teacher_models.teacher_model1.model_path=Qwen/Qwen3-4B
    +distillation.teacher_models.teacher_model2.key=hiyouga/geometry3k
    +distillation.teacher_models.teacher_model2.model_path=Qwen/Qwen3-VL-4B-Instruct
    ```
    """

    _mutable_fields = BaseConfig._mutable_fields | {"teacher_models", "n_gpus_per_node", "nnodes"}

    enabled: bool = False
    n_gpus_per_node: int = 0
    nnodes: int = 0
    teacher_models: dict[str, DistillationTeacherModelConfig] = field(default_factory=dict)
    teacher_key: str = "data_source"
    distillation_loss: DistillationLossConfig = field(default_factory=DistillationLossConfig)
    sync_teacher_weights: bool = False
    teacher_update_mode: str = "fixed"
    teacher_update_interval_epochs: int = 1
    teacher_update_lr_multiplier: float = 1.0
    continuation: DistillationContinuationConfig = field(default_factory=DistillationContinuationConfig)

    def __post_init__(self):
        valid_teacher_update_modes = {"fixed", "epoch"}
        if self.teacher_update_mode not in valid_teacher_update_modes:
            raise ValueError(
                f"Unsupported teacher_update_mode={self.teacher_update_mode!r}. "
                f"Supported modes are: {sorted(valid_teacher_update_modes)}."
            )
        if (
            isinstance(self.teacher_update_interval_epochs, bool)
            or not isinstance(self.teacher_update_interval_epochs, int)
            or self.teacher_update_interval_epochs <= 0
        ):
            raise ValueError("teacher_update_interval_epochs must be a positive integer.")
        if self.teacher_update_mode != "epoch" and self.teacher_update_interval_epochs != 1:
            raise ValueError(
                "teacher_update_interval_epochs may be greater than 1 only in teacher_update_mode='epoch'."
            )
        if (
            isinstance(self.teacher_update_lr_multiplier, bool)
            or not isinstance(self.teacher_update_lr_multiplier, (int, float))
            or not math.isfinite(self.teacher_update_lr_multiplier)
            or not 0 < self.teacher_update_lr_multiplier <= 1
        ):
            raise ValueError("teacher_update_lr_multiplier must be a finite number in (0, 1].")
        if self.teacher_update_mode != "epoch" and self.teacher_update_lr_multiplier != 1:
            raise ValueError(
                "teacher_update_lr_multiplier may differ from 1 only in teacher_update_mode='epoch'."
            )
        if self.sync_teacher_weights and self.teacher_update_mode != "fixed":
            raise ValueError(
                "teacher_update_mode='epoch' requires a separate Teacher, so "
                "sync_teacher_weights must be false."
            )
        if self.continuation.enabled and not self.enabled:
            raise ValueError("distillation.continuation.enabled requires distillation.enabled=true.")
        if not self.enabled:
            return

        synced_sampled_token_pg = (
            self.distillation_loss.loss_mode == "k1" and self.distillation_loss.use_policy_gradient
        )
        if (
            self.sync_teacher_weights
            and not self.distillation_loss.loss_settings.use_student_topk
            and not synced_sampled_token_pg
        ):
            raise ValueError(
                "sync_teacher_weights is supported only for reverse_kl_topk or sampled-token k1 policy gradient."
            )
        if self.continuation.enabled and not synced_sampled_token_pg:
            raise ValueError(
                "Teacher continuation requires sampled-token k1 policy gradient."
            )
        if self.teacher_update_mode == "epoch" and self.distillation_loss.loss_settings.use_student_topk:
            raise ValueError("teacher_update_mode='epoch' requires an inference-server Teacher.")

        # Student-top-k scoring uses the actor or a frozen FSDP/FSDP2 copy and
        # therefore does not launch an inference-server teacher resource pool.
        if self.distillation_loss.loss_settings.use_student_topk or self.sync_teacher_weights:
            return

        self.teacher_models = self._resolve_teacher_models()
        teacher_world_size_sum = 0
        for teacher_model in self.teacher_models.values():
            teacher_model.validate_and_prepare_for_distillation(
                use_topk=self.distillation_loss.loss_settings.use_topk,
                topk=self.distillation_loss.topk,
            )
            teacher_world_size_sum += teacher_model.world_size
        total_pool_size = self.n_gpus_per_node * self.nnodes
        if teacher_world_size_sum != total_pool_size:
            raise ValueError(
                f"Sum of teacher (num_replicas * per_replica_world_size) ({teacher_world_size_sum}) must match "
                f"the distillation resource pool size "
                f"({self.n_gpus_per_node=} * {self.nnodes=} = {total_pool_size})."
            )

    def should_refresh_epoch_teacher(
        self,
        *,
        global_steps: int,
        steps_per_epoch: int,
        total_training_steps: int,
        teacher_manager_available: bool,
    ) -> bool:
        """Return whether the current step is a scheduled epoch Teacher refresh."""
        if (
            self.teacher_update_mode != "epoch"
            or not teacher_manager_available
            or steps_per_epoch <= 0
            or global_steps <= 0
            or global_steps >= total_training_steps
            or global_steps % steps_per_epoch != 0
        ):
            return False
        completed_epoch = global_steps // steps_per_epoch
        return completed_epoch % self.teacher_update_interval_epochs == 0

    def _resolve_teacher_models(self) -> dict[str, DistillationTeacherModelConfig]:
        assert "teacher_model" in self.teacher_models
        if len(self.teacher_models) == 1:
            # Single teacher occupies the entire teacher resource pool.
            teacher_model = self.teacher_models["teacher_model"]
            inference = teacher_model.inference
            per_replica = (
                inference.tensor_model_parallel_size
                * inference.data_parallel_size
                * inference.pipeline_model_parallel_size
            )
            pool_size = self.n_gpus_per_node * self.nnodes
            if pool_size % per_replica != 0:
                raise ValueError(
                    f"Single teacher's per_replica_world_size ({per_replica}) must divide the distillation "
                    f"resource pool size ({self.n_gpus_per_node=} * {self.nnodes=} = {pool_size})."
                )
            teacher_model.num_replicas = pool_size // per_replica
            teacher_model.key = "default"
        else:
            # Multiple teachers: remove default single teacher config
            self.teacher_models.pop("teacher_model")

        # Teacher models dict is keyed by teacher_key instead of YAML entry name
        teacher_models = {}
        for teacher_config in self.teacher_models.values():
            teacher_config = omega_conf_to_dataclass(teacher_config, dataclass_type=DistillationTeacherModelConfig)
            teacher_config.check_configured()
            if teacher_config.key in teacher_models:
                raise ValueError(f"Duplicate teacher key {teacher_config.key} found in teacher models.")
            teacher_models[teacher_config.key] = teacher_config
        return teacher_models
