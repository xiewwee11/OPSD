# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch
from tensordict import TensorDict

from verl.base_config import BaseConfig
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
from verl.utils.metric import AggregationType, Metric
from verl.workers.config import ActorConfig, DistillationConfig, DistillationLossConfig
from verl.workers.utils.losses import ppo_loss
from verl.workers.utils.padding import no_padding_2_padding

from .token_mask import compute_token_keep_mask, compute_token_mask_metrics

DistillationLossFn = Callable[
    [
        ActorConfig,  # actor_config
        DistillationConfig,  # distillation_config
        dict,  # model_output
        TensorDict,  # micro batch input
    ],
    tuple[torch.Tensor, dict[str, Any]],
]


def is_distillation_enabled(config: Optional[DistillationConfig]) -> bool:
    """Check if distillation is enabled based on the provided configuration."""
    if config is None:
        return False
    return config.enabled


@dataclass
class DistillationLossSettings(BaseConfig):
    """
    Settings for a distillation loss function to be registered.

    Args:
        names (str | list[str]): Name(s) to register the distillation loss function under.
        use_topk (bool): Whether the loss function uses top-k log probabilities.
        use_estimator (bool): Whether the loss function uses single-sample KL estimators.
        use_student_topk (bool): Whether the top-k support is selected by the student.
    """

    names: str | list[str] = field(default_factory=list)
    use_topk: bool = False
    use_estimator: bool = False
    use_student_topk: bool = False

    _mutable_fields = {"names"}

    def __post_init__(self):
        self.names = [self.names] if isinstance(self.names, str) else self.names
        if sum([self.use_topk, self.use_estimator]) != 1:
            raise ValueError(
                f"Expected only one of use_estimator, use_topk, but got {self.use_estimator=}, {self.use_topk=}."
            )
        if self.use_student_topk and not self.use_topk:
            raise ValueError("use_student_topk requires use_topk=True.")


DISTILLATION_LOSS_REGISTRY: dict[str, DistillationLossFn] = {}
DISTILLATION_SETTINGS_REGISTRY: dict[str, DistillationLossSettings] = {}


def register_distillation_loss(
    loss_settings: DistillationLossSettings,
) -> Callable[[DistillationLossFn], DistillationLossFn]:
    """Register a distillation loss function with a given name."""

    def decorator(func: DistillationLossFn) -> DistillationLossFn:
        for name in loss_settings.names:
            if name in DISTILLATION_LOSS_REGISTRY:
                raise ValueError(f"Distillation loss function with name '{name}' is already registered.")
            DISTILLATION_LOSS_REGISTRY[name] = func
            DISTILLATION_SETTINGS_REGISTRY[name] = loss_settings
        return func

    return decorator


def get_distillation_loss_fn(loss_name: str) -> DistillationLossFn:
    """Get the distillation loss function with a given name."""
    if loss_name not in DISTILLATION_LOSS_REGISTRY:
        raise ValueError(
            f"Unsupported loss mode: {loss_name}. Supported modes are: {list(DISTILLATION_LOSS_REGISTRY.keys())}"
        )
    return DISTILLATION_LOSS_REGISTRY[loss_name]


def get_distillation_loss_settings(loss_name: str) -> DistillationLossSettings:
    """Get the distillation loss settings with a given name."""
    if loss_name not in DISTILLATION_SETTINGS_REGISTRY:
        raise ValueError(
            f"Unsupported loss mode: {loss_name}. Supported modes are: {list(DISTILLATION_SETTINGS_REGISTRY.keys())}"
        )
    return DISTILLATION_SETTINGS_REGISTRY[loss_name]


def _get_continuation_advantages(
    distillation_losses: torch.Tensor,
    data: TensorDict,
    response_mask: torch.Tensor,
    loss_max_clamp: Optional[float] = None,
    global_batch_info: Optional[dict[str, Any]] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply detached continuation weights and report the actual PG signal distribution."""
    advantages = -distillation_losses.detach()
    weights = data.get("distillation_token_weights")
    if weights is None:
        unclamped_advantages = advantages
        if loss_max_clamp is not None:
            advantages = unclamped_advantages.clamp(min=-loss_max_clamp, max=loss_max_clamp)
        return advantages, _compute_advantage_distribution_metrics(
            unclamped_advantages=unclamped_advantages,
            clamped_advantages=advantages,
            response_mask=response_mask,
            loss_max_clamp=loss_max_clamp,
            global_batch_info=global_batch_info,
        )

    if weights.is_nested:
        weights = weights.to_padded_tensor(1.0, output_size=tuple(distillation_losses.shape))
    weights = weights.to(device=distillation_losses.device, dtype=distillation_losses.dtype)
    if weights.shape != distillation_losses.shape:
        raise ValueError(
            "distillation_token_weights must be response-aligned, got "
            f"weights={tuple(weights.shape)} and losses={tuple(distillation_losses.shape)}."
        )
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("distillation_token_weights must be finite and non-negative.")
    unclamped_advantages = weights.detach() * advantages
    advantages = unclamped_advantages
    if loss_max_clamp is not None:
        advantages = advantages.clamp(min=-loss_max_clamp, max=loss_max_clamp)

    trigger_mask = data.get("continuation_trigger_mask")
    stats = data.get("continuation_stats")
    if trigger_mask is None or stats is None:
        raise ValueError(
            "Continuation weights require continuation_trigger_mask and continuation_stats in the training batch."
        )
    if trigger_mask.is_nested:
        trigger_mask = trigger_mask.to_padded_tensor(False, output_size=tuple(response_mask.shape))
    trigger_mask = trigger_mask.to(device=response_mask.device, dtype=torch.bool)
    if trigger_mask.shape != response_mask.shape:
        raise ValueError(
            "continuation_trigger_mask must be response-aligned, got "
            f"mask={tuple(trigger_mask.shape)} and response_mask={tuple(response_mask.shape)}."
        )

    from verl.experimental.teacher_loop.continuation import (
        CONTINUATION_STATS_SIZE,
        ELAPSED_SECONDS,
        M_SUM,
        NLL_SUM,
        VALID_COUNT,
        WEIGHT_SUM,
    )

    if stats.is_nested:
        # TransferQueue represents per-trajectory tensors as jagged tensors even
        # when every row has the same fixed width. Validate before densifying so
        # a truncated row cannot be silently padded into plausible statistics.
        stat_rows = stats.unbind()
        if any(row.ndim != 1 or row.numel() != CONTINUATION_STATS_SIZE for row in stat_rows):
            row_shapes = [tuple(row.shape) for row in stat_rows]
            raise ValueError(
                f"nested continuation_stats rows must each have shape ({CONTINUATION_STATS_SIZE},), "
                f"got {row_shapes}."
            )
        stats = torch.stack(stat_rows, dim=0)
    stats = stats.to(device=distillation_losses.device, dtype=torch.float32)
    if stats.ndim == 1:
        stats = stats.unsqueeze(0)
    if stats.ndim != 2 or stats.shape[1] != CONTINUATION_STATS_SIZE or not torch.isfinite(stats).all():
        raise ValueError(
            f"continuation_stats must be finite with shape [batch, {CONTINUATION_STATS_SIZE}], "
            f"got {tuple(stats.shape)}."
        )

    valid_response_mask = response_mask.bool()
    valid_token_count = valid_response_mask.sum().clamp_min(1)
    trigger_count = (trigger_mask & valid_response_mask).sum()
    valid_count = stats[:, VALID_COUNT].sum()
    valid_denominator = valid_count.clamp_min(1.0)
    metrics = {
        "distillation/continuation_trigger_rate": (trigger_count.float() / valid_token_count).item(),
        "distillation/continuation_valid_count": valid_count.item(),
        "distillation/continuation_mean_m": (stats[:, M_SUM].sum() / valid_denominator).item(),
        "distillation/continuation_nll_mean": (stats[:, NLL_SUM].sum() / valid_denominator).item(),
        "distillation/continuation_weight_mean": (stats[:, WEIGHT_SUM].sum() / valid_denominator).item(),
        "distillation/continuation_elapsed_seconds": stats[:, ELAPSED_SECONDS].mean().item(),
    }
    metrics.update(
        _compute_advantage_distribution_metrics(
            unclamped_advantages=unclamped_advantages,
            clamped_advantages=advantages,
            response_mask=response_mask,
            loss_max_clamp=loss_max_clamp,
            global_batch_info=global_batch_info,
        )
    )
    return advantages, metrics


def _compute_advantage_distribution_metrics(
    *,
    unclamped_advantages: torch.Tensor,
    clamped_advantages: torch.Tensor,
    response_mask: torch.Tensor,
    loss_max_clamp: Optional[float],
    global_batch_info: Optional[dict[str, Any]],
) -> dict[str, Metric]:
    """Report additive token statistics before and after advantage clamping.

    The mean-like values use the same global token denominator as the loss. If
    token masking is enabled, the FSDP post-backward hook subsequently changes
    that denominator to the global kept-token count together with the loss.
    """
    response_mask = response_mask.bool()
    if response_mask.shape != unclamped_advantages.shape or clamped_advantages.shape != unclamped_advantages.shape:
        raise ValueError(
            "Advantage statistics require response-aligned tensors, got "
            f"unclamped={tuple(unclamped_advantages.shape)}, clamped={tuple(clamped_advantages.shape)}, "
            f"mask={tuple(response_mask.shape)}."
        )

    aggregation_info = dict(global_batch_info or {})
    if not aggregation_info:
        aggregation_info = {
            "dp_size": 1,
            "batch_num_tokens": response_mask.sum().item(),
        }

    abs_unclamped = unclamped_advantages.abs()
    abs_clamped = clamped_advantages.abs()
    if loss_max_clamp is None:
        clamp_hits = torch.zeros_like(response_mask)
        clamp_excess = torch.zeros_like(unclamped_advantages)
    else:
        clamp_hits = abs_unclamped > loss_max_clamp
        clamp_excess = (abs_unclamped - loss_max_clamp).clamp_min(0.0)

    def token_mean(values: torch.Tensor) -> torch.Tensor:
        return agg_loss(
            loss_mat=values,
            loss_mask=response_mask,
            loss_agg_mode="token-mean",
            **aggregation_info,
        )

    valid_advantages = unclamped_advantages[response_mask]
    max_abs = valid_advantages.abs().max() if valid_advantages.numel() else unclamped_advantages.new_zeros(())
    return {
        "distillation/advantage_abs_mean": Metric(AggregationType.SUM, token_mean(abs_unclamped)),
        "distillation/advantage_clamped_abs_mean": Metric(AggregationType.SUM, token_mean(abs_clamped)),
        "distillation/advantage_signed_mean": Metric(AggregationType.SUM, token_mean(unclamped_advantages)),
        "distillation/advantage_sq_mean": Metric(
            AggregationType.SUM, token_mean(unclamped_advantages.square())
        ),
        "distillation/advantage_positive_ratio": Metric(
            AggregationType.SUM, token_mean((unclamped_advantages > 0).to(unclamped_advantages.dtype))
        ),
        "distillation/advantage_clamp_fraction": Metric(
            AggregationType.SUM, token_mean(clamp_hits.to(unclamped_advantages.dtype))
        ),
        "distillation/advantage_positive_clamp_fraction": Metric(
            AggregationType.SUM,
            token_mean((clamp_hits & (unclamped_advantages > 0)).to(unclamped_advantages.dtype)),
        ),
        "distillation/advantage_negative_clamp_fraction": Metric(
            AggregationType.SUM,
            token_mean((clamp_hits & (unclamped_advantages < 0)).to(unclamped_advantages.dtype)),
        ),
        "distillation/advantage_clamp_excess_abs_mean": Metric(
            AggregationType.SUM, token_mean(clamp_excess)
        ),
        "distillation/advantage_max_abs": Metric(AggregationType.MAX, max_abs),
    }


def compute_distillation_loss_range(
    distillation_losses: torch.Tensor, response_mask: torch.Tensor
) -> dict[str, Metric]:
    """Compute min and max distillation loss over valid response tokens."""
    if response_mask.is_nested:
        distillation_losses_response = distillation_losses[response_mask.bool().to_padded_tensor(False)]
    else:
        distillation_losses_response = distillation_losses[response_mask.bool()]
    return {
        "distillation/loss_min": Metric(AggregationType.MIN, distillation_losses_response.min()),
        "distillation/loss_max": Metric(AggregationType.MAX, distillation_losses_response.max()),
    }


def compute_topk_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    data: TensorDict,
    student_logits: torch.Tensor,
    data_format: str,
) -> torch.Tensor:
    """Compute the topk loss in logit processor.

    Returns:
    - distillation_losses: (bsz, seqlen/cp_size)
    - student_mass: (bsz, seqlen/cp_size)
    - teacher_mass: (bsz, seqlen/cp_size)
    """
    match config.strategy:
        # VeOmni uses FSDP2 internally, so its loss computation is identical to FSDP.
        case "fsdp" | "veomni":
            import verl.trainer.distillation.fsdp.losses as fsdp_losses

            if distillation_config.distillation_loss.loss_mode == "reverse_kl_topk":
                distillation_loss_fn = fsdp_losses.compute_reverse_kl_topk
            else:
                distillation_loss_fn = fsdp_losses.compute_forward_kl_topk
        case "megatron":
            import verl.trainer.distillation.megatron.losses as megatron_losses

            if distillation_config.distillation_loss.loss_mode == "reverse_kl_topk":
                raise NotImplementedError("reverse_kl_topk currently supports only FSDP/FSDP2 actors.")
            distillation_loss_fn = megatron_losses.compute_forward_kl_topk
        case _:
            raise NotImplementedError(f"Unsupported strategy: {config.strategy=}")

    outputs = distillation_loss_fn(
        student_logits=student_logits,
        teacher_topk_log_probs=data["teacher_logprobs"],
        teacher_topk_ids=data["teacher_ids"],
        config=distillation_config,
        data_format=data_format,
    )

    expected_shape = student_logits.shape[:2]
    for k, v in outputs.items():
        assert v.shape == expected_shape, f"Expected shape {expected_shape}, but got {v.shape} for {k=}."

    return outputs


def distillation_ppo_loss(
    config: ActorConfig,
    distillation_config: Optional[DistillationConfig],
    model_output: dict = None,
    data: TensorDict = None,
    dp_group=None,
    student_logits: torch.Tensor = None,
    data_format: str = "thd",
):
    """Loss function used both for logit processor and final policy loss.
    - student_logits is not None, compute the topk loss in logit processor.
    - student_logits is None, compute final policy loss.

    [split sequence across sp/cp groups]
                   |
    [model forward and output logits: (bsz, seqlen/cp_size, vocab_size/tp_size)]
                   |
    [logits processor compute topk loss: (bsz, seqlen/cp_size)]
                   |
    [all gather topk loss across sp/cp groups: (bsz, seqlen)]
                   |
    [combine topk loss with policy loss]

    Args:
        config: Actor configuration.
        distillation_config: Distillation configuration.
        model_output: Model output, including log_probs, entropy.
        data: Micro input batch, contains
          - teacher_logprobs: (bsz, seqlen, topk)
          - teacher_ids: (bsz, seqlen, topk)
        student_logits: (bsz, seqlen/cp_size, vocab_size/tp_size).
        data_format: "thd" or "bshd", models not support THD format, e.g GPT-OSS, Qwen3.5

    Returns:
    - student_logits is not None, return the topk loss tensor (bsz, seqlen/cp_size).
    - student_logits is None, return the final policy loss scalar and metrics.
    """

    # Called as logits processor
    if student_logits is not None:
        return compute_topk_loss(config, distillation_config, data, student_logits, data_format)

    # Called as final policy loss
    distillation_loss_config = distillation_config.distillation_loss
    distill_loss, distill_metrics = distillation_loss(config, distillation_config, model_output, data)
    if not distillation_loss_config.use_task_rewards and not distillation_loss_config.use_policy_gradient:
        # no need to compute policy loss
        policy_loss = 0.0
        policy_metrics = {}
    else:
        policy_loss, policy_metrics = ppo_loss(config, model_output, data, dp_group)
        if not distillation_loss_config.use_task_rewards:
            policy_loss = 0.0

    # Combine distillation with policy loss
    policy_metrics.update(distill_metrics)
    distillation_loss_coef = (
        distillation_loss_config.distillation_loss_coef if distillation_loss_config.use_task_rewards else 1.0
    )
    policy_loss += distill_loss * distillation_loss_coef
    policy_metrics["distillation/loss"] = Metric(value=distill_loss, aggregation=AggregationType.SUM)

    return policy_loss, policy_metrics


def distillation_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Compute the distillation loss and related metrics.

    Returns:
    - distillation_loss: Aggregated distillation loss scalar.
    - distillation_metrics: Dictionary of metrics.
    """
    assert distillation_config is not None
    loss_config: DistillationLossConfig = distillation_config.distillation_loss
    distillation_loss_fn = get_distillation_loss_fn(loss_config.loss_mode)
    distillation_losses, distillation_metrics = distillation_loss_fn(
        config=config,
        distillation_config=distillation_config,
        model_output=model_output,
        data=data,
    )
    response_mask = data["response_mask"]
    loss_agg_mode = loss_config.loss_agg_mode

    distillation_metrics.update(
        compute_distillation_loss_range(distillation_losses=distillation_losses, response_mask=response_mask)
    )

    if response_mask.is_nested:
        response_mask = response_mask.to_padded_tensor(False)

    # For k1, ``distillation_losses`` is the signed per-token Student/Teacher
    # log-probability gap.  Keep the historical ``abs_loss`` name aligned with
    # the tokens that actually enter the optimization objective.  The raw
    # pre-mask value remains available separately for distribution monitoring.
    if loss_config.loss_mode == "k1":
        raw_abs_loss = agg_loss(
            loss_mat=distillation_losses.detach().abs(),
            loss_mask=response_mask,
            loss_agg_mode="token-mean",
            **config.global_batch_info,
        )
        distillation_metrics["distillation/raw_abs_loss"] = Metric(AggregationType.SUM, raw_abs_loss)

    if loss_config.token_mask.mode != "none":
        response_mask = response_mask.bool()
        effective_response_mask = compute_token_keep_mask(
            distillation_losses=distillation_losses,
            response_mask=response_mask,
            config=loss_config.token_mask,
            model_output=model_output,
            data=data,
        )
        # Keep per-response values until the existing metrics pipeline has combined dynamic
        # micro-batches and DP ranks. The final logger reduces each list to its batch mean.
        distillation_metrics.update(compute_token_mask_metrics(response_mask, effective_response_mask))
        response_mask = effective_response_mask

    if loss_config.loss_mode == "k1":
        # These are global-token-mean contributions.  For a masked FSDP batch,
        # apply_token_mask_batch_normalization later replaces the original
        # response-token denominator with the global kept-token denominator.
        kept_abs_loss = agg_loss(
            loss_mat=distillation_losses.detach().abs(),
            loss_mask=response_mask,
            loss_agg_mode="token-mean",
            **config.global_batch_info,
        )
        kept_signed_gap = agg_loss(
            loss_mat=distillation_losses.detach(),
            loss_mask=response_mask,
            loss_agg_mode="token-mean",
            **config.global_batch_info,
        )
        kept_positive_gap_ratio = agg_loss(
            loss_mat=(distillation_losses.detach() > 0).to(distillation_losses.dtype),
            loss_mask=response_mask,
            loss_agg_mode="token-mean",
            **config.global_batch_info,
        )
        distillation_metrics.update(
            {
                "distillation/abs_loss": Metric(AggregationType.SUM, kept_abs_loss),
                "distillation/kept_signed_gap_mean": Metric(AggregationType.SUM, kept_signed_gap),
                "distillation/kept_positive_gap_ratio": Metric(AggregationType.SUM, kept_positive_gap_ratio),
            }
        )

    if loss_config.use_policy_gradient:
        # Use negative distillation loss as reward, as done by https://thinkingmachines.ai/blog/on-policy-distillation/.
        policy_loss_fn = get_policy_loss_fn(loss_config.policy_loss_mode)
        for k, v in config.global_batch_info.items():
            loss_config.global_batch_info[k] = v
        log_prob = no_padding_2_padding(model_output["log_probs"], data)
        old_log_prob = data["old_log_probs"]
        if old_log_prob.is_nested:
            old_log_prob = data["old_log_probs"].to_padded_tensor(0.0)
        rollout_is_weights = data.get("rollout_is_weights", None)
        advantages, continuation_metrics = _get_continuation_advantages(
            distillation_losses=distillation_losses,
            data=data,
            response_mask=response_mask,
            loss_max_clamp=loss_config.loss_max_clamp,
            global_batch_info=config.global_batch_info,
        )
        distillation_loss, pg_metrics = policy_loss_fn(
            old_log_prob=old_log_prob,
            log_prob=log_prob,
            advantages=advantages,
            response_mask=response_mask,
            loss_agg_mode=loss_agg_mode,
            config=loss_config,
            rollout_is_weights=rollout_is_weights,
        )
        pg_metrics = {f"distillation/{k[len('actor/') :]}": v for k, v in pg_metrics.items()}
        distillation_metrics.update(pg_metrics)
        distillation_metrics.update(continuation_metrics)
    else:
        # Directly backpropagate distillation loss as a supervised loss, as in https://arxiv.org/abs/2306.13649.
        if loss_config.loss_max_clamp is not None:
            distillation_losses = distillation_losses.clamp(
                min=-loss_config.loss_max_clamp, max=loss_config.loss_max_clamp
            )
        distillation_loss = agg_loss(
            loss_mat=distillation_losses,
            loss_mask=response_mask,
            loss_agg_mode=loss_agg_mode,
            **config.global_batch_info,
        )

    return distillation_loss, distillation_metrics


@register_distillation_loss(DistillationLossSettings(names=["forward_kl_topk"], use_topk=True))  # type: ignore[arg-type]
def compute_forward_kl_topk(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute forward KL distillation loss and related metrics using top-k log probabilities.

    Returns:
    - distillation_losses: (bsz, resp_len)
    - distillation_metrics: Dictionary of metrics.
    """
    # topk loss has been computed in logits processor
    distillation_losses = no_padding_2_padding(model_output["distillation_losses"], data)
    student_mass = no_padding_2_padding(model_output["student_mass"], data)
    teacher_mass = no_padding_2_padding(model_output["teacher_mass"], data)
    overlap_count = model_output.get("overlap_count")
    overlap_token_advantage = model_output.get("overlap_token_advantage")
    if overlap_count is not None and overlap_token_advantage is not None:
        overlap_count = no_padding_2_padding(overlap_count, data)
        overlap_token_advantage = no_padding_2_padding(overlap_token_advantage, data)
    if data["response_mask"].is_nested:
        response_mask_bool = data["response_mask"].bool().to_padded_tensor(False)
    else:
        response_mask_bool = data["response_mask"].bool()
    assert distillation_losses.shape == student_mass.shape == teacher_mass.shape == response_mask_bool.shape

    overlap_metrics = {}
    if overlap_count is not None and overlap_token_advantage is not None:
        assert overlap_count.shape == overlap_token_advantage.shape == response_mask_bool.shape
        valid_overlap_count = overlap_count[response_mask_bool]
        k = distillation_config.distillation_loss.topk
        assert k is not None
        # Diagnostics for tracking teacher/student top-k overlap in OPD, following
        # "Rethinking On-Policy Distillation of Large Language Models" (arXiv:2604.13016):
        # overlap ratio and average teacher-token KL contribution on overlapped tokens.
        overlap_metrics["distillation/overlap_ratio"] = (valid_overlap_count.float().mean() / k).item()
        overlap_position_mask = response_mask_bool & (overlap_count > 0)
        if overlap_position_mask.any():
            overlap_metrics["distillation/overlap_token_advantage"] = (
                overlap_token_advantage[overlap_position_mask].mean().item()
            )
        else:
            overlap_metrics["distillation/overlap_token_advantage"] = 0.0

    # Log amount of mass in the top-k log probabilities for both student and teacher.
    student_mass = student_mass[response_mask_bool]
    teacher_mass = teacher_mass[response_mask_bool]
    distillation_metrics = {
        "distillation/student_mass": student_mass.mean().item(),
        "distillation/student_mass_min": Metric(AggregationType.MIN, student_mass.min()),
        "distillation/student_mass_max": Metric(AggregationType.MAX, student_mass.max()),
        "distillation/teacher_mass": teacher_mass.mean().item(),
        "distillation/teacher_mass_min": Metric(AggregationType.MIN, teacher_mass.min()),
        "distillation/teacher_mass_max": Metric(AggregationType.MAX, teacher_mass.max()),
        **overlap_metrics,
    }

    # Due to use of top-k, student and teacher distributions don't sum to 1 -> divergences can be negative.
    distillation_losses = distillation_losses.clamp_min(0.0)

    return distillation_losses, distillation_metrics


@register_distillation_loss(DistillationLossSettings(names=["reverse_kl_topk"], use_topk=True, use_student_topk=True))  # type: ignore[arg-type]
def compute_reverse_kl_topk(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Collect direct reverse-KL values computed on the student's top-k support."""
    distillation_losses = no_padding_2_padding(model_output["distillation_losses"], data)
    student_mass = no_padding_2_padding(model_output["student_mass"], data)
    teacher_mass = no_padding_2_padding(model_output["teacher_mass"], data)
    response_mask = data["response_mask"]
    response_mask_bool = (
        response_mask.bool().to_padded_tensor(False) if response_mask.is_nested else response_mask.bool()
    )
    assert distillation_losses.shape == student_mass.shape == teacher_mass.shape == response_mask_bool.shape

    valid_student_mass = student_mass[response_mask_bool]
    valid_teacher_mass = teacher_mass[response_mask_bool]
    distillation_metrics = {
        "distillation/student_mass": valid_student_mass.mean().item(),
        "distillation/student_mass_min": Metric(AggregationType.MIN, valid_student_mass.min()),
        "distillation/student_mass_max": Metric(AggregationType.MAX, valid_student_mass.max()),
        "distillation/teacher_mass": valid_teacher_mass.mean().item(),
        "distillation/teacher_mass_min": Metric(AggregationType.MIN, valid_teacher_mass.min()),
        "distillation/teacher_mass_max": Metric(AggregationType.MAX, valid_teacher_mass.max()),
    }
    return distillation_losses, distillation_metrics


def _pad_response_mask(
    response_mask: torch.Tensor,
    *,
    batch_size: int,
    target_response_len: int,
) -> torch.Tensor:
    """Return a dense boolean response mask with the requested width."""
    if response_mask.is_nested:
        dense_mask = response_mask.bool().to_padded_tensor(False)
    else:
        dense_mask = response_mask.bool()

    if dense_mask.ndim != 2 or dense_mask.shape[0] != batch_size:
        raise RuntimeError(
            f"Unexpected response_mask shape: shape={tuple(dense_mask.shape)}, expected batch_size={batch_size}."
        )

    current_len = dense_mask.shape[1]
    if current_len > target_response_len:
        raise RuntimeError(
            "response_mask is wider than student response logprobs: "
            f"mask_width={current_len}, student_width={target_response_len}."
        )
    if current_len == target_response_len:
        return dense_mask

    padded_mask = torch.zeros(
        (batch_size, target_response_len),
        dtype=torch.bool,
        device=dense_mask.device,
    )
    padded_mask[:, :current_len] = dense_mask
    return padded_mask


def _teacher_response_log_probs_to_padding(
    teacher_tensor: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    target_response_len: int,
) -> torch.Tensor:
    """
    Extract teacher log probabilities for the shared response tokens.

    The teacher and student may use different prompts. Therefore, the
    teacher tensor must be sliced with the teacher tensor's own sequence
    offsets, not with the student prompt lengths stored in ``data``.

    For a causal-LM full-sequence output, response-token log probabilities
    occupy ``[sequence_end - response_len - 1 : sequence_end - 1]``.
    """
    if teacher_tensor.is_nested:
        values = teacher_tensor.values()
        offsets = teacher_tensor.offsets()

        if response_mask.is_nested:
            response_lens = response_mask.offsets().diff()
        else:
            if response_mask.ndim != 2:
                raise RuntimeError(f"Expected a 2-D dense response_mask, but got shape={tuple(response_mask.shape)}.")
            response_lens = response_mask.to(torch.long).sum(dim=1)

        batch_size = offsets.numel() - 1
        if batch_size != response_lens.numel():
            raise RuntimeError(
                "Teacher/student batch-size mismatch: "
                f"teacher_batch_size={batch_size}, "
                f"response_mask_batch_size={response_lens.numel()}."
            )

        output_shape = (batch_size, target_response_len, *values.shape[1:])
        output = values.new_zeros(output_shape)

        for sample_idx, (resp_len_t, seq_start_t, seq_end_t) in enumerate(
            zip(response_lens, offsets[:-1], offsets[1:], strict=True)
        ):
            response_len = int(resp_len_t.item())
            sequence_start = int(seq_start_t.item())
            sequence_end = int(seq_end_t.item())
            sequence_len = sequence_end - sequence_start

            if response_len < 0 or response_len > target_response_len:
                raise RuntimeError(
                    "Invalid response length: "
                    f"sample={sample_idx}, response_len={response_len}, "
                    f"target_response_len={target_response_len}."
                )

            # The position before the first response token predicts that token,
            # hence the one-token left shift.
            start = sequence_end - response_len - 1
            stop = sequence_end - 1

            if start < sequence_start:
                raise RuntimeError(
                    "Teacher sequence is too short to contain the response "
                    "log probabilities with the required causal shift: "
                    f"sample={sample_idx}, sequence_len={sequence_len}, "
                    f"response_len={response_len}."
                )

            response_values = values[start:stop]
            if response_values.shape[0] != response_len:
                raise RuntimeError(
                    "Extracted teacher response length mismatch: "
                    f"sample={sample_idx}, expected={response_len}, "
                    f"actual={response_values.shape[0]}."
                )

            if response_len > 0:
                output[sample_idx, :response_len] = response_values

        return output

    # Dense tensors are accepted only when they are already response-aligned.
    if teacher_tensor.ndim not in (2, 3):
        raise RuntimeError(
            f"Expected dense teacher_logprobs with rank 2 or 3, but got shape={tuple(teacher_tensor.shape)}."
        )
    if teacher_tensor.shape[1] != target_response_len:
        raise RuntimeError(
            "Dense teacher_logprobs are not response-aligned. A dense full "
            "teacher sequence cannot be safely sliced because the teacher "
            "prompt lengths are not available here: "
            f"teacher_shape={tuple(teacher_tensor.shape)}, "
            f"target_response_len={target_response_len}."
        )
    return teacher_tensor


@register_distillation_loss(
    DistillationLossSettings(names=["kl", "k1", "abs", "mse", "k2", "low_var_kl", "k3"], use_estimator=True)
)  # type: ignore[arg-type]
def compute_distillation_loss_reverse_kl_estimator(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Compute the distillation loss and related metrics using single-sample KL estimators.

    Teacher and student may use different prompts, but they must score the
    same response token sequence. Student outputs are converted with the
    student sequence metadata, while teacher outputs are sliced using the
    teacher nested tensor's own offsets.

    Returns:
    - distillation_losses: (bsz, resp_len)
    - distillation_metrics: Dictionary of metrics.
    """
    student_log_probs = no_padding_2_padding(model_output["log_probs"], data)

    if student_log_probs.ndim != 2:
        raise RuntimeError(
            "Expected student response logprobs with shape [batch, response_len], "
            f"but got {tuple(student_log_probs.shape)}."
        )

    batch_size, target_response_len = student_log_probs.shape
    response_mask = data["response_mask"]

    teacher_log_probs = _teacher_response_log_probs_to_padding(
        data["teacher_logprobs"],
        response_mask,
        target_response_len=target_response_len,
    )

    if teacher_log_probs.ndim == 3:
        if teacher_log_probs.shape[-1] != 1:
            raise RuntimeError(
                "Single-sample KL estimation expects exactly one teacher "
                "logprob per token, "
                f"but got shape={tuple(teacher_log_probs.shape)}."
            )
        teacher_log_probs = teacher_log_probs.squeeze(-1)
    elif teacher_log_probs.ndim != 2:
        raise RuntimeError(f"Unexpected teacher response logprob shape: {tuple(teacher_log_probs.shape)}.")

    response_mask_bool = _pad_response_mask(
        response_mask,
        batch_size=batch_size,
        target_response_len=target_response_len,
    )

    if teacher_log_probs.shape != student_log_probs.shape:
        raise RuntimeError(
            "Teacher/student response logprob shape mismatch: "
            f"teacher={tuple(teacher_log_probs.shape)}, "
            f"student={tuple(student_log_probs.shape)}."
        )
    if response_mask_bool.shape != student_log_probs.shape:
        raise RuntimeError(
            "Response-mask/student-logprob shape mismatch: "
            f"mask={tuple(response_mask_bool.shape)}, "
            f"student={tuple(student_log_probs.shape)}."
        )

    loss_config: DistillationLossConfig = distillation_config.distillation_loss
    if loss_config.log_prob_min_clamp is not None:
        student_log_probs = student_log_probs.clamp_min(loss_config.log_prob_min_clamp)
        teacher_log_probs = teacher_log_probs.clamp_min(loss_config.log_prob_min_clamp)
    distillation_losses = kl_penalty(
        logprob=student_log_probs,
        ref_logprob=teacher_log_probs,
        kl_penalty=loss_config.loss_mode,
    )

    return distillation_losses, {}
