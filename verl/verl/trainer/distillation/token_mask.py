# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

from typing import TYPE_CHECKING, Any, Callable

import torch
from tensordict import TensorDict

from verl.workers.utils.padding import no_padding_2_padding

if TYPE_CHECKING:
    from verl.workers.config import DistillationTokenMaskConfig

TokenMaskFn = Callable[
    [torch.Tensor, torch.Tensor, "DistillationTokenMaskConfig", dict[str, Any], TensorDict], torch.Tensor
]

# Internal metric consumed by the FSDP engine before metrics are reported.
TOKEN_MASK_KEPT_TOKENS_KEY = "_distillation/token_mask/kept_tokens"

# Metrics computed with the original global response-token denominator and
# rescaled alongside the masked loss to use the global kept-token denominator.
TOKEN_MASK_NORMALIZED_METRICS = (
    "distillation/loss",
    "distillation/abs_loss",
    "distillation/kept_signed_gap_mean",
    "distillation/kept_positive_gap_ratio",
    "distillation/advantage_abs_mean",
    "distillation/advantage_clamped_abs_mean",
    "distillation/advantage_signed_mean",
    "distillation/advantage_sq_mean",
    "distillation/advantage_positive_ratio",
    "distillation/advantage_clamp_fraction",
    "distillation/advantage_positive_clamp_fraction",
    "distillation/advantage_negative_clamp_fraction",
    "distillation/advantage_clamp_excess_abs_mean",
)

TOKEN_MASK_REGISTRY: dict[str, TokenMaskFn] = {}


def register_token_mask(name: str) -> Callable[[TokenMaskFn], TokenMaskFn]:
    """Register a token-mask strategy."""

    def decorator(func: TokenMaskFn) -> TokenMaskFn:
        if name in TOKEN_MASK_REGISTRY:
            raise ValueError(f"Token-mask strategy '{name}' is already registered.")
        TOKEN_MASK_REGISTRY[name] = func
        return func

    return decorator


def compute_token_keep_mask(
    distillation_losses: torch.Tensor,
    response_mask: torch.Tensor,
    config: "DistillationTokenMaskConfig",
    model_output: dict[str, Any],
    data: TensorDict,
) -> torch.Tensor:
    """Return the effective boolean mask used to aggregate distillation loss."""
    try:
        mask_fn = TOKEN_MASK_REGISTRY[config.mode]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported token-mask mode: {config.mode}. Supported modes are: {list(TOKEN_MASK_REGISTRY)}"
        ) from exc

    keep_mask = mask_fn(distillation_losses, response_mask, config, model_output, data)
    if keep_mask.shape != response_mask.shape:
        raise ValueError(
            f"Token-mask strategy '{config.mode}' returned shape {keep_mask.shape}; expected {response_mask.shape}."
        )
    if keep_mask.dtype is not torch.bool:
        raise TypeError(f"Token-mask strategy '{config.mode}' must return a bool tensor, got {keep_mask.dtype}.")
    return response_mask.bool() & keep_mask


def compute_token_mask_metrics(
    response_mask: torch.Tensor, effective_response_mask: torch.Tensor
) -> dict[str, list[float] | list[int] | int]:
    """Collect per-response values that the metrics pipeline reduces to exact batch means."""
    masked_counts = (response_mask.bool() & ~effective_response_mask).sum(dim=-1)
    response_lengths = response_mask.sum(dim=-1)
    nonempty_responses = response_lengths > 0
    masked_ratios = masked_counts[nonempty_responses].float() / response_lengths[nonempty_responses].float()
    return {
        "distillation/token_mask/masked_count_mean": masked_counts[nonempty_responses].tolist(),
        "distillation/token_mask/masked_ratio_mean": masked_ratios.tolist(),
        TOKEN_MASK_KEPT_TOKENS_KEY: effective_response_mask.sum().item(),
    }


def apply_token_mask_batch_normalization(
    module: torch.nn.Module,
    output_lst: list[dict],
    batch_num_tokens: torch.Tensor,
    dp_group,
    scale_gradients: bool,
) -> float:
    """Renormalize a masked pure-distillation batch by its global kept-token count."""
    kept_counts = []
    for output in output_lst:
        metrics = output.get("metrics", {})
        if TOKEN_MASK_KEPT_TOKENS_KEY in metrics:
            kept_counts.append(metrics.pop(TOKEN_MASK_KEPT_TOKENS_KEY))

    if not kept_counts:
        return 1.0
    if len(kept_counts) != len(output_lst):
        raise RuntimeError("Token-mask kept-token metadata is missing from one or more FSDP micro-batches.")

    global_kept_tokens = torch.tensor(sum(kept_counts), device=batch_num_tokens.device, dtype=torch.float32)
    if dp_group is not None:
        torch.distributed.all_reduce(global_kept_tokens, op=torch.distributed.ReduceOp.SUM, group=dp_group)

    kept_tokens = global_kept_tokens.item()
    normalization_scale = batch_num_tokens.item() / kept_tokens if kept_tokens > 0 else 0.0

    if scale_gradients:
        with torch.no_grad():
            for parameter in module.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(normalization_scale)

    # Keep reported masked metrics aligned with the global kept-token objective.
    for output in output_lst:
        if "loss" in output:
            output["loss"] *= normalization_scale
        metrics = output.get("metrics", {})
        for metric_name in TOKEN_MASK_NORMALIZED_METRICS:
            metric = metrics.get(metric_name)
            if metric is not None:
                metric.values = [value * normalization_scale for value in metric.values]

    return normalization_scale


@register_token_mask("none")
def _keep_all_tokens(
    distillation_losses: torch.Tensor,
    response_mask: torch.Tensor,
    config: "DistillationTokenMaskConfig",
    model_output: dict[str, Any],
    data: TensorDict,
) -> torch.Tensor:
    del distillation_losses, config, model_output, data
    return torch.ones_like(response_mask, dtype=torch.bool)


@register_token_mask("kl_threshold")
def _keep_tokens_below_kl_threshold(
    distillation_losses: torch.Tensor,
    response_mask: torch.Tensor,
    config: "DistillationTokenMaskConfig",
    model_output: dict[str, Any],
    data: TensorDict,
) -> torch.Tensor:
    del response_mask, model_output, data
    assert config.threshold is not None
    # The mask is a selection decision and must not introduce a gradient path.
    # Equality is masked. Use the absolute per-token loss so signed estimators
    # cannot bypass the threshold merely because their value is negative.
    return distillation_losses.detach().abs() < config.threshold


@register_token_mask("abs_log_prob_gap_min")
def _keep_tokens_at_or_above_absolute_log_prob_gap(
    distillation_losses: torch.Tensor,
    response_mask: torch.Tensor,
    config: "DistillationTokenMaskConfig",
    model_output: dict[str, Any],
    data: TensorDict,
) -> torch.Tensor:
    """Keep k1 tokens whose absolute Student/Teacher log-prob gap is large enough."""
    del response_mask, model_output, data
    assert config.threshold is not None
    # This mode is config-gated to loss_mode="k1", where the per-token loss is
    # exactly student_log_prob - teacher_log_prob. The selection decision is
    # detached, but gradients for kept tokens still flow through the PG loss.
    # Equality is masked: only abs(logp_student - logp_teacher) > threshold is kept.
    absolute_gap = distillation_losses.detach().abs()
    return absolute_gap > config.threshold


@register_token_mask("kl_threshold_and_teacher_undercoverage")
def _keep_tokens_unless_kl_and_teacher_undercoverage_are_high(
    distillation_losses: torch.Tensor,
    response_mask: torch.Tensor,
    config: "DistillationTokenMaskConfig",
    model_output: dict[str, Any],
    data: TensorDict,
) -> torch.Tensor:
    del response_mask
    assert config.threshold is not None
    assert config.teacher_mass_threshold is not None

    teacher_undercoverage_mass = model_output.get("teacher_undercoverage_mass")
    if teacher_undercoverage_mass is None:
        raise RuntimeError(
            "teacher_undercoverage_mass is missing from model output. The "
            "kl_threshold_and_teacher_undercoverage mask requires the non-fused "
            "FSDP forward_kl_topk path."
        )
    teacher_undercoverage_mass = no_padding_2_padding(teacher_undercoverage_mass, data)
    if teacher_undercoverage_mass.shape != distillation_losses.shape:
        raise RuntimeError(
            "Teacher undercoverage and distillation-loss shapes do not match: "
            f"{teacher_undercoverage_mass.shape} != {distillation_losses.shape}."
        )

    # Mask only the intersection. Equality triggers the KL condition, while the
    # teacher-mass condition is deliberately strict as defined by U_t(delta).
    should_mask = (distillation_losses.detach() >= config.threshold) & (
        teacher_undercoverage_mass.detach() > config.teacher_mass_threshold
    )
    return ~should_mask
