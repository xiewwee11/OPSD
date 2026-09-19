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

import math
from dataclasses import is_dataclass
from typing import Any, Optional

from omegaconf import DictConfig, ListConfig, OmegaConf

__all__ = ["omega_conf_to_dataclass", "validate_config"]


def omega_conf_to_dataclass(config: DictConfig | dict, dataclass_type: Optional[type[Any]] = None) -> Any:
    """
    Convert an OmegaConf DictConfig to a dataclass.

    Args:
        config: The OmegaConf DictConfig or dict to convert.
        dataclass_type: The dataclass type to convert to. When dataclass_type is None,
            the DictConfig must contain _target_ to be instantiated via hydra.instantiate API.

    Returns:
        The dataclass instance.
    """
    # Got an empty config
    if not config:
        return dataclass_type if dataclass_type is None else dataclass_type()
    # Got an object
    if not isinstance(config, DictConfig | ListConfig | dict | list):
        return config

    if dataclass_type is None:
        assert "_target_" in config, (
            "When dataclass_type is not provided, config must contain _target_. "
            "See trainer/config/ppo_trainer.yaml algorithm section for an example. "
            f"Got config: {config}"
        )
        from hydra.utils import instantiate

        return instantiate(config, _convert_="partial")

    if not is_dataclass(dataclass_type):
        raise ValueError(f"{dataclass_type} must be a dataclass")
    cfg = OmegaConf.create(config)  # in case it's a dict
    # pop _target_ to avoid hydra instantiate error, as most dataclass do not have _target_
    # Updated (vermouth1992) We add _target_ to BaseConfig so that it is compatible.
    # Otherwise, this code path can't support recursive instantiation.
    # if "_target_" in cfg:
    #     cfg.pop("_target_")
    cfg_from_dataclass = OmegaConf.structured(dataclass_type)
    # let cfg override the existing vals in `cfg_from_dataclass`
    cfg_merged = OmegaConf.merge(cfg_from_dataclass, cfg)
    # now convert to `dataclass_type`
    config_object = OmegaConf.to_object(cfg_merged)
    return config_object


def update_dict_with_config(dictionary: dict, config: DictConfig):
    for key in dictionary:
        if hasattr(config, key):
            dictionary[key] = getattr(config, key)


def _validate_teacher_continuation_config(config: DictConfig) -> None:
    continuation = config.get("distillation", {}).get("continuation", {})
    if not continuation.get("enabled", False):
        return

    distillation = config.distillation
    loss = distillation.distillation_loss
    rollout = config.actor_rollout_ref.rollout
    trainer = config.trainer
    if not distillation.enabled:
        raise ValueError("Teacher continuation requires distillation.enabled=true.")
    if not trainer.get("use_v1", False) or trainer.get("v1", {}).get("trainer_mode") != "sync":
        raise ValueError("Teacher continuation currently requires V1 sync trainer mode.")
    if rollout.name != "vllm":
        raise ValueError("Teacher continuation currently requires the vLLM rollout engine.")
    if rollout.multi_turn.enable or rollout.agent.default_agent_loop != "single_turn_agent":
        raise ValueError("Teacher continuation currently supports only the single_turn_agent without multi-turn.")
    if len(distillation.teacher_models) != 1:
        raise ValueError("Teacher continuation currently supports exactly one Teacher configuration.")
    if loss.loss_mode != "k1" or not loss.use_policy_gradient:
        raise ValueError("Teacher continuation requires sampled-token k1 policy-gradient distillation.")
    if isinstance(rollout.temperature, bool) or not math.isfinite(rollout.temperature) or rollout.temperature <= 0:
        raise ValueError("Teacher continuation requires a finite positive rollout temperature.")
    student_prompt_temperature = rollout.get("prompt_logprob_temperature", 1.0)
    if not math.isclose(student_prompt_temperature, rollout.temperature, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            "Teacher continuation requires actor rollout and Student prompt-logprob temperatures to match, "
            f"got temperature={rollout.temperature} and prompt_logprob_temperature={student_prompt_temperature}."
        )
    if rollout.top_p != 1.0 or rollout.top_k != -1:
        raise ValueError("Teacher continuation requires the complete rollout distribution (top_p=1.0, top_k=-1).")
    if not rollout.calculate_log_probs:
        raise ValueError("Teacher continuation requires actor_rollout_ref.rollout.calculate_log_probs=true.")
    if not rollout.enable_prefix_caching:
        raise ValueError("Teacher continuation requires actor_rollout_ref.rollout.enable_prefix_caching=true.")
    if rollout.logprobs_mode != "processed_logprobs":
        raise ValueError("Teacher continuation requires rollout.logprobs_mode='processed_logprobs'.")
    if rollout.max_model_len is None:
        raise ValueError("Teacher continuation requires an explicit actor_rollout_ref.rollout.max_model_len.")

    if distillation.sync_teacher_weights:
        if distillation.n_gpus_per_node != 0 or distillation.nnodes != 0:
            raise ValueError("Synchronized Teacher continuation must not allocate a dedicated Teacher resource pool.")
        return

    if distillation.n_gpus_per_node <= 0 or distillation.nnodes <= 0:
        raise ValueError("Dedicated Teacher continuation requires a non-empty Teacher resource pool.")
    teacher_model = next(iter(distillation.teacher_models.values()))
    if teacher_model.model_path is None:
        raise ValueError("Dedicated Teacher continuation requires distillation.teacher_models.*.model_path.")
    teacher_inference = teacher_model.inference
    if teacher_inference.name != "vllm":
        raise ValueError("Dedicated Teacher continuation currently requires a vLLM Teacher inference engine.")
    teacher_prompt_temperature = teacher_inference.get("prompt_logprob_temperature", 1.0)
    if (
        isinstance(teacher_inference.temperature, bool)
        or not math.isfinite(teacher_inference.temperature)
        or teacher_inference.temperature <= 0
    ):
        raise ValueError("Dedicated Teacher continuation requires a finite positive Teacher temperature.")
    if not math.isclose(teacher_prompt_temperature, teacher_inference.temperature, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            "Dedicated Teacher continuation requires its Teacher scoring temperatures to match, "
            f"got Teacher prompt_logprob_temperature={teacher_prompt_temperature} "
            f"and inference.temperature={teacher_inference.temperature}."
        )
    if not teacher_inference.enable_prefix_caching:
        raise ValueError("Dedicated Teacher continuation requires Teacher inference prefix caching.")
    if teacher_inference.max_model_len is None:
        raise ValueError("Dedicated Teacher continuation requires an explicit Teacher inference max_model_len.")
    if teacher_inference.get("logprobs_mode", "processed_logprobs") != "processed_logprobs":
        raise ValueError("Dedicated Teacher continuation requires Teacher logprobs_mode='processed_logprobs'.")

    teacher_update_mode = distillation.get("teacher_update_mode", "fixed")
    if teacher_update_mode == "epoch":
        actor_checkpoint_engine = rollout.get("checkpoint_engine", {})
        teacher_checkpoint_engine = teacher_inference.get("checkpoint_engine", {})
        actor_backend = actor_checkpoint_engine.get("backend", "naive")
        teacher_backend = teacher_checkpoint_engine.get("backend", "naive")
        if actor_backend == "naive":
            raise ValueError(
                "Epoch Teacher refresh requires a cross-worker checkpoint engine; set "
                "actor_rollout_ref.rollout.checkpoint_engine.backend=nccl."
            )
        if teacher_backend != actor_backend:
            raise ValueError(
                "Epoch Teacher refresh requires matching Student/Teacher checkpoint-engine backends, got "
                f"Student={actor_backend!r}, Teacher={teacher_backend!r}."
            )


def validate_config(
    config: DictConfig,
    use_reference_policy: bool,
    use_critic: bool,
) -> None:
    """Validate an OmegaConf DictConfig.

    Args:
        config (DictConfig): The OmegaConf DictConfig to validate.
        use_reference_policy (bool): is ref policy needed
        use_critic (bool): is critic needed
    """
    # number of GPUs total
    n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes
    _validate_teacher_continuation_config(config)

    if not config.actor_rollout_ref.actor.use_dynamic_bsz:
        if config.actor_rollout_ref.actor.strategy == "megatron":
            model_parallel_size = (
                config.actor_rollout_ref.actor.megatron.tensor_model_parallel_size
                * config.actor_rollout_ref.actor.megatron.pipeline_model_parallel_size
            )
            assert (
                n_gpus % (model_parallel_size * config.actor_rollout_ref.actor.megatron.context_parallel_size) == 0
            ), (
                f"n_gpus ({n_gpus}) must be divisible by model_parallel_size ({model_parallel_size}) times "
                f"context_parallel_size ({config.actor_rollout_ref.actor.megatron.context_parallel_size})"
            )
            megatron_dp = n_gpus // (
                model_parallel_size * config.actor_rollout_ref.actor.megatron.context_parallel_size
            )
            minimal_bsz = megatron_dp * config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu
        else:
            minimal_bsz = n_gpus

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % minimal_bsz == 0, (
            f"real_train_batch_size ({real_train_batch_size}) must be divisible by minimal possible batch size "
            f"({minimal_bsz})"
        )

    # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
    # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
    def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
        """Validate mutually exclusive micro batch size configuration options.

        Ensures that users don't set both deprecated micro_batch_size and
        the new micro_batch_size_per_gpu parameters simultaneously.

        Args:
            mbs: Deprecated micro batch size parameter value.
            mbs_per_gpu: New micro batch size per GPU parameter value.
            name (str): Configuration section name for error messages.

        Raises:
            ValueError: If both parameters are set or neither is set.
        """
        settings = {
            "actor_rollout_ref.ref": "log_prob_micro_batch_size",
            "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
        }

        if name in settings:
            param = settings[name]
            param_per_gpu = f"{param}_per_gpu"

            if mbs is None and mbs_per_gpu is None:
                raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

            if mbs is not None and mbs_per_gpu is not None:
                raise ValueError(
                    f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove "
                    f"'{name}.{param}' because only '*_{param_per_gpu}' is supported (the former is deprecated)."
                )

    # Actor validation done in ActorConfig.__post_init__ and validate()
    actor_config = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    actor_config.validate(n_gpus, config.data.train_batch_size, config.actor_rollout_ref.model)

    token_mask_config = config.get("distillation", {}).get("distillation_loss", {}).get("token_mask", {})
    token_mask_mode = token_mask_config.get("mode", "none")
    if token_mask_mode != "none":
        distillation_loss_config = config.distillation.distillation_loss
        if token_mask_mode == "abs_log_prob_gap_min":
            if (
                distillation_loss_config.loss_mode != "k1"
                or not distillation_loss_config.use_policy_gradient
                or distillation_loss_config.use_task_rewards
            ):
                raise ValueError(
                    "token_mask.mode='abs_log_prob_gap_min' requires loss_mode='k1', "
                    "use_policy_gradient=True, and use_task_rewards=False."
                )
        else:
            if distillation_loss_config.loss_mode != "forward_kl_topk":
                raise ValueError("KL-based distillation token masking requires loss_mode='forward_kl_topk'.")
            if distillation_loss_config.use_policy_gradient or distillation_loss_config.use_task_rewards:
                raise ValueError(
                    "KL-based distillation token masking requires direct distillation with "
                    "use_policy_gradient=False and use_task_rewards=False."
                )
        if actor_config.strategy not in {"fsdp", "fsdp2"}:
            raise ValueError("Distillation token masking currently supports only FSDP/FSDP2 actors.")
        if actor_config.loss_agg_mode != "token-mean":
            raise ValueError("Distillation token masking currently requires actor.loss_agg_mode='token-mean'.")
        if (
            token_mask_mode == "kl_threshold_and_teacher_undercoverage"
            and actor_config.use_fused_kernels
        ):
            raise ValueError(
                "kl_threshold_and_teacher_undercoverage token masking requires "
                "actor/model use_fused_kernels=False."
            )

    if not config.actor_rollout_ref.actor.use_dynamic_bsz:
        if use_reference_policy:
            # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.ref",
            )

        #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
        check_mutually_exclusive(
            config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
            config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
            "actor_rollout_ref.rollout",
        )

    if config.algorithm.get("use_kl_in_reward", False) and config.actor_rollout_ref.actor.use_kl_loss:
        print("NOTICE: You have both enabled in-reward kl and kl loss.")

    # critic
    if use_critic:
        critic_config = omega_conf_to_dataclass(config.critic)
        critic_config.validate(n_gpus, config.data.train_batch_size)

    if config.data.get("val_batch_size", None) is not None:
        print(
            "WARNING: val_batch_size is deprecated."
            + " Validation datasets are sent to inference engines as a whole batch,"
            + " which will schedule the memory themselves."
        )

    # check eval config
    if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
        assert config.actor_rollout_ref.rollout.temperature > 0, (
            "validation gen temperature should be greater than 0 when enabling do_sample"
        )

    # check LoRA rank in vLLM
    lora_config = config.actor_rollout_ref.model.get("lora", {})
    lora_rank = lora_config.get("rank", 0)
    if lora_rank <= 0:
        lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
    if lora_config.get("merge", False):
        lora_rank = 0
    if lora_rank > 0 and config.actor_rollout_ref.rollout.name == "vllm":
        from verl.workers.rollout.vllm_rollout.utils import get_vllm_max_lora_rank

        get_vllm_max_lora_rank(lora_rank)

    print("[validate_config] All configuration checks passed successfully!")
