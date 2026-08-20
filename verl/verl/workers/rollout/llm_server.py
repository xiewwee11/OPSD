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
"""
Utility classes for manage and request LLM servers:
- LLMServerManager: manage life-cycle of LLM servers, including launch, tear-down replicas.
- LLMServerClient: proxy client to request LLM servers, used by AgentLoopWorker.
- GlobalRequestLoadBalancer: global load balancer for LLMServerClient.
"""

import asyncio
import hashlib
import logging
import os
from typing import Any, Optional
from uuid import uuid4

import ray
import torch
from cachetools import LRUCache
from omegaconf import DictConfig

from verl.single_controller.ray.base import RayResourcePool, RayWorkerGroup
from verl.utils import normalize_token_ids
from verl.utils.ray_utils import auto_await
from verl.utils.rollout_trace import rollout_trace_op
from verl.workers.rollout.replica import RolloutReplica, TokenOutput, get_rollout_replica_class
from verl.workers.rollout.utils import update_prometheus_config

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

DEFAULT_ROUTING_CACHE_SIZE = 10000


@ray.remote
class GlobalRequestLoadBalancer:
    """Global adaptive load balancer shared by all AgentLoopWorkers.

    Routing rules:
    1. ``request_id`` is sticky: retries or later turns of the same trajectory
       stay on the same active server.
    2. When ``routing_group_id`` and ``rollout_id`` are provided, different
       rollouts of the same prompt are spread across different active servers
       whenever possible.
    3. New assignments prefer the least-loaded eligible server.
    4. The active server list is read dynamically, so changing the number of
       rollout replicas does not require changing routing code.
    5. If the rollout count exceeds the number of active servers, servers are
       reused with least-loaded selection.
    """

    def __init__(
        self,
        servers: dict[str, ray.actor.ActorHandle],
        max_cache_size: int = DEFAULT_ROUTING_CACHE_SIZE,
        full_determinism: bool = False,
    ):
        if not servers:
            raise ValueError("servers must be non-empty")
        if max_cache_size <= 0:
            raise ValueError("max_cache_size must be positive")

        self._servers: dict[str, ray.actor.ActorHandle] = dict(servers)
        self._inflight_requests: dict[str, int] = {sid: 0 for sid in servers}

        # request_id -> server_id, used for trajectory-level sticky routing.
        self._request_id_to_server: LRUCache = LRUCache(maxsize=max_cache_size)

        # routing_group_id -> {rollout_id: server_id}. This allows rollouts from
        # one prompt to avoid one another while still adapting to any number of
        # active replicas. The cache is bounded to prevent unbounded growth.
        self._group_assignments: LRUCache = LRUCache(maxsize=max_cache_size)

        self._full_determinism = full_determinism
        self._round_robin_cursor = 0
        self._assignment_counts: dict[str, int] = {sid: 0 for sid in servers}

        # Enable temporary diagnostics with: export VERL_LB_DEBUG=1
        self._debug = os.getenv("VERL_LB_DEBUG", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

    def _server_ids(self) -> list[str]:
        """Return active server IDs in stable insertion order."""
        return list(self._inflight_requests.keys())

    @staticmethod
    def _stable_hash(value: str) -> int:
        """Return a process-independent hash for deterministic tie-breaking."""
        digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, byteorder="big", signed=False)

    def _select_round_robin_candidate(self, candidates: list[str]) -> str:
        """Select one candidate fairly in active-server insertion order."""
        if not candidates:
            raise RuntimeError("No candidates available for routing")

        server_ids = self._server_ids()
        if not server_ids:
            raise RuntimeError("No active servers in load balancer")

        candidate_set = set(candidates)
        start = self._round_robin_cursor % len(server_ids)

        for offset in range(len(server_ids)):
            index = (start + offset) % len(server_ids)
            server_id = server_ids[index]
            if server_id in candidate_set:
                self._round_robin_cursor = (index + 1) % len(server_ids)
                return server_id

        raise RuntimeError(
            "Failed to select routing candidate: "
            f"candidates={candidates}, active_servers={server_ids}"
        )

    def _select_least_loaded(
        self,
        candidates: list[str],
        *,
        tie_key: str,
    ) -> tuple[str, list[str]]:
        """Select a least-loaded server from ``candidates``."""
        active_candidates = [
            sid for sid in candidates if sid in self._inflight_requests
        ]
        if not active_candidates:
            raise RuntimeError("No active candidates available for routing")

        min_load = min(self._inflight_requests[sid] for sid in active_candidates)
        least_loaded = [
            sid
            for sid in active_candidates
            if self._inflight_requests[sid] == min_load
        ]

        if len(least_loaded) == 1:
            server_id = least_loaded[0]
            if not self._full_determinism:
                # Advance the global cursor so later ties do not repeatedly
                # restart from the same server.
                server_ids = self._server_ids()
                if server_id in server_ids:
                    index = server_ids.index(server_id)
                    self._round_robin_cursor = (index + 1) % len(server_ids)
        elif self._full_determinism:
            server_id = least_loaded[
                self._stable_hash(tie_key) % len(least_loaded)
            ]
        else:
            server_id = self._select_round_robin_candidate(least_loaded)

        return server_id, least_loaded

    def _get_group_assignments(self, group_key: str) -> dict[int, str]:
        """Return a group's valid rollout assignments, removing stale servers."""
        assignments = dict(self._group_assignments.get(group_key, {}))
        assignments = {
            rollout_id: server_id
            for rollout_id, server_id in assignments.items()
            if server_id in self._servers
        }

        # Reinsert to refresh LRU order and retain only valid assignments.
        self._group_assignments[group_key] = assignments
        return assignments

    def _record_assignment(self, server_id: str) -> None:
        self._assignment_counts[server_id] = (
            self._assignment_counts.get(server_id, 0) + 1
        )

    def _debug_log(
        self,
        event: str,
        *,
        request_id: Optional[str] = None,
        server_id: Optional[str] = None,
        routing_group_id: Optional[str] = None,
        rollout_id: Optional[int] = None,
        candidates: Optional[list[str]] = None,
    ) -> None:
        if not self._debug:
            return

        request_text = request_id[:12] if request_id else "-"
        group_text = (
            str(routing_group_id)[:32]
            if routing_group_id is not None
            else "-"
        )
        # print(
        #     "[GlobalLoadBalancer] "
        #     f"event={event} "
        #     f"request_id={request_text} "
        #     f"group={group_text} "
        #     f"rollout_id={rollout_id} "
        #     f"server={server_id} "
        #     f"candidates={candidates} "
        #     f"inflight={dict(self._inflight_requests)} "
        #     f"assignments={dict(self._assignment_counts)}",
        #     flush=True,
        # )

    def acquire_server(
        self,
        request_id: str,
        routing_group_id: Optional[str] = None,
        rollout_id: Optional[int] = None,
    ) -> tuple[str, ray.actor.ActorHandle]:
        """Atomically acquire an active server.

        Args:
            request_id:
                Trajectory-level sticky identifier. Reusing this identifier
                keeps subsequent calls on the same active server.
            routing_group_id:
                Identifier shared by all rollouts of one prompt.
            rollout_id:
                Rollout/session index inside ``routing_group_id``.

        Returns:
            ``(server_id, actor_handle)``.
        """
        if not request_id:
            raise ValueError("request_id must be a non-empty string")
        if not self._servers:
            raise RuntimeError("No available servers in load balancer")

        # 1. Strongest rule: trajectory-level sticky routing.
        if request_id in self._request_id_to_server:
            sticky_server = self._request_id_to_server[request_id]
            if sticky_server in self._servers:
                self._inflight_requests[sticky_server] += 1
                self._record_assignment(sticky_server)
                self._debug_log(
                    "acquire_request_sticky",
                    request_id=request_id,
                    server_id=sticky_server,
                    routing_group_id=routing_group_id,
                    rollout_id=rollout_id,
                )
                return sticky_server, self._servers[sticky_server]

            # The server was removed; invalidate the stale sticky entry.
            del self._request_id_to_server[request_id]

        server_ids = self._server_ids()
        group_key: Optional[str] = None
        normalized_rollout_id: Optional[int] = None

        # 2. Group-aware adaptive routing for rollout traffic.
        if routing_group_id is not None and rollout_id is not None:
            group_key = str(routing_group_id)
            normalized_rollout_id = int(rollout_id)
            group_assignments = self._get_group_assignments(group_key)

            assigned_server = group_assignments.get(normalized_rollout_id)
            if assigned_server in self._servers:
                server_id = assigned_server
                least_loaded = [server_id]
                event = "acquire_group_sticky"
            else:
                used_servers = {
                    sid
                    for sid in group_assignments.values()
                    if sid in self._servers
                }

                # Spread sibling rollouts across distinct replicas whenever
                # enough replicas are available.
                unused_servers = [
                    sid for sid in server_ids if sid not in used_servers
                ]
                eligible_servers = unused_servers or server_ids

                server_id, least_loaded = self._select_least_loaded(
                    eligible_servers,
                    tie_key=f"{group_key}:{normalized_rollout_id}",
                )
                group_assignments[normalized_rollout_id] = server_id
                self._group_assignments[group_key] = group_assignments
                event = "acquire_adaptive"

        # 3. Generic traffic (e.g. teacher server) uses least-loaded routing.
        else:
            server_id, least_loaded = self._select_least_loaded(
                server_ids,
                tie_key=request_id,
            )
            event = "acquire_generic"

        self._request_id_to_server[request_id] = server_id
        self._inflight_requests[server_id] += 1
        self._record_assignment(server_id)

        self._debug_log(
            event,
            request_id=request_id,
            server_id=server_id,
            routing_group_id=group_key,
            rollout_id=normalized_rollout_id,
            candidates=least_loaded,
        )
        return server_id, self._servers[server_id]

    def release_server(self, server_id: str) -> None:
        """Release one in-flight request from ``server_id``."""
        if server_id not in self._inflight_requests:
            self._debug_log("release_unknown", server_id=server_id)
            return

        if self._inflight_requests[server_id] <= 0:
            self._debug_log("release_at_zero", server_id=server_id)
            return

        self._inflight_requests[server_id] -= 1
        self._debug_log("release", server_id=server_id)

    def add_servers(self, servers: dict[str, ray.actor.ActorHandle]) -> None:
        """Add or refresh servers without changing routing code."""
        for server_id, handle in servers.items():
            self._servers[server_id] = handle
            self._inflight_requests.setdefault(server_id, 0)
            self._assignment_counts.setdefault(server_id, 0)

        if self._inflight_requests:
            self._round_robin_cursor %= len(self._inflight_requests)
        else:
            self._round_robin_cursor = 0

        logger.info("[GlobalLoadBalancer] added/refreshed %s servers", len(servers))

    def remove_servers(self, server_ids: list[str]) -> None:
        """Remove servers and invalidate group assignments that reference them."""
        removed = set(server_ids)
        for server_id in removed:
            self._inflight_requests.pop(server_id, None)
            self._servers.pop(server_id, None)
            self._assignment_counts.pop(server_id, None)

        # Request-level sticky entries are invalidated lazily on the next
        # acquire. Group entries are cleaned eagerly because they are bounded
        # and server removal is rare.
        for group_key, assignments in list(self._group_assignments.items()):
            valid_assignments = {
                rollout_id: server_id
                for rollout_id, server_id in assignments.items()
                if server_id not in removed and server_id in self._servers
            }
            if valid_assignments:
                self._group_assignments[group_key] = valid_assignments
            else:
                del self._group_assignments[group_key]

        if self._inflight_requests:
            self._round_robin_cursor %= len(self._inflight_requests)
        else:
            self._round_robin_cursor = 0

        logger.info("[GlobalLoadBalancer] removed %s servers", len(removed))

    def get_inflight_count(self, server_id: str) -> int:
        return self._inflight_requests.get(server_id, 0)

    def get_all_servers(self) -> list[str]:
        return self._server_ids()

    def get_status(self) -> dict[str, Any]:
        """Return current routing state for diagnostics."""
        return {
            "servers": dict(self._inflight_requests),
            "assignment_counts": dict(self._assignment_counts),
            "total_inflight": sum(self._inflight_requests.values()),
            "total_assignments": sum(self._assignment_counts.values()),
            "active_servers": len(self._inflight_requests),
            "active_groups": len(self._group_assignments),
            "registered_handles": list(self._servers.keys()),
            "round_robin_cursor": self._round_robin_cursor,
            "full_determinism": self._full_determinism,
        }


class LLMServerClient:
    """
    A class to manage multiple OpenAI compatible LLM servers. This class provides
    - Load balance: least in-flight requests load balancing via global coordination
    - Sticky session: send multi-turn chat completions to same server for automatic prefix caching
    """

    def __init__(
        self,
        config: DictConfig,
        load_balancer_handle: ray.actor.ActorHandle = None,
        **kwargs,
    ):
        """Initialize the LLMServerClient.

        Args:
            config (DictConfig): whole config for main entrypoint.
            load_balancer_handle (ray.actor.ActorHandle): shared global load balancer actor
                that also holds the server-handle registry. Optional; subclasses that
                manage server routing externally can pass None.
        """
        self.config = config
        self._load_balancer = load_balancer_handle

    async def _acquire_server(
        self,
        request_id: str,
        routing_group_id: Optional[str] = None,
        rollout_id: Optional[int] = None,
    ) -> tuple[str, ray.actor.ActorHandle]:
        # Atomic acquire: routing metadata is interpreted only by the global
        # load balancer and is never forwarded to the underlying LLM server.
        server_id, handle = await self._load_balancer.acquire_server.remote(
            request_id=request_id,
            routing_group_id=routing_group_id,
            rollout_id=rollout_id,
        )
        return server_id, handle

    def _release_server(self, server_id: str) -> None:
        # Fire-and-forget: release is just a counter decrement, no need to await.
        # Awaiting here risks blocking the finally clause if the LB actor is unresponsive.
        self._load_balancer.release_server.remote(server_id=server_id)

    @rollout_trace_op
    async def generate(
        self,
        request_id,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> TokenOutput:
        """Generate tokens from prompt ids.

        Args:
            request_id (str): request id for sticky session.
            prompt_ids (List[int]): List of prompt token ids.
            sampling_params (Dict[str, Any]): Sampling parameters for the chat completion.

        Returns:
            TokenOutput | DiffusionOutput: token or diffusion output
        """
        # Internal routing hints. They must be removed before forwarding
        # ``kwargs`` to vLLM/SGLang/TensorRT-LLM.
        routing_group_id = kwargs.pop("routing_group_id", None)
        rollout_id = kwargs.pop("rollout_id", None)

        # Backward compatibility with the earlier fixed-slot patch: ignore a
        # stale caller-side slot rather than leaking an unsupported argument to
        # the rollout server. Adaptive routing is now controlled by group/id.
        kwargs.pop("server_slot", None)

        server_id, server = await self._acquire_server(
            request_id=request_id,
            routing_group_id=routing_group_id,
            rollout_id=rollout_id,
        )
        try:
            multimodal_kwargs = {}
            if audio_data is not None:
                multimodal_kwargs["audio_data"] = audio_data
            if mm_processor_kwargs:
                multimodal_kwargs["mm_processor_kwargs"] = mm_processor_kwargs
            # priority is only supported by vLLM rollout server.
            priority = kwargs.pop("priority", 0)
            priority_kwargs = (
                {"priority": priority} if priority != 0 and self.config.actor_rollout_ref.rollout.name == "vllm" else {}
            )
            output: TokenOutput = await server.generate.remote(
                request_id=uuid4().hex,  # use new request_id for each turn
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                image_data=image_data,
                video_data=video_data,
                **multimodal_kwargs,
                **priority_kwargs,
                **kwargs,
            )
            global_steps = output.extra_fields.get("global_steps")
            output.extra_fields.setdefault("min_global_steps", global_steps)
            output.extra_fields.setdefault("max_global_steps", global_steps)
            return output
        finally:
            self._release_server(server_id)


class FullyAsyncLLMServerClient(LLMServerClient):
    """FullyLLMServerClient supports resume generation on partial rollout, making rollout interruption
    invisible to the AgentLoop.
    """

    @rollout_trace_op
    async def generate(
        self,
        request_id,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> TokenOutput:
        """Generate tokens from prompt ids.

        Args:
            request_id (str): request id for sticky session.
            prompt_ids (List[int]): List of prompt token ids.
            sampling_params (Dict[str, Any]): Sampling parameters for the chat completion.
            image_data (Optional[List[Any]]): Image data for the chat completion.
            video_data (Optional[List[Any]]): Video data for the chat completion.
            audio_data (Optional[List[Any]]): Audio data for the chat completion.
            mm_processor_kwargs (Optional[Dict[str, Any]]): Multimodal processor kwargs.

        Returns:
            TokenOutput: token output
        """
        prompt_ids = normalize_token_ids(prompt_ids)

        limit_key = None
        if "max_tokens" in sampling_params:
            limit_key = "max_tokens"
        elif "max_new_tokens" in sampling_params:
            limit_key = "max_new_tokens"
        original_max_tokens = sampling_params.get(limit_key) if limit_key else None

        final_output = TokenOutput(
            token_ids=[],
            log_probs=[],
            num_preempted=0,
        )
        min_global_steps, max_global_steps = None, None

        while True:
            # 1. generate tokens
            output = await super().generate(
                request_id=request_id,
                prompt_ids=prompt_ids + final_output.token_ids,
                sampling_params=sampling_params,
                image_data=image_data,
                video_data=video_data,
                audio_data=audio_data,
                mm_processor_kwargs=mm_processor_kwargs,
                **kwargs,
            )

            # 2. merge output into final_output
            final_output.token_ids.extend(output.token_ids)
            if output.log_probs is not None:
                final_output.log_probs.extend(output.log_probs)
            if "student_topk_ids" in output.extra_fields:
                final_output.extra_fields.setdefault("student_topk_ids", []).extend(
                    output.extra_fields["student_topk_ids"]
                )
            # On partial rollout resume the model version may differ, so keep
            # existing routing and only append routing for newly generated tokens.
            if output.routed_experts is not None and len(output.token_ids) > 0:
                if final_output.routed_experts is None:
                    final_output.routed_experts = output.routed_experts
                else:
                    final_output.routed_experts = torch.cat(
                        [final_output.routed_experts, output.routed_experts[-len(output.token_ids) :]],
                        dim=0,
                    )
            if output.num_preempted is not None:
                final_output.num_preempted += output.num_preempted
            final_output.stop_reason = output.stop_reason

            # update model weights version
            global_steps = output.extra_fields.get("global_steps", None)
            if min_global_steps is None:
                min_global_steps = global_steps
            max_global_steps = global_steps

            # 3. update max_new_tokens
            if original_max_tokens is not None:
                sampling_params[limit_key] = original_max_tokens - len(final_output.token_ids)
                if len(final_output.token_ids) >= original_max_tokens:
                    final_output.stop_reason = "length"
                    break

            # 4. check stop reason
            # If partial rollout not enable, aborted samples will be dropped.
            # For v1 trainer, should_retry is always True. Since self.config.async_training is not exist.
            should_retry = True
            if hasattr(self.config, "async_training") and not self.config.async_training.partial_rollout:
                should_retry = False
            if output.stop_reason not in ("aborted", "abort") or not should_retry:
                break

            await asyncio.sleep(1)

        final_output.extra_fields["global_steps"] = global_steps
        final_output.extra_fields["min_global_steps"] = min_global_steps
        final_output.extra_fields["max_global_steps"] = max_global_steps
        return final_output


class LLMServerManager:
    """LLMServerManager is responsible for:
    - Launch server replicas
    - Launch global load balancer
    - Elastic launch/tear-down new replicas

    Args:
        config (DictConfig): Config for the trainer entrypoint.
        worker_group (RayWorkerGroup): Worker group for the server replicas. If not none, init hybrid server,
            else init standalone server with a new resource pool.
        rollout_resource_pool (RayResourcePool): Resource pool for the server replicas, only needed for TensorRT-LLM.
        start_rank (int): First ``replica_rank`` to assign.  Defaults to 0.
    """

    def __init__(
        self,
        config: DictConfig,
        worker_group: RayWorkerGroup = None,
        rollout_resource_pool: RayResourcePool = None,
        start_rank: int = 0,
    ):
        self.config = config
        self.rollout_config = config.actor_rollout_ref.rollout
        self.model_config = config.actor_rollout_ref.model
        self.worker_group = worker_group
        self.rollout_resource_pool = rollout_resource_pool
        self.start_rank = start_rank

        assert worker_group is not None or self.rollout_config.nnodes > 0, "nnodes must be > 0 in standalone mode"

        # for recipe to change
        if not hasattr(self, "rollout_replica_class"):
            self.rollout_replica_class = get_rollout_replica_class(
                self.rollout_config.name,
                disaggregation_enabled=self.rollout_config.disaggregation.enabled,
            )

    @classmethod
    @auto_await
    async def create(cls, *args, **kwargs):
        """Create the LLMServerManager."""
        instance = cls(*args, **kwargs)
        await instance._initialize_llm_servers()
        await instance._init_global_load_balancer()
        return instance

    async def _initialize_llm_servers(self, start_rank: int = None):
        """Initialize the LLM server replicas.

        Args:
            start_rank: First ``replica_rank`` to assign.  Defaults to ``self.start_rank``
                so standalone replicas can avoid Ray named-actor collisions with hybrid
                replicas (which start at 0) when both coexist (e.g. separate async).
        """
        if start_rank is None:
            start_rank = self.start_rank
        rollout_world_size = (
            self.rollout_config.tensor_model_parallel_size
            * self.rollout_config.data_parallel_size
            * self.rollout_config.pipeline_model_parallel_size
        )
        # PD inflates per-replica footprint; miss this and init_hybrid slices
        # past worker_group → empty workers on replica_rank>=1.
        disagg = getattr(self.rollout_config, "disaggregation", None)
        if disagg is not None and getattr(disagg, "enabled", False):
            prefill_tp = self.rollout_config.tensor_model_parallel_size
            # Inline decode_tp default: OmegaConf/Ray serialization drops dataclass methods.
            decode_tp = (
                disagg.decode_tensor_model_parallel_size
                if disagg.decode_tensor_model_parallel_size is not None
                else prefill_tp
            )
            rollout_world_size = (
                (prefill_tp * disagg.prefill_replicas + decode_tp * disagg.decode_replicas)
                * self.rollout_config.data_parallel_size
                * self.rollout_config.pipeline_model_parallel_size
            )
        world_size = (
            self.worker_group.world_size
            if self.worker_group
            else self.rollout_config.n_gpus_per_node * self.rollout_config.nnodes
        )
        num_replicas = world_size // rollout_world_size

        self.rollout_replicas = [
            self.rollout_replica_class(
                replica_rank=start_rank + replica_rank,
                config=self.rollout_config,
                model_config=self.model_config,
                gpus_per_node=self.rollout_config.n_gpus_per_node,
            )
            for replica_rank in range(num_replicas)
        ]

        if self.worker_group and self.rollout_config.name != "trtllm":
            await asyncio.gather(*[server.init_hybrid(self.worker_group) for server in self.rollout_replicas])
        # TODO: unify trtllm to init_hybrid
        elif self.worker_group and self.rollout_config.name == "trtllm":
            await asyncio.gather(
                *[
                    server.init_hybrid_colocated(self.worker_group, self.rollout_resource_pool)
                    for server in self.rollout_replicas
                ]
            )
        else:
            await asyncio.gather(*[server.init_standalone() for server in self.rollout_replicas])

        self.server_handles = [server._server_handle for server in self.rollout_replicas]
        self.server_addresses = [server._server_address for server in self.rollout_replicas]
        print(f"LLMServerManager: {self.server_addresses}")

        # Update Prometheus configuration with server addresses
        if self.rollout_config.prometheus.enable:
            if self.rollout_config.disable_log_stats:
                raise ValueError("PROMETHEUS needs disable_log_stats==False, but it is currently True.")
            update_prometheus_config(self.rollout_config.prometheus, self.server_addresses, self.rollout_config.name)

    async def _init_global_load_balancer(self) -> None:
        self.global_load_balancer = GlobalRequestLoadBalancer.remote(
            servers=dict(zip(self.server_addresses, self.server_handles, strict=True)),
            max_cache_size=DEFAULT_ROUTING_CACHE_SIZE,
            full_determinism=getattr(self.rollout_config, "full_determinism", False),
        )

    def get_client(self, client_cls=LLMServerClient, **kwargs) -> LLMServerClient:
        """Get the LLMServerClient to request LLM server replicas.

        Args:
            client_cls: The client class to instantiate (default: ``LLMServerClient``).
                Pass ``FullyAsyncLLMServerClient`` for abort-resume support.
            **kwargs: Forwarded to the client constructor.
        """
        return client_cls(
            config=self.config,
            load_balancer_handle=self.global_load_balancer,
            **kwargs,
        )

    def get_addresses(self) -> list[str]:
        """Get the OpenAI chat completion API http addresses of the LLM server replicas."""
        return self.server_addresses

    def get_replicas(self) -> list[RolloutReplica]:
        """Get the LLM server replicas."""
        return self.rollout_replicas

    @auto_await
    async def start_profile(self, **kwargs):
        """Start profiling on all rollout replicas."""
        await asyncio.gather(*[replica.start_profile(**kwargs) for replica in self.rollout_replicas])

    @auto_await
    async def stop_profile(self):
        """Stop profiling on all rollout replicas."""
        await asyncio.gather(*[replica.stop_profile() for replica in self.rollout_replicas])
