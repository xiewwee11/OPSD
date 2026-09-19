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

from __future__ import annotations

import copy
import json
import logging
import os
from numbers import Integral
from typing import Any, Optional
from uuid import uuid4

from verl.utils.ray_utils import get_event_loop
from verl.utils.tokenizer import normalize_token_ids
from verl.utils.tokenizer.chat_template import apply_chat_template

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _to_python(value: Any) -> Any:
    """Recursively normalize parquet/numpy containers to Python values."""
    if isinstance(value, dict):
        return {key: _to_python(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_python(item) for item in value]

    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        converted = tolist()
        if converted is not value:
            return _to_python(converted)

    item = getattr(value, "item", None)
    if callable(item):
        try:
            converted = item()
        except (TypeError, ValueError, RuntimeError):
            pass
        else:
            if converted is not value:
                return _to_python(converted)
    return value


def _normalize_dag(sample_kwargs: dict[str, Any]) -> list[dict[str, Any]]:
    extra_info = _to_python(sample_kwargs.get("extra_info"))
    dag_value = extra_info.get("dag") if isinstance(extra_info, dict) else None
    if dag_value is None:
        dag_value = _to_python(sample_kwargs.get("dag"))
    if not isinstance(dag_value, list):
        return []

    dag = []
    seen_steps = set()
    for raw_node in dag_value:
        if not isinstance(raw_node, dict):
            return []
        node = _to_python(raw_node)
        step = node.get("step")
        if not isinstance(step, str) or not step or step in seen_steps:
            return []
        parents = node.get("parents", [])
        if parents is None:
            parents = []
        if not isinstance(parents, list):
            return []
        node["parents"] = parents
        seen_steps.add(step)
        dag.append(node)
    return dag


def _normalize_messages(value: Any) -> Optional[list[dict[str, Any]]]:
    value = _to_python(value)
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list) or not value or not all(isinstance(message, dict) for message in value):
        return None
    return copy.deepcopy(value)


class StudentVllmDagPrefixSelector:
    """Expose completed DAG nodes and a configurable number of frontier layers to the teacher."""

    _DAG_START_MARKER = "Here is the DAG:\n"
    _DAG_END_MARKER = "\n\nUse the DAG"
    _FORMAT_RETRY_MESSAGE = (
        "Your previous output was invalid. Return only valid JSON in this format: "
        '{"achieved_steps":["S1","S2"]}. Do not include explanations or Markdown.'
    )

    def __init__(
        self,
        *,
        config: Any,
        llm_client: Any,
        tokenizer: Any,
        apply_chat_template_kwargs: Optional[dict[str, Any]] = None,
        max_model_len: Optional[int] = None,
    ) -> None:
        self.config = config
        self.llm_client = llm_client
        self.tokenizer = tokenizer
        self.max_tokens = int(config.get("max_tokens", 16))
        self.max_retries = int(config.get("max_retries", 2))
        lookahead_hops = config.get("lookahead_hops", 1)
        if isinstance(lookahead_hops, bool) or not isinstance(lookahead_hops, Integral):
            raise ValueError(
                "teacher_prompt_selector.lookahead_hops must be a positive integer, "
                f"got {lookahead_hops!r}."
            )
        self.lookahead_hops = int(lookahead_hops)
        if self.max_tokens <= 0:
            raise ValueError(f"teacher_prompt_selector.max_tokens must be positive, got {self.max_tokens}.")
        if self.max_retries < 0:
            raise ValueError(f"teacher_prompt_selector.max_retries must be non-negative, got {self.max_retries}.")
        if self.lookahead_hops <= 0:
            raise ValueError(
                "teacher_prompt_selector.lookahead_hops must be a positive integer, "
                f"got {self.lookahead_hops}."
            )
        self.max_model_len = max_model_len
        self.apply_chat_template_kwargs = dict(apply_chat_template_kwargs or {})
        self.apply_chat_template_kwargs["enable_thinking"] = bool(config.get("enable_thinking", False))

    async def select(
        self,
        *,
        sample_kwargs: dict[str, Any],
        response_ids: list[int],
    ) -> tuple[Optional[list[dict[str, Any]]], dict[str, Any]]:
        dag = _normalize_dag(sample_kwargs)
        if not dag:
            return None, self._metadata(fallback=True, reason="empty_or_invalid_dag")

        fallback_frontier_layers = self._frontier_layers(dag, set(), self.lookahead_hops)
        fallback_frontier = self._flatten_frontier_layers(fallback_frontier_layers)
        fallback_dag = self._select_dag_nodes(dag, fallback_frontier)
        fallback_prompt = self._render_teacher_prompt(sample_kwargs, dag, fallback_dag)
        response_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
        judge_messages = self._build_judge_messages(sample_kwargs, response_text, dag)

        raw_outputs = []
        achieved_steps = None
        try:
            for attempt in range(self.max_retries + 1):
                judge_prompt_ids = await self._tokenize(judge_messages)
                if self.max_model_len is not None and len(judge_prompt_ids) + self.max_tokens > self.max_model_len:
                    return fallback_prompt, self._metadata(
                        fallback=True,
                        reason="judge_context_too_long",
                        frontier_layers=fallback_frontier_layers,
                        frontier_steps=fallback_frontier,
                        selected_steps=fallback_frontier,
                        total_nodes=len(dag),
                        raw_outputs=raw_outputs,
                        judge_prompt_tokens=len(judge_prompt_ids),
                    )
                judge_output = await self.llm_client.generate(
                    request_id=uuid4().hex,
                    prompt_ids=judge_prompt_ids,
                    sampling_params={
                        "max_tokens": self.max_tokens,
                        "temperature": 0,
                        "top_p": 1.0,
                        "top_k": -1,
                        "logprobs": False,
                    },
                )
                raw_output = self.tokenizer.decode(judge_output.token_ids, skip_special_tokens=True).strip()
                raw_outputs.append(raw_output)
                achieved_steps = self._parse_achieved_steps(raw_output, [node["step"] for node in dag])
                if achieved_steps is not None:
                    break
                if attempt < self.max_retries:
                    judge_messages.append({"role": "assistant", "content": raw_output})
                    judge_messages.append({"role": "user", "content": self._FORMAT_RETRY_MESSAGE})
        except Exception as exc:
            logger.warning("Student vLLM DAG selection failed; using fallback DAG frontier layers.", exc_info=True)
            return fallback_prompt, self._metadata(
                fallback=True,
                reason=f"selector_error:{type(exc).__name__}",
                frontier_layers=fallback_frontier_layers,
                frontier_steps=fallback_frontier,
                selected_steps=fallback_frontier,
                total_nodes=len(dag),
                raw_outputs=raw_outputs,
            )

        if achieved_steps is None:
            return fallback_prompt, self._metadata(
                fallback=True,
                reason="invalid_achieved_steps",
                frontier_layers=fallback_frontier_layers,
                frontier_steps=fallback_frontier,
                selected_steps=fallback_frontier,
                total_nodes=len(dag),
                raw_outputs=raw_outputs,
            )

        achieved_set = self._prerequisite_closed_steps(dag, set(achieved_steps))
        frontier_layers = self._frontier_layers(dag, achieved_set, self.lookahead_hops)
        frontier_steps = self._flatten_frontier_layers(frontier_layers)
        selected_steps = achieved_set | set(frontier_steps)
        selected_dag = self._select_dag_nodes(dag, selected_steps)
        selected_prompt = self._render_teacher_prompt(sample_kwargs, dag, selected_dag)
        if selected_prompt is None:
            return fallback_prompt, self._metadata(
                fallback=True,
                reason="teacher_prompt_render_failed",
                frontier_layers=fallback_frontier_layers,
                frontier_steps=fallback_frontier,
                selected_steps=fallback_frontier,
                total_nodes=len(dag),
                raw_outputs=raw_outputs,
            )

        ordered_achieved_steps = [node["step"] for node in dag if node["step"] in achieved_set]
        return selected_prompt, self._metadata(
            fallback=False,
            reason=None,
            achieved_steps=ordered_achieved_steps,
            frontier_layers=frontier_layers,
            frontier_steps=frontier_steps,
            selected_steps=[node["step"] for node in selected_dag],
            total_nodes=len(dag),
            raw_outputs=raw_outputs,
        )

    async def _tokenize(self, messages: list[dict[str, str]]) -> list[int]:
        tokenized = await get_event_loop().run_in_executor(
            None,
            lambda: apply_chat_template(
                self.tokenizer,
                messages,
                add_generation_prompt=True,
                tokenize=True,
                **self.apply_chat_template_kwargs,
            ),
        )
        return normalize_token_ids(tokenized)

    @staticmethod
    def _build_judge_messages(
        sample_kwargs: dict[str, Any],
        response_text: str,
        dag: list[dict[str, Any]],
    ) -> list[dict[str, str]]:
        messages = _normalize_messages(sample_kwargs.get("raw_prompt"))
        if messages is None:
            problem_text = str(_to_python(sample_kwargs.get("problem_text", "")))
            messages = [{"role": "user", "content": problem_text}]

        dag_text = json.dumps(dag, ensure_ascii=False, separators=(",", ":"))
        content = (
            "Compare your response with the full DAG below. List only the nodes whose mathematical states you "
            "correctly and sufficiently established. Include a node only if all its parent nodes are also included. "
            "Return exactly one JSON object with no explanation: "
            '{"achieved_steps":["S1","S2"]}. Use an empty list if no node was achieved.\n\n'
            f"Full DAG:\n{dag_text}"
        )
        messages.append({"role": "assistant", "content": response_text})
        messages.append({"role": "user", "content": content})
        return messages

    @staticmethod
    def _parse_achieved_steps(raw_output: str, valid_steps: list[str]) -> Optional[list[str]]:
        text = raw_output.strip().strip("`").strip()
        try:
            parsed = json.loads(text)
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        if not isinstance(parsed, dict) or not isinstance(parsed.get("achieved_steps"), list):
            return None

        achieved_steps = parsed["achieved_steps"]
        if not all(isinstance(step, str) and step in valid_steps for step in achieved_steps):
            return None
        return list(dict.fromkeys(achieved_steps))

    @staticmethod
    def _prerequisite_closed_steps(dag: list[dict[str, Any]], achieved_steps: set[str]) -> set[str]:
        parents_by_step = {node["step"]: set(node["parents"]) for node in dag}
        closed_steps = set(achieved_steps)
        while True:
            invalid_steps = {step for step in closed_steps if not parents_by_step[step].issubset(closed_steps)}
            if not invalid_steps:
                return closed_steps
            closed_steps.difference_update(invalid_steps)

    @staticmethod
    def _frontier_steps(dag: list[dict[str, Any]], achieved_steps: set[str]) -> list[str]:
        return [
            node["step"]
            for node in dag
            if node["step"] not in achieved_steps and set(node["parents"]).issubset(achieved_steps)
        ]

    @classmethod
    def _frontier_layers(
        cls,
        dag: list[dict[str, Any]],
        achieved_steps: set[str],
        lookahead_hops: int,
    ) -> list[list[str]]:
        reachable_steps = set(achieved_steps)
        frontier_layers = []
        for _ in range(lookahead_hops):
            layer = cls._frontier_steps(dag, reachable_steps)
            if not layer:
                break
            frontier_layers.append(layer)
            reachable_steps.update(layer)
        return frontier_layers

    @staticmethod
    def _flatten_frontier_layers(frontier_layers: list[list[str]]) -> list[str]:
        return [step for layer in frontier_layers for step in layer]

    @staticmethod
    def _select_dag_nodes(dag: list[dict[str, Any]], selected_steps: set[str] | list[str]) -> list[dict[str, Any]]:
        selected_steps = set(selected_steps)
        return [node for node in dag if node["step"] in selected_steps]

    def _render_teacher_prompt(
        self,
        sample_kwargs: dict[str, Any],
        full_dag: list[dict[str, Any]],
        selected_dag: list[dict[str, Any]],
    ) -> Optional[list[dict[str, Any]]]:
        # ``teacher_prompt`` is the full-DAG column. Do not use ``teacher_raw_prompt`` here:
        # it may already have been replaced by the epoch-based curriculum selector.
        messages = _normalize_messages(sample_kwargs.get("teacher_prompt"))
        if messages is None:
            return None

        full_dag_text_value = _to_python(sample_kwargs.get("dag_text"))
        full_dag_text = (
            full_dag_text_value
            if isinstance(full_dag_text_value, str)
            else json.dumps(full_dag, ensure_ascii=False, indent=2)
        )
        selected_dag_text = json.dumps(selected_dag, ensure_ascii=False, indent=2)

        for message in messages:
            content = message.get("content")
            if not isinstance(content, str):
                continue
            if full_dag_text in content:
                message["content"] = content.replace(full_dag_text, selected_dag_text, 1)
                return messages

            start = content.find(self._DAG_START_MARKER)
            if start < 0:
                continue
            dag_start = start + len(self._DAG_START_MARKER)
            dag_end = content.find(self._DAG_END_MARKER, dag_start)
            if dag_end < 0:
                continue
            message["content"] = content[:dag_start] + selected_dag_text + content[dag_end:]
            return messages
        return None

    @staticmethod
    def _metadata(
        *,
        fallback: bool,
        reason: Optional[str],
        achieved_steps: Optional[list[str]] = None,
        frontier_layers: Optional[list[list[str]]] = None,
        frontier_steps: Optional[list[str]] = None,
        selected_steps: Optional[list[str]] = None,
        total_nodes: int = 0,
        raw_outputs: Optional[list[str]] = None,
        judge_prompt_tokens: Optional[int] = None,
    ) -> dict[str, Any]:
        achieved_steps = achieved_steps or []
        raw_outputs = raw_outputs or []
        return {
            "fallback": fallback,
            "reason": reason,
            "achieved_steps": achieved_steps,
            "frontier_layers": frontier_layers or [],
            "frontier_steps": frontier_steps or [],
            "selected_steps": selected_steps or [],
            "achieved_count": len(achieved_steps),
            "total_nodes": total_nodes,
            "reasoning_progress": len(achieved_steps) / total_nodes if total_nodes else 0.0,
            "attempts": len(raw_outputs),
            "format_retries": max(0, len(raw_outputs) - 1),
            "raw_output": raw_outputs[-1] if raw_outputs else None,
            "raw_outputs": raw_outputs,
            "judge_prompt_tokens": judge_prompt_tokens,
        }
