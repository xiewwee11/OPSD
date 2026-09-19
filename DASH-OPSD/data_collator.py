import torch


class SelfDistillationDataCollator:
    """
    Data collator for self-distillation that creates both student and teacher inputs.

    Student: sees only the problem (with chat template)
    Teacher: sees problem + solution + transition prompt (with chat template)

    To enable batch-level operations (like original GKD), we pad prompts to the same length
    within each batch, and track the actual (unpadded) prompt lengths for loss masking.
    """

    def __init__(
        self,
        tokenizer,
        max_length=2048,
        reason_first=True,
        student_thinking=False,
        teacher_thinking=True,
        avsd=False,
        avsd_partial_frac=0.5,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.reason_first = reason_first
        self.student_thinking = student_thinking
        self.teacher_thinking = teacher_thinking
        # AVSD (multi-view self-distillation, arxiv:2605.20643): build M=3 privileged views
        # (full solution / partial solution / final answer) for the teacher; the trainer runs one
        # teacher forward per view on the SAME student rollout and reconstructs a gated target.
        self.avsd = avsd
        self.avsd_partial_frac = avsd_partial_frac

        # Prompt for reasoning about the solution before teaching
        self.reason_first_prompt = (
            "\n\nThe reference reasoning above arrives at the correct answer. "
            "Please analyze this solution and explain the key reasoning steps and problem-solving strategies employed. "
            "Do NOT use <think> tags. Do NOT derive your own solution. "
            "Simply analyze and explain the reference solution provided above.\n"
        )
        # Prompt for transitioning to teaching mode after reasoning
        self.transition_prompt = (
            "\n\nAfter reading the reference solution above, make sure you truly understand "
            "the reasoning behind each step — do not copy or paraphrase it. Now, using your "
            "own words and independent reasoning, derive the same final answer to the problem above. "
            "Think step by step, explore different approaches, and don't be afraid to backtrack "
            "or reconsider if something doesn't work out:\n"
        )

        # Set padding side explicitly for consistency
        print(f"[DataCollator] Original padding_side: {self.tokenizer.padding_side}")
        self.tokenizer.padding_side = "right"
        print(f"[DataCollator] Set padding_side to: {self.tokenizer.padding_side}")
        print(f"[DataCollator] Reason first mode: {self.reason_first}")

    def _teacher_prompt_text(self, problem, ref_text, view_type):
        """Teacher prompt for one privileged view (AVSD, faithful to arxiv:2605.20643 App. F)."""
        msg = (
            f"Problem: {problem}\n\n"
            f"Here is training-time reference information for this problem. It may contain a final "
            f"answer, a hint, a partial solution, or a full solution to the problem.\n"
            f"=== Privileged Reference ({view_type}) Begin ===\n{ref_text}\n"
            f"=== Privileged Reference ({view_type}) End ===\n"
            f"Use the reference only as hidden guidance. Use it only to understand, verify, or correct "
            f"your solution. Do not mention, quote, copy, cite, or refer to the privileged reference "
            f"or its existence.\nNow solve the original problem independently using your own reasoning.\n"
            f"Please reason step by step, and put your final answer within \\boxed{{}}."
        )
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": msg}], tokenize=False,
            add_generation_prompt=True, enable_thinking=self.teacher_thinking,
        )

    def _avsd_partial(self, solution):
        """Partial-solution view: keep the initial reasoning steps (first `frac` of the lines)."""
        lines = solution.split("\n")
        if len(lines) > 1:
            keep = max(1, int(round(self.avsd_partial_frac * len(lines))))
            return "\n".join(lines[:keep])
        keep = max(1, int(round(self.avsd_partial_frac * len(solution))))
        return solution[:keep]

    def _encode_prompts(self, prompts):
        """Tokenize a list of prompt strings, right-padded to the batch max. Returns (ids, mask, maxlen, lens)."""
        no_pad = self.tokenizer(prompts, padding=False, truncation=True, max_length=self.max_length)
        lens = [len(ids) for ids in no_pad["input_ids"]]
        maxlen = max(lens)
        enc = self.tokenizer(prompts, padding="max_length", truncation=True,
                             max_length=maxlen, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"], maxlen, lens

    def __call__(self, features):

        batch_size = len(features)

        # Prepare student and teacher prompts using chat template (matching evaluation)
        student_prompts = []
        teacher_prompts = []
        teacher_prompts_v1 = []  # AVSD partial-solution view
        teacher_prompts_v2 = []  # AVSD final-answer view
        teacher_reasoning_prompts = []  # NEW: for reason_first mode

        for feature in features:
            # LIMO Parquet stores fully constructed chat messages for both views. Preserve
            # them instead of wrapping the teacher's private solution a second time.
            has_prebuilt_views = "prompt" in feature and "teacher_prompt" in feature
            if has_prebuilt_views:
                student_prompt = self.tokenizer.apply_chat_template(
                    feature["prompt"], tokenize=False, add_generation_prompt=True,
                    enable_thinking=self.student_thinking,
                )
            else:
                problem = feature["problem"]
                solution = feature["solution"]
                student_user_message = f"Problem: {problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
                student_messages = [{"role": "user", "content": student_user_message}]
                student_prompt = self.tokenizer.apply_chat_template(
                    student_messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=self.student_thinking,
                )
            student_prompts.append(student_prompt)

            if self.reason_first:
                if has_prebuilt_views:
                    raise ValueError(
                        "reason_first is not supported with prebuilt prompt/teacher_prompt datasets; "
                        "disable --reason_first for LIMO Parquet."
                    )
                # Reasoning prompt: ask teacher to analyze the solution
                reasoning_user_message = (
                    f"Problem: {problem}\n\n"
                    f"Here is a correct reasoning to this problem:"
                    f"=== Reference Reasoning Start ===\n"
                    f"{solution}\n"
                    f"=== Reference Reasoning End ===\n\n"
                    f"{self.reason_first_prompt}"
                )
                reasoning_messages = [{"role": "user", "content": reasoning_user_message}]
                reasoning_prompt = self.tokenizer.apply_chat_template(
                    reasoning_messages, tokenize=False, add_generation_prompt=True
                )
                teacher_reasoning_prompts.append(reasoning_prompt)

                # Teacher prompt will be constructed during training after reasoning
                # For now, create placeholder (will be replaced in training_step)
                teacher_prompts.append("")  # Placeholder
            elif self.avsd:
                if has_prebuilt_views:
                    raise ValueError(
                        "AVSD is not supported with prebuilt prompt/teacher_prompt datasets; "
                        "disable --avsd for LIMO Parquet."
                    )
                # AVSD: view0 = full solution (also the single-view OPSD teacher), plus
                # view1 = partial solution, view2 = final answer.
                answer = feature.get("Answer") or ""
                teacher_prompts.append(self._teacher_prompt_text(problem, solution, "full solution"))
                teacher_prompts_v1.append(self._teacher_prompt_text(problem, self._avsd_partial(solution), "partial solution"))
                teacher_prompts_v2.append(self._teacher_prompt_text(problem, answer, "final answer"))
            elif has_prebuilt_views:
                teacher_prompt = self.tokenizer.apply_chat_template(
                    feature["teacher_prompt"], tokenize=False, add_generation_prompt=True,
                    enable_thinking=self.teacher_thinking,
                )
                teacher_prompts.append(teacher_prompt)
            else:
                # Original teacher prompt (unchanged)
                teacher_user_message = (
                    f"Problem: {problem}\n\n"
                    f"Here is a reference solution to this problem:\n"
                    f"=== Reference Solution Begin ===\n{solution}\n=== Reference Solution End ===\n"
                    f"{self.transition_prompt}\n"
                    f"Please reason step by step, and put your final answer within \\boxed{{}}."
                )
                teacher_messages = [{"role": "user", "content": teacher_user_message}]

                # Apply chat template for teacher
                teacher_prompt = self.tokenizer.apply_chat_template(
                    teacher_messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.teacher_thinking
                )
                teacher_prompts.append(teacher_prompt)

        # Tokenize WITHOUT padding first to get true lengths
        student_encoded_no_pad = self.tokenizer(
            student_prompts,
            padding=False,
            truncation=True,
            max_length=self.max_length,
        )
        student_prompt_lengths = [len(ids) for ids in student_encoded_no_pad["input_ids"]]

        # Find max lengths in this batch
        max_student_prompt_len = max(student_prompt_lengths)

        # Tokenize WITH padding to max length in batch
        student_encoded = self.tokenizer(
            student_prompts,
            padding="max_length",
            truncation=True,
            max_length=max_student_prompt_len,
            return_tensors="pt",
        )

        result = {
            "student_prompts": student_encoded["input_ids"],
            "student_prompt_attention_mask": student_encoded["attention_mask"],
            "student_prompt_length": max_student_prompt_len,  # Single value for batch!
            # Keep individual lengths for proper masking
            "student_prompt_lengths_per_example": torch.tensor(student_prompt_lengths),
            # Ground-truth final answer per example, for RLVR correctness reward (v1).
            # Prefer the dataset's `Answer` field (boxed final answer); fall back to `solution`.
            "ground_truth": [
                (f.get("Answer") or f.get("solution") or "") for f in features
            ],
        }

        if self.reason_first:
            # Tokenize reasoning prompts
            reasoning_encoded_no_pad = self.tokenizer(
                teacher_reasoning_prompts,
                padding=False,
                truncation=True,
                max_length=self.max_length,
            )
            reasoning_prompt_lengths = [len(ids) for ids in reasoning_encoded_no_pad["input_ids"]]
            max_reasoning_prompt_len = max(reasoning_prompt_lengths)

            reasoning_encoded = self.tokenizer(
                teacher_reasoning_prompts,
                padding="max_length",
                truncation=True,
                max_length=max_reasoning_prompt_len,
                return_tensors="pt",
            )

            # Tokenize transition prompt (this will be appended after reasoning)
            # Don't use chat template here - just the raw text
            transition_text = f"\n{self.transition_prompt}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
            transition_encoded = self.tokenizer(
                [transition_text] * batch_size,
                padding=False,
                truncation=False,
                return_tensors="pt",
            )

            result.update(
                {
                    "teacher_reasoning_prompts": reasoning_encoded["input_ids"],
                    "teacher_reasoning_attention_mask": reasoning_encoded["attention_mask"],
                    "teacher_reasoning_prompt_length": max_reasoning_prompt_len,
                    "teacher_transition_tokens": transition_encoded["input_ids"],
                }
            )
        else:
            # Normal mode: tokenize teacher prompts
            teacher_encoded_no_pad = self.tokenizer(
                teacher_prompts,
                padding=False,
                truncation=True,
                max_length=self.max_length,
            )
            teacher_prompt_lengths = [len(ids) for ids in teacher_encoded_no_pad["input_ids"]]
            max_teacher_prompt_len = max(teacher_prompt_lengths)

            teacher_encoded = self.tokenizer(
                teacher_prompts,
                padding="max_length",
                truncation=True,
                max_length=max_teacher_prompt_len,
                return_tensors="pt",
            )

            result.update(
                {
                    "teacher_prompts": teacher_encoded["input_ids"],
                    "teacher_prompt_attention_mask": teacher_encoded["attention_mask"],
                    "teacher_prompt_length": max_teacher_prompt_len,
                    "teacher_prompt_lengths_per_example": torch.tensor(teacher_prompt_lengths),
                }
            )

            if self.avsd:
                for k, prompts in ((1, teacher_prompts_v1), (2, teacher_prompts_v2)):
                    ids, mask, maxlen, lens = self._encode_prompts(prompts)
                    result.update({
                        f"teacher_prompts_v{k}": ids,
                        f"teacher_prompt_attention_mask_v{k}": mask,
                        f"teacher_prompt_length_v{k}": maxlen,
                    })

        return result
