"""Parallel Modal H200 single-pass vLLM (>=0.12) benchmark runner for Stage 5.

Supports ``compact_checklist`` and ``checklist_reasoning`` (plus all ``PROMPT_MODES``)
in two strictly single-pass execution modes:
- ``use_structured_outputs=True`` (default for ``compact_checklist``): launches an
  in-container local ``vllm serve <load_target> --reasoning-parser qwen3 --port 8001
  --dtype bfloat16 --gpu-memory-utilization 0.92 --max-model-len <len>
  --enable-prefix-caching`` server, waits for ``/health``, and dispatches exactly 1
  single-pass ``/v1/chat/completions`` request per case concurrently via ``asyncio`` +
  ``httpx`` with XGrammar ``response_format={"type": "json_schema", ...}`` so
  post-``</think>`` JSON is guaranteed Draft 2020-12 valid without multi-pass retries.
- ``--no-structured-outputs``: runs fast offline ``vllm.LLM(...)`` batch inference
  with ``enable_prefix_caching=True`` and ``enable_thinking=True`` on thinking modes.

Imports reusable pure-Python helpers from frozen ``kyc.serve.modal_bench`` without
modifying it. Deployment/execution requires a Modal **API Token** (``ak-`` / ``as-``),
NOT a Proxy Token (``wk-`` / ``ws-``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from kyc.bench.prompts import PROMPT_MODES, build_messages
from kyc.bench.runner import load_eval_cases
from kyc.schema import EvalCase
from kyc.serve.modal_bench import (
    ALLOWED_LICENSES,
    MIN_VLLM_VERSION,
    PUBLISHED_SCHEMA,
    VOLUME_MOUNT,
    VOLUME_NAME,
    ModalModelSpec,
    _output_filename,
    _render_chat_prompt,
    _write_records_jsonl,
    build_sampling_params_kwargs,
    build_vllm_engine_kwargs,
    estimate_gpu_cost_usd,
    format_prediction_record,
    resolve_model_specs,
)
from kyc.serve.modal_vllm import is_qwen3_model, split_reasoning_fallback

APP_NAME: Final[str] = "kyc-parallel-bench-v3"
DEFAULT_GPU: Final[str] = "H200"
DEFAULT_MAX_TOKENS: Final[int] = 3072
DEFAULT_SERVER_PORT: Final[int] = 8001
DEFAULT_THINKING_TOKEN_BUDGET: Final[int] = 512
QWEN3_THINK_START_TOKEN_ID: Final[int] = 151667
QWEN3_THINK_END_TOKEN_ID: Final[int] = 151668
THINKING_PROMPT_MODES: Final[frozenset[str]] = frozenset(
    {"compact_checklist", "checklist_reasoning"}
)

try:
    from vllm.v1.worker.gpu.sample.logits_processor import (  # type: ignore[import-not-found]
        LogitsProcessor as _VLLMLogitsProcessorBase,
    )
    _VLLM_LP_MODE = "v2"
except ImportError:
    try:
        from vllm.v1.sample.logits_processor import (  # type: ignore[import-not-found]
            AdapterLogitsProcessor as _VLLMLogitsProcessorBase,
        )
        _VLLM_LP_MODE = "v1_adapter"
    except ImportError:
        _VLLMLogitsProcessorBase = object
        _VLLM_LP_MODE = "cpu_stub"


def resolve_think_token_ids(tokenizer: Any) -> tuple[int, int]:
    """Resolve ``(<think>, </think>)`` token IDs dynamically from ``tokenizer``.

    Supports Qwen3 (``151667``/``151668``) and Qwen3.5 (different vocab IDs), falling
    back to ``151667``/``151668`` when the token is multi-token or unavailable.
    """
    start_id = QWEN3_THINK_START_TOKEN_ID
    end_id = QWEN3_THINK_END_TOKEN_ID
    if tokenizer is None:
        return start_id, end_id
    try:
        s_ids = tokenizer.encode("<think>", add_special_tokens=False)
        if isinstance(s_ids, (list, tuple)) and len(s_ids) == 1:
            start_id = int(s_ids[-1])
    except Exception:
        pass
    try:
        e_ids = tokenizer.encode("</think>", add_special_tokens=False)
        if isinstance(e_ids, (list, tuple)) and len(e_ids) == 1:
            end_id = int(e_ids[-1])
    except Exception:
        pass
    return start_id, end_id


def resolve_whitespace_token_ids(tokenizer: Any) -> list[int]:
    """Collect pure-whitespace token IDs to prevent post-``</think>`` XGrammar whitespace loops."""
    if tokenizer is None:
        return []
    ws_ids: set[int] = set()
    try:
        vocab = tokenizer.get_vocab()
        if isinstance(vocab, Mapping):
            for tok_str, tid in vocab.items():
                if not isinstance(tok_str, str):
                    continue
                norm = (
                    tok_str.replace("Ġ", " ")
                    .replace("Ċ", "\n")
                    .replace("ĉ", "\t")
                    .replace("č", "\r")
                    .replace("▁", " ")
                )
                if norm and norm.strip() == "":
                    ws_ids.add(int(tid))
    except Exception:
        pass
    for probe in (" ", "  ", "   ", "    ", "\n", "\n\n", "\n\n\n", "\t", "\r\n", " \n", "\n "):
        try:
            ids = tokenizer.encode(probe, add_special_tokens=False)
            if isinstance(ids, (list, tuple)) and len(ids) == 1:
                ws_ids.add(int(ids[0]))
        except Exception:
            continue
    return sorted(ws_ids)


_QWEN3_GEN_THINK_BLOCK_RE = re.compile(
    r"(\{%-?\s*if\s+enable_thinking\s+is\s+defined\s+and\s+enable_thinking\s+is\s+false\s*%\}\s*"
    r"\{\{-?\s*'<think>\\n\\n</think>\\n\\n'\s*-?\}\}\s*)"
    r"(\{%-?\s*endif\s*%\})",
    re.DOTALL,
)


def ensure_thinking_chat_template(chat_template: str | None) -> str | None:
    """Patch a Qwen3 chat_template so ``enable_thinking=True`` prefills ``<think>\\n``.

    Standard ``Qwen3-{1.7B, 4B, 8B}`` templates end ``add_generation_prompt=True``
    with ``<|im_start|>assistant\\n`` (no ``<think>\\n``), causing XGrammar to
    suppress ``<think>`` at token 0. Adding ``{%- else %}{{- '<think>\\n' }}``
    aligns them with ``Qwen3-4B-Thinking-2507`` and ``Qwen3.5-4B``.
    """
    if not chat_template:
        return chat_template
    if _QWEN3_GEN_THINK_BLOCK_RE.search(chat_template):
        return _QWEN3_GEN_THINK_BLOCK_RE.sub(
            r"\1{%- else %}\n        {{- '<think>\\n' }}\n    \2",
            chat_template,
            count=1,
        )
    return chat_template


def prepare_thinking_chat_template_file(
    model_or_path: str,
    *,
    out_path: str = "/tmp/kyc_think_chat_template.jinja",
) -> str | None:
    """Return a patched ``--chat-template`` file path if ``model_or_path`` omits ``<think>\\n``."""
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_or_path, use_fast=True)
        sample = tok.apply_chat_template(
            [{"role": "user", "content": "hi"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        if sample.rstrip().endswith("<think>"):
            return None
        raw_ct = getattr(tok, "chat_template", None)
        patched = ensure_thinking_chat_template(raw_ct)
        if not patched or patched == raw_ct:
            return None
        verified = tok.apply_chat_template(
            [{"role": "user", "content": "hi"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
            chat_template=patched,
        )
        if not verified.rstrip().endswith("<think>"):
            return None
        Path(out_path).write_text(patched, encoding="utf-8")
        return out_path
    except Exception:
        return None


class ThinkBudgetLogitsProcessor:
    """Enforces a bounded ``<think>...</think>`` token budget in single-pass generation.

    - Softly upweights ``</think>`` (``151668``) across ``[budget - 64, budget - 1]``.
    - Hard-forces ``</think>`` at ``budget`` thinking tokens so ``Qwen3ReasoningParser``
      always transitions cleanly to XGrammar JSON well before ``max_tokens``.
    - Once ``</think>`` is emitted, masks ``<think>`` and ``</think>`` to ``-inf``
      to prevent double-``</think>`` loops.
    """

    def __init__(
        self,
        budget: int | None = None,
        *,
        think_start_token_id: int = QWEN3_THINK_START_TOKEN_ID,
        think_end_token_id: int = QWEN3_THINK_END_TOKEN_ID,
        ramp_window: int = 64,
    ) -> None:
        resolved_budget = (
            int(os.environ.get("KYC_THINKING_TOKEN_BUDGET", str(DEFAULT_THINKING_TOKEN_BUDGET)))
            if budget is None
            else int(budget)
        )
        if resolved_budget < 1:
            raise ValueError(f"thinking_token_budget must be >= 1, got {resolved_budget}.")
        self.budget = resolved_budget
        self.think_start_token_id = int(think_start_token_id)
        self.think_end_token_id = int(think_end_token_id)
        self.ramp_window = max(1, int(ramp_window))

    def _thinking_state(self, output_token_ids: Sequence[int]) -> tuple[bool, int]:
        """Return ``(already_closed, think_token_count)`` for ``output_token_ids``."""
        ids = list(output_token_ids)
        if self.think_end_token_id in ids:
            return True, len(ids)
        if self.think_start_token_id in ids:
            last_start = len(ids) - 1 - ids[::-1].index(self.think_start_token_id)
            return False, len(ids) - last_start - 1
        return False, len(ids)

    def apply(self, output_token_ids: Sequence[int], logits: Any) -> Any:
        """Mutate/return ``logits`` (tensor or list) enforcing the thinking budget."""
        already_closed, think_len = self._thinking_state(output_token_ids)
        is_list = isinstance(logits, list)
        out = list(logits) if is_list else logits
        neg_inf = float("-inf")

        if already_closed:
            if is_list:
                if 0 <= self.think_end_token_id < len(out):
                    out[self.think_end_token_id] = neg_inf
                if 0 <= self.think_start_token_id < len(out):
                    out[self.think_start_token_id] = neg_inf
                return out
            vocab = out.shape[-1]
            if 0 <= self.think_end_token_id < vocab:
                out[..., self.think_end_token_id] = neg_inf
            if 0 <= self.think_start_token_id < vocab:
                out[..., self.think_start_token_id] = neg_inf
            return out

        if think_len >= self.budget:
            if is_list:
                forced = [neg_inf] * len(out)
                if 0 <= self.think_end_token_id < len(forced):
                    forced[self.think_end_token_id] = 0.0
                return forced
            vocab = out.shape[-1]
            out.fill_(neg_inf)
            if 0 <= self.think_end_token_id < vocab:
                out[..., self.think_end_token_id] = 0.0
            return out

        ramp_start = max(0, self.budget - self.ramp_window)
        if think_len >= ramp_start:
            progress = (think_len - ramp_start + 1) / float(self.ramp_window)
            boost = 2.0 + 6.0 * min(1.0, max(0.0, progress))
            if is_list:
                if 0 <= self.think_end_token_id < len(out):
                    out[self.think_end_token_id] = out[self.think_end_token_id] + boost
                return out
            vocab = out.shape[-1]
            if 0 <= self.think_end_token_id < vocab:
                out[..., self.think_end_token_id] = out[..., self.think_end_token_id] + boost
            return out

        return out

    def __call__(self, *args: Any) -> Any:
        """Support both ``(output_ids, logits)`` and ``(prompt_ids, output_ids, logits)``."""
        if len(args) == 2:
            output_token_ids, logits = args
        elif len(args) == 3:
            _prompt_ids, output_token_ids, logits = args
        else:
            raise TypeError(
                f"ThinkBudgetLogitsProcessor expects 2 or 3 positional arguments, got {len(args)}."
            )
        return self.apply(output_token_ids, logits)


class V1ThinkBudgetAdapterLogitsProcessor(_VLLMLogitsProcessorBase):  # type: ignore[misc, valid-type]
    """vLLM Model Runner V2 ``LogitsProcessor`` (with V1/CPU compatibility) for thinking budgets.

    Resolves ``<think>`` and ``</think>`` token IDs dynamically from the model's
    tokenizer so both Qwen3 (``151667``/``151668``) and Qwen3.5 (``248068``/``248069``)
    vocabularies are supported cleanly. Never re-inflates ``-inf`` grammar-masked tokens.
    """

    def __init__(
        self,
        vllm_config: Any,
        req_states_or_device: Any = None,
        is_pin_memory: bool = False,
    ) -> None:
        if _VLLM_LP_MODE in {"v2", "v1_adapter"} and _VLLMLogitsProcessorBase is not object:
            try:
                if _VLLM_LP_MODE == "v2":
                    super().__init__(vllm_config, req_states_or_device)
                else:
                    super().__init__(vllm_config, req_states_or_device, is_pin_memory)
            except TypeError:
                pass
        self.req_states = req_states_or_device if _VLLM_LP_MODE == "v2" else None
        self.device = None if _VLLM_LP_MODE == "v2" else req_states_or_device
        self.is_pin_memory = bool(is_pin_memory)
        self.think_start_token_id = QWEN3_THINK_START_TOKEN_ID
        self.think_end_token_id = QWEN3_THINK_END_TOKEN_ID
        self._whitespace_ids: list[int] = []
        self._whitespace_set: set[int] = set()
        self._whitespace_tensor: Any = None
        self._req_budgets: dict[int, int] = {}
        self._ramp_window = 64

        model_cfg = getattr(vllm_config, "model_config", None)
        tok_target = (
            getattr(model_cfg, "tokenizer", None)
            or getattr(model_cfg, "model", None)
        )
        trust_remote = bool(getattr(model_cfg, "trust_remote_code", False))
        if tok_target:
            try:
                from transformers import AutoTokenizer

                tok = AutoTokenizer.from_pretrained(
                    tok_target,
                    trust_remote_code=trust_remote,
                    use_fast=True,
                )
                self.think_start_token_id, self.think_end_token_id = (
                    resolve_think_token_ids(tok)
                )
                self._whitespace_ids = resolve_whitespace_token_ids(tok)
                self._whitespace_set = set(self._whitespace_ids)
            except Exception:
                pass

    @classmethod
    def validate_params(cls, sampling_params: Any) -> None:
        tb = getattr(sampling_params, "thinking_token_budget", None)
        if tb is not None and int(tb) < 1:
            raise ValueError(f"thinking_token_budget must be >= 1, got {tb!r}.")
        extra = getattr(sampling_params, "extra_args", None)
        if isinstance(extra, Mapping) and "thinking_token_budget" in extra:
            raw_budget = extra["thinking_token_budget"]
            if raw_budget is not None and int(raw_budget) < 1:
                raise ValueError(
                    f"thinking_token_budget must be >= 1, got {raw_budget!r}."
                )

    def add_request(self, req_idx: int, sampling_params: Any) -> bool:
        budget = getattr(sampling_params, "thinking_token_budget", None)
        if budget is None:
            extra = getattr(sampling_params, "extra_args", None)
            if isinstance(extra, Mapping):
                budget = extra.get("thinking_token_budget")
        if budget is None:
            env_raw = os.environ.get("KYC_THINKING_TOKEN_BUDGET", "").strip()
            budget = int(env_raw) if env_raw else 0
        resolved = max(0, int(budget or 0))
        self._req_budgets[int(req_idx)] = resolved
        return resolved > 0

    def apply_staged_writes(self) -> None:
        return None

    def apply(self, logits: Any, ctx: Any) -> Any:
        if self.req_states is None or not hasattr(self.req_states, "all_token_ids"):
            return logits
        import torch

        idx_map = getattr(ctx, "expanded_idx_mapping", None)
        if idx_map is None:
            return logits
        all_tokens_gpu = self.req_states.all_token_ids.gpu
        total_len_gpu = self.req_states.total_len.gpu
        prompt_len_gpu = self.req_states.prompt_len.gpu
        end_id = self.think_end_token_id
        start_id = self.think_start_token_id
        if end_id >= logits.shape[-1]:
            return logits

        for row_idx in range(int(logits.shape[0])):
            req_slot = int(idx_map[row_idx].item())
            budget = self._req_budgets.get(req_slot, 0)
            if budget <= 0:
                continue
            tlen = int(total_len_gpu[req_slot].item())
            plen = int(prompt_len_gpu[req_slot].item())
            seq = all_tokens_gpu[req_slot, :tlen]
            # Check if </think> already appeared in generated output (after prompt) FIRST,
            # because XGrammar masks </think> to -inf once JSON generation begins.
            if tlen > plen and bool((seq[plen:] == end_id).any().item()):
                if torch.isfinite(logits[row_idx, end_id]):
                    logits[row_idx, end_id] = float("-inf")
                if start_id < logits.shape[-1] and torch.isfinite(logits[row_idx, start_id]):
                    logits[row_idx, start_id] = float("-inf")
                # Prevent greedy XGrammar post-</think> whitespace loops (e.g. "{\n\n  \n\n").
                if self._whitespace_ids and tlen - plen >= 2:
                    tail_ids = seq[-2:].tolist()
                    if all(int(tid) in self._whitespace_set for tid in tail_ids):
                        if self._whitespace_tensor is None or self._whitespace_tensor.device != logits.device:
                            valid_ws = [tid for tid in self._whitespace_ids if tid < logits.shape[-1]]
                            self._whitespace_tensor = torch.tensor(
                                valid_ws, dtype=torch.long, device=logits.device
                            )
                        if self._whitespace_tensor.numel() > 0:
                            non_ws_finite = torch.isfinite(logits[row_idx]).clone()
                            non_ws_finite[self._whitespace_tensor] = False
                            if bool(non_ws_finite.any().item()):
                                logits[row_idx, self._whitespace_tensor] = float("-inf")
                continue

            cur_logit = logits[row_idx, end_id]
            if not torch.isfinite(cur_logit):
                # Never re-inflate tokens already masked by XGrammar.
                continue
            # Count reasoning tokens since last <think> (incl. prefilled prompt <think>).
            start_hits = (seq == start_id).nonzero(as_tuple=False)
            if start_hits.numel() > 0:
                last_start = int(start_hits[-1].item())
                think_len = tlen - last_start - 1
            else:
                think_len = max(0, tlen - plen)
            ramp_start = max(0, budget - self._ramp_window)
            if think_len >= budget:
                logits[row_idx, end_id] = cur_logit + 25.0
            elif think_len >= ramp_start:
                progress = (think_len - ramp_start + 1) / float(self._ramp_window)
                boost = 2.0 + 6.0 * min(1.0, max(0.0, progress))
                logits[row_idx, end_id] = cur_logit + boost
        return logits

    def is_argmax_invariant(self) -> bool:
        return False

    def new_req_logits_processor(self, params: Any) -> ThinkBudgetLogitsProcessor:
        budget = getattr(params, "thinking_token_budget", None)
        if budget is None:
            extra = getattr(params, "extra_args", None)
            budget = (
                extra.get("thinking_token_budget")
                if isinstance(extra, Mapping)
                else None
            )
        return ThinkBudgetLogitsProcessor(
            budget=budget,
            think_start_token_id=self.think_start_token_id,
            think_end_token_id=self.think_end_token_id,
        )


def should_use_structured_outputs(
    prompt_mode: str,
    use_structured_outputs: bool | None = None,
) -> bool:
    """Resolve structured-output mode: default True for ``compact_checklist`` and non-thinking modes."""
    if use_structured_outputs is not None:
        return bool(use_structured_outputs)
    return prompt_mode != "checklist_reasoning"


def resolve_effective_max_tokens(
    prompt_mode: str,
    max_tokens: int,
    *,
    use_structured_outputs: bool,
) -> int:
    """Enforce ``max_tokens >= 3072`` for single-pass thinking + XGrammar server runs."""
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}.")
    if use_structured_outputs and prompt_mode in THINKING_PROMPT_MODES:
        return max(DEFAULT_MAX_TOKENS, int(max_tokens))
    return int(max_tokens)


def resolve_reasoning_parser(
    spec: ModalModelSpec,
    *,
    prompt_mode: str,
) -> str | None:
    """Return ``'qwen3'`` when running a Qwen3/thinking model under a thinking prompt mode."""
    if prompt_mode not in THINKING_PROMPT_MODES:
        return None
    if (
        is_qwen3_model(spec.load_target)
        or is_qwen3_model(spec.model_id)
        or spec.supports_thinking
    ):
        return "qwen3"
    return None


def build_vllm_serve_command(
    spec: ModalModelSpec,
    *,
    port: int = DEFAULT_SERVER_PORT,
    max_model_len: int | None = None,
    gpu_memory_utilization: float = 0.92,
    dtype: str = "bfloat16",
    enable_prefix_caching: bool = True,
    reasoning_parser: str | None = "qwen3",
    logits_processor_spec: str | None = None,
    chat_template: str | None = None,
) -> list[str]:
    """Build the ``vllm serve`` command line for single-pass structured thinking inference."""
    if not (0.1 <= gpu_memory_utilization <= 0.98):
        raise ValueError(
            f"gpu_memory_utilization must be in [0.1, 0.98], got {gpu_memory_utilization}."
        )
    resolved_len = max_model_len if max_model_len is not None else spec.max_model_len
    if resolved_len < 512:
        raise ValueError(f"max_model_len must be >= 512, got {resolved_len}.")

    cmd = [
        "vllm",
        "serve",
        spec.load_target,
        "--host",
        "127.0.0.1",
        "--port",
        str(int(port)),
        "--dtype",
        dtype,
        "--gpu-memory-utilization",
        str(float(gpu_memory_utilization)),
        "--max-model-len",
        str(int(resolved_len)),
    ]
    if spec.tensor_parallel_size > 1:
        cmd.extend(["--tensor-parallel-size", str(int(spec.tensor_parallel_size))])
    if enable_prefix_caching:
        cmd.append("--enable-prefix-caching")
    if reasoning_parser:
        cmd.extend(["--reasoning-parser", reasoning_parser])
    if logits_processor_spec:
        cmd.extend(["--logits-processors", logits_processor_spec])
    if chat_template:
        cmd.extend(["--chat-template", chat_template])
    return cmd


def build_chat_completion_payload(
    case: EvalCase,
    *,
    model: str,
    prompt_mode: str,
    temperature: float = 0.0,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    use_structured_outputs: bool = True,
    is_qwen3: bool = True,
    thinking_token_budget: int | None = None,
    presence_penalty: float = 0.0,
    repetition_penalty: float = 1.0,
) -> dict[str, Any]:
    """Build a single-pass ``/v1/chat/completions`` payload for one ``EvalCase``."""
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}.")
    effective_max_tokens = resolve_effective_max_tokens(
        prompt_mode,
        max_tokens,
        use_structured_outputs=use_structured_outputs,
    )
    enable_thinking = prompt_mode in THINKING_PROMPT_MODES
    payload: dict[str, Any] = {
        "model": model,
        "messages": build_messages(case.packet_text, prompt_mode=prompt_mode),
        "temperature": float(temperature),
        "max_tokens": effective_max_tokens,
    }
    if temperature > 0.0:
        payload["top_p"] = 0.95
    if presence_penalty != 0.0:
        payload["presence_penalty"] = float(presence_penalty)
    if repetition_penalty != 1.0:
        payload["repetition_penalty"] = float(repetition_penalty)
    if is_qwen3 or enable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    if enable_thinking and thinking_token_budget is not None and int(thinking_token_budget) > 0:
        payload["thinking_token_budget"] = int(thinking_token_budget)
    if use_structured_outputs:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "KYCDecision",
                "schema": PUBLISHED_SCHEMA,
                "strict": False,
            },
        }
    return payload


def parse_chat_completion_response(
    resp_json: Mapping[str, Any],
) -> tuple[str, str | None, int, int]:
    """Extract ``(content, reasoning_content, input_tokens, output_tokens)`` from OpenAI JSON.

    Falls back to splitting on the last ``</think>`` when ``content`` is empty or
    when ``<think>`` was prefilled in the prompt so the parser left ``</think>`` inside ``content``.
    """
    choices = resp_json.get("choices") or []
    first = choices[0] if choices and isinstance(choices[0], Mapping) else {}
    msg = first.get("message") or {}
    if not isinstance(msg, Mapping):
        msg = {}
    raw_content = msg.get("content")
    raw_reasoning = msg.get("reasoning_content")
    if raw_reasoning is None:
        raw_reasoning = msg.get("reasoning")
    content, reasoning = split_reasoning_fallback(
        str(raw_content) if raw_content is not None else "",
        str(raw_reasoning) if raw_reasoning is not None else None,
    )

    usage = resp_json.get("usage") or {}
    if not isinstance(usage, Mapping):
        usage = {}
    input_tokens = int(usage.get("prompt_tokens") or 0)
    output_tokens = int(usage.get("completion_tokens") or 0)
    return content, reasoning, input_tokens, output_tokens


def build_bench_plan_v3(
    specs: Sequence[ModalModelSpec],
    *,
    eval_cases_path: Path,
    out_dir: Path,
    prompt_mode: str = "compact_checklist",
    stage: str = "stage5_hillclimb",
    temperature: float = 0.0,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_concurrency: int = 32,
    thinking_token_budget: int = DEFAULT_THINKING_TOKEN_BUDGET,
    use_structured_outputs: bool | None = None,
    fanout: str = "spawn",
    limit: int | None = None,
    volume_out_dir: str = f"{VOLUME_MOUNT}/bench_outputs_v3",
) -> dict[str, Any]:
    """Build a JSON-serializable execution plan for Stage 5 single-pass Modal benchmarking."""
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(
            f"Unsupported prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}."
        )
    if fanout not in {"spawn", "map"}:
        raise ValueError(f"Unsupported fanout strategy {fanout!r}; expected 'spawn' or 'map'.")
    if max_concurrency < 1:
        raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}.")
    if thinking_token_budget < 1:
        raise ValueError(
            f"thinking_token_budget must be >= 1, got {thinking_token_budget}."
        )

    structured = should_use_structured_outputs(prompt_mode, use_structured_outputs)
    effective_max_tokens = resolve_effective_max_tokens(
        prompt_mode,
        max_tokens,
        use_structured_outputs=structured,
    )
    inference_mode = "vllm_serve_single_pass" if structured else "vllm_offline_batch"

    models_plan: list[dict[str, Any]] = []
    total_hourly_usd = 0.0
    for spec in specs:
        entry = spec.to_dict()
        filename = _output_filename(spec.slug, prompt_mode, stage)
        reasoning_parser = resolve_reasoning_parser(spec, prompt_mode=prompt_mode)
        entry["inference_mode"] = inference_mode
        entry["reasoning_parser"] = reasoning_parser if structured else None
        if structured:
            entry["serve_command"] = build_vllm_serve_command(
                spec,
                port=DEFAULT_SERVER_PORT,
                reasoning_parser=reasoning_parser,
            )
        else:
            entry["engine_kwargs"] = build_vllm_engine_kwargs(spec)
        entry["out_path"] = str(out_dir / filename)
        entry["volume_out_path"] = f"{volume_out_dir}/{filename}"
        total_hourly_usd += entry["gpu_hourly_usd"]
        models_plan.append(entry)

    est_parallel_minutes = 4.0 if specs else 0.0
    est_total_cost_usd = round((est_parallel_minutes / 60.0) * total_hourly_usd, 4)

    return {
        "app_name": APP_NAME,
        "volume_name": VOLUME_NAME,
        "volume_mount": VOLUME_MOUNT,
        "min_vllm_version": MIN_VLLM_VERSION,
        "eval_cases": str(eval_cases_path),
        "limit": limit,
        "out_dir": str(out_dir),
        "volume_out_dir": volume_out_dir,
        "stage": stage,
        "prompt_mode": prompt_mode,
        "temperature": temperature,
        "max_tokens": effective_max_tokens,
        "max_concurrency": int(max_concurrency),
        "thinking_token_budget": int(thinking_token_budget),
        "use_structured_outputs": structured,
        "inference_mode": inference_mode,
        "structured_outputs_backend": (
            "xgrammar (vllm serve response_format json_schema)" if structured else None
        ),
        "single_pass_only": True,
        "fanout_strategy": fanout,
        "num_models": len(specs),
        "all_default_licenses_permissive": all(
            spec.license in ALLOWED_LICENSES for spec in specs if spec.license != "custom"
        ),
        "combined_hourly_gpu_usd": round(total_hourly_usd, 4),
        "estimated_parallel_wall_minutes": est_parallel_minutes,
        "estimated_batch_cost_usd": est_total_cost_usd,
        "models": models_plan,
        "modal_installed": modal is not None,
        "auth_note": (
            "Modal execution requires an API Token (ak-/as-), NOT a Proxy Token (wk-/ws-)."
        ),
    }


def _spec_from_dict(spec_dict: Mapping[str, Any]) -> ModalModelSpec:
    return ModalModelSpec(
        model_id=str(spec_dict["model_id"]),
        gpu=str(spec_dict["gpu"]),
        parameters=str(spec_dict["parameters"]),
        license=str(spec_dict["license"]),
        max_model_len=int(spec_dict["max_model_len"]),
        tensor_parallel_size=int(spec_dict["tensor_parallel_size"]),
        supports_thinking=bool(spec_dict.get("supports_thinking", False)),
        notes=str(spec_dict.get("notes", "")),
        model_path=spec_dict.get("model_path"),
    )


async def _dispatch_single_pass_requests(
    cases: Sequence[EvalCase],
    *,
    base_url: str,
    spec: ModalModelSpec,
    prompt_mode: str,
    stage: str,
    temperature: float,
    max_tokens: int,
    max_concurrency: int,
    use_structured_outputs: bool,
    thinking_token_budget: int | None = None,
    presence_penalty: float = 0.0,
    repetition_penalty: float = 1.0,
    transport: Any = None,
) -> list[dict[str, Any]]:
    """Send exactly 1 single-pass ``/v1/chat/completions`` request per case concurrently."""
    import httpx

    sem = asyncio.Semaphore(max(1, int(max_concurrency)))
    is_qwen3 = is_qwen3_model(spec.load_target) or is_qwen3_model(spec.model_id)
    client_kwargs: dict[str, Any] = {"timeout": 300.0}
    if transport is not None:
        client_kwargs["transport"] = transport

    async with httpx.AsyncClient(**client_kwargs) as client:
        async def _one_case(case: EvalCase) -> dict[str, Any]:
            payload = build_chat_completion_payload(
                case,
                model=spec.load_target,
                prompt_mode=prompt_mode,
                temperature=temperature,
                max_tokens=max_tokens,
                use_structured_outputs=use_structured_outputs,
                is_qwen3=is_qwen3,
                thinking_token_budget=thinking_token_budget,
                presence_penalty=presence_penalty,
                repetition_penalty=repetition_penalty,
            )
            async with sem:
                t0 = time.perf_counter()
                try:
                    resp = await client.post(f"{base_url}/v1/chat/completions", json=payload)
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    if resp.status_code != 200:
                        rec = format_prediction_record(
                            case_id=case.case_id,
                            model_id=spec.model_id,
                            raw_response="",
                            prompt_mode=prompt_mode,
                            stage=stage,
                            parameters=spec.parameters,
                            latency_ms=latency_ms,
                            error_override=f"HTTP {resp.status_code}: {resp.text[:300]}",
                        )
                        return rec.model_dump(mode="json")
                    data = resp.json()
                    content, reasoning, in_tok, out_tok = parse_chat_completion_response(data)
                    rec = format_prediction_record(
                        case_id=case.case_id,
                        model_id=spec.model_id,
                        raw_response=content,
                        prompt_mode=prompt_mode,
                        stage=stage,
                        parameters=spec.parameters,
                        latency_ms=latency_ms,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        reasoning_content=reasoning,
                    )
                    return rec.model_dump(mode="json")
                except Exception as exc:
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    rec = format_prediction_record(
                        case_id=case.case_id,
                        model_id=spec.model_id,
                        raw_response="",
                        prompt_mode=prompt_mode,
                        stage=stage,
                        parameters=spec.parameters,
                        latency_ms=latency_ms,
                        error_override=f"{type(exc).__name__}: {exc}",
                    )
                    return rec.model_dump(mode="json")

        return list(await asyncio.gather(*(_one_case(c) for c in cases)))


def _wait_for_vllm_health(
    proc: subprocess.Popen[Any],
    base_url: str,
    *,
    timeout_s: float = 420.0,
) -> None:
    import httpx

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"vllm serve exited early with code {proc.returncode}"
            )
        try:
            resp = httpx.get(f"{base_url}/health", timeout=2.0)
            if resp.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Timed out after {timeout_s}s waiting for {base_url}/health=200.")


def _vllm_serve_supports_logits_processors() -> bool:
    """Return True if ``vllm serve`` accepts ``--logits-processors``."""
    if _VLLM_LP_MODE in {"v2", "v1_adapter"}:
        return True
    try:
        proc = subprocess.run(
            ["vllm", "serve", "--help-all"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        out = proc.stdout + proc.stderr
        if "--logits-processors" in out:
            return True
        proc2 = subprocess.run(
            ["vllm", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return "--logits-processors" in (proc2.stdout + proc2.stderr)
    except Exception:
        return False


def _terminate_proc(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


def _execute_vllm_server_bench(
    spec_dict: dict[str, Any],
    cases_payload: list[dict[str, Any]],
    *,
    prompt_mode: str,
    stage: str,
    temperature: float,
    max_tokens: int,
    max_concurrency: int,
    use_structured_outputs: bool,
    thinking_token_budget: int = DEFAULT_THINKING_TOKEN_BUDGET,
    presence_penalty: float = 0.0,
    repetition_penalty: float = 1.0,
    volume_out_path: str | None = None,
) -> dict[str, Any]:
    """Launch in-container ``vllm serve --reasoning-parser ...`` and run 1-pass HTTP batch."""
    spec = _spec_from_dict(spec_dict)
    reasoning_parser = resolve_reasoning_parser(spec, prompt_mode=prompt_mode)
    use_budget_lp = (
        prompt_mode in THINKING_PROMPT_MODES
        and thinking_token_budget > 0
        and _vllm_serve_supports_logits_processors()
    )
    lp_spec = (
        "kyc.serve.modal_bench_v3:V1ThinkBudgetAdapterLogitsProcessor"
        if use_budget_lp
        else None
    )
    chat_template_path = (
        prepare_thinking_chat_template_file(spec.load_target)
        if prompt_mode in THINKING_PROMPT_MODES
        else None
    )
    print(
        f"[modal_bench_v3] model={spec.load_target} reasoning_parser={reasoning_parser} "
        f"thinking_token_budget={thinking_token_budget} logits_processor={lp_spec} "
        f"chat_template={chat_template_path}",
        flush=True,
    )
    base_url = f"http://127.0.0.1:{DEFAULT_SERVER_PORT}"
    cases = [EvalCase.model_validate(item) for item in cases_payload]

    proc_env = dict(os.environ)
    proc_env["KYC_THINKING_TOKEN_BUDGET"] = str(int(thinking_token_budget))

    load_t0 = time.perf_counter()
    cmd = build_vllm_serve_command(
        spec,
        port=DEFAULT_SERVER_PORT,
        reasoning_parser=reasoning_parser,
        logits_processor_spec=lp_spec,
        chat_template=chat_template_path,
    )
    proc = subprocess.Popen(cmd, env=proc_env)
    try:
        try:
            _wait_for_vllm_health(proc, base_url)
        except RuntimeError as exc:
            if lp_spec is None:
                raise
            print(
                f"[modal_bench_v3] WARN: vllm serve failed with logits_processor={lp_spec} ({exc}); "
                "retrying with native thinking_token_budget only.",
                flush=True,
            )
            _terminate_proc(proc)
            lp_spec = None
            cmd = build_vllm_serve_command(
                spec,
                port=DEFAULT_SERVER_PORT,
                reasoning_parser=reasoning_parser,
                logits_processor_spec=None,
                chat_template=chat_template_path,
            )
            proc = subprocess.Popen(cmd, env=proc_env)
            _wait_for_vllm_health(proc, base_url)
        load_seconds = time.perf_counter() - load_t0

        gen_t0 = time.perf_counter()
        records = asyncio.run(
            _dispatch_single_pass_requests(
                cases,
                base_url=base_url,
                spec=spec,
                prompt_mode=prompt_mode,
                stage=stage,
                temperature=temperature,
                max_tokens=max_tokens,
                max_concurrency=max_concurrency,
                use_structured_outputs=use_structured_outputs,
                thinking_token_budget=thinking_token_budget,
                presence_penalty=presence_penalty,
                repetition_penalty=repetition_penalty,
            )
        )
        gen_seconds = time.perf_counter() - gen_t0
    finally:
        _terminate_proc(proc)

    n_cases = max(1, len(cases))
    total_runtime_s = load_seconds + gen_seconds
    total_cost_usd = estimate_gpu_cost_usd(spec.gpu, total_runtime_s)
    per_case_cost_usd = round(total_cost_usd / n_cases, 8)
    for rec in records:
        rec["cost_usd"] = per_case_cost_usd

    valid_count = sum(1 for rec in records if rec.get("schema_valid"))
    if volume_out_path:
        _write_records_jsonl(Path(volume_out_path), records)

    return {
        "model_id": spec.model_id,
        "load_target": spec.load_target,
        "slug": spec.slug,
        "gpu": spec.gpu,
        "inference_mode": "vllm_serve_single_pass",
        "reasoning_parser": reasoning_parser,
        "thinking_token_budget": int(thinking_token_budget),
        "num_cases": len(cases),
        "schema_valid_count": valid_count,
        "schema_valid_rate": round(valid_count / n_cases, 4),
        "load_seconds": round(load_seconds, 2),
        "gen_seconds": round(gen_seconds, 2),
        "total_runtime_seconds": round(total_runtime_s, 2),
        "estimated_cost_usd": total_cost_usd,
        "volume_out_path": volume_out_path,
        "records": records,
    }


def _execute_vllm_offline_bench(
    spec_dict: dict[str, Any],
    cases_payload: list[dict[str, Any]],
    *,
    prompt_mode: str,
    stage: str,
    temperature: float,
    max_tokens: int,
    thinking_token_budget: int = DEFAULT_THINKING_TOKEN_BUDGET,
    volume_out_path: str | None = None,
) -> dict[str, Any]:
    """Run fast offline ``vllm.LLM(...)`` batch inference (used when ``--no-structured-outputs``)."""
    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.sampling_params import SamplingParams

    spec = _spec_from_dict(spec_dict)
    engine_kwargs = build_vllm_engine_kwargs(spec)
    sp_kwargs = build_sampling_params_kwargs(
        temperature=temperature,
        max_tokens=max_tokens,
        use_structured_outputs=False,
        schema=PUBLISHED_SCHEMA,
    )
    tokenizer = AutoTokenizer.from_pretrained(spec.load_target, use_fast=True)
    enable_thinking = prompt_mode in THINKING_PROMPT_MODES
    if enable_thinking and thinking_token_budget > 0:
        think_start_id, think_end_id = resolve_think_token_ids(tokenizer)
        sp_kwargs["logits_processors"] = [
            ThinkBudgetLogitsProcessor(
                budget=thinking_token_budget,
                think_start_token_id=think_start_id,
                think_end_token_id=think_end_id,
            )
        ]
    sampling_params = SamplingParams(**sp_kwargs)

    cases = [EvalCase.model_validate(item) for item in cases_payload]
    prompts = [
        _render_chat_prompt(
            tokenizer,
            build_messages(case.packet_text, prompt_mode=prompt_mode),
            enable_thinking=enable_thinking,
        )
        for case in cases
    ]

    load_t0 = time.perf_counter()
    llm = LLM(**engine_kwargs)
    load_seconds = time.perf_counter() - load_t0

    gen_t0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params)
    gen_seconds = time.perf_counter() - gen_t0

    n_cases = max(1, len(cases))
    total_runtime_s = load_seconds + gen_seconds
    total_cost_usd = estimate_gpu_cost_usd(spec.gpu, total_runtime_s)
    per_case_latency_ms = (gen_seconds * 1000.0) / n_cases
    per_case_cost_usd = total_cost_usd / n_cases

    records: list[dict[str, Any]] = []
    valid_count = 0
    for case, req_out in zip(cases, outputs, strict=True):
        completion = req_out.outputs[0]
        raw_text = completion.text or ""
        in_tok = len(req_out.prompt_token_ids or ())
        out_tok = len(completion.token_ids or ())
        rec = format_prediction_record(
            case_id=case.case_id,
            model_id=spec.model_id,
            raw_response=raw_text,
            prompt_mode=prompt_mode,
            stage=stage,
            parameters=spec.parameters,
            latency_ms=per_case_latency_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=per_case_cost_usd,
        )
        if rec.schema_valid:
            valid_count += 1
        records.append(rec.model_dump(mode="json"))

    if volume_out_path:
        _write_records_jsonl(Path(volume_out_path), records)

    return {
        "model_id": spec.model_id,
        "load_target": spec.load_target,
        "slug": spec.slug,
        "gpu": spec.gpu,
        "inference_mode": "vllm_offline_batch",
        "reasoning_parser": None,
        "num_cases": len(cases),
        "schema_valid_count": valid_count,
        "schema_valid_rate": round(valid_count / n_cases, 4),
        "load_seconds": round(load_seconds, 2),
        "gen_seconds": round(gen_seconds, 2),
        "total_runtime_seconds": round(total_runtime_s, 2),
        "estimated_cost_usd": total_cost_usd,
        "volume_out_path": volume_out_path,
        "records": records,
    }


# ---------------------------------------------------------------------------
# Modal app definition (guarded so CPU-only environments import cleanly)
# ---------------------------------------------------------------------------

try:
    import modal  # type: ignore[import-not-found]
except ImportError:
    modal = None


if modal is not None:
    bench_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    bench_image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            f"vllm>={MIN_VLLM_VERSION}",
            "xgrammar>=0.1.18",
            "transformers>=4.48",
            "pydantic>=2.7",
            "jsonschema>=4.20",
            "httpx>=0.27",
        )
        .add_local_python_source("kyc")
    )
    app = modal.App(name=APP_NAME, image=bench_image)

    @app.function(
        gpu=DEFAULT_GPU,
        volumes={VOLUME_MOUNT: bench_volume},
        timeout=3600,
    )
    def run_single_model_bench_v3(
        spec_dict: dict[str, Any],
        cases_payload: list[dict[str, Any]],
        prompt_mode: str,
        stage: str,
        temperature: float,
        max_tokens: int,
        max_concurrency: int,
        use_structured_outputs: bool,
        volume_out_path: str | None = None,
        thinking_token_budget: int = DEFAULT_THINKING_TOKEN_BUDGET,
        presence_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
    ) -> dict[str, Any]:
        """Modal GPU worker running single-pass server (XGrammar+think) or offline batch vLLM."""
        load_target = spec_dict.get("model_path") or spec_dict["model_id"]
        if isinstance(load_target, str) and load_target.startswith(VOLUME_MOUNT):
            bench_volume.reload()
        if use_structured_outputs:
            result = _execute_vllm_server_bench(
                spec_dict,
                cases_payload,
                prompt_mode=prompt_mode,
                stage=stage,
                temperature=temperature,
                max_tokens=max_tokens,
                max_concurrency=max_concurrency,
                use_structured_outputs=True,
                thinking_token_budget=thinking_token_budget,
                presence_penalty=presence_penalty,
                repetition_penalty=repetition_penalty,
                volume_out_path=volume_out_path,
            )
        else:
            result = _execute_vllm_offline_bench(
                spec_dict,
                cases_payload,
                prompt_mode=prompt_mode,
                stage=stage,
                temperature=temperature,
                max_tokens=max_tokens,
                thinking_token_budget=thinking_token_budget,
                volume_out_path=volume_out_path,
            )
        if volume_out_path:
            bench_volume.commit()
        return result


def run_parallel_benchmark_v3(
    specs: Sequence[ModalModelSpec],
    cases: Sequence[EvalCase],
    *,
    out_dir: Path,
    prompt_mode: str = "compact_checklist",
    stage: str = "stage5_hillclimb",
    temperature: float = 0.0,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_concurrency: int = 32,
    thinking_token_budget: int = DEFAULT_THINKING_TOKEN_BUDGET,
    presence_penalty: float = 0.0,
    repetition_penalty: float = 1.0,
    use_structured_outputs: bool | None = None,
    fanout: str = "spawn",
    volume_out_dir: str = f"{VOLUME_MOUNT}/bench_outputs_v3",
) -> list[dict[str, Any]]:
    """Fan out single-pass vLLM jobs concurrently across Modal GPU containers."""
    if modal is None:
        raise RuntimeError(
            "Modal is not installed in this environment. Install `modal` and configure "
            "an API Token (ak-/as-) — NOT a Proxy Token (wk-/ws-)."
        )

    structured = should_use_structured_outputs(prompt_mode, use_structured_outputs)
    effective_max_tokens = resolve_effective_max_tokens(
        prompt_mode,
        max_tokens,
        use_structured_outputs=structured,
    )
    cases_payload = [case.model_dump(mode="json") for case in cases]
    out_dir.mkdir(parents=True, exist_ok=True)

    with app.run():
        if fanout == "map":
            gpu_groups: dict[str, list[ModalModelSpec]] = {}
            for spec in specs:
                gpu_groups.setdefault(spec.gpu, []).append(spec)
            results: list[dict[str, Any]] = []
            for gpu, group in gpu_groups.items():
                worker = run_single_model_bench_v3.with_options(gpu=gpu)
                vol_paths = [
                    f"{volume_out_dir}/{_output_filename(s.slug, prompt_mode, stage)}"
                    for s in group
                ]
                mapped = worker.map(
                    [s.to_dict() for s in group],
                    [cases_payload] * len(group),
                    [prompt_mode] * len(group),
                    [stage] * len(group),
                    [temperature] * len(group),
                    [effective_max_tokens] * len(group),
                    [int(max_concurrency)] * len(group),
                    [structured] * len(group),
                    vol_paths,
                    [int(thinking_token_budget)] * len(group),
                    [float(presence_penalty)] * len(group),
                    [float(repetition_penalty)] * len(group),
                )
                results.extend(mapped)
        else:
            handles = []
            for spec in specs:
                worker = run_single_model_bench_v3.with_options(gpu=spec.gpu)
                vol_path = f"{volume_out_dir}/{_output_filename(spec.slug, prompt_mode, stage)}"
                handle = worker.spawn(
                    spec.to_dict(),
                    cases_payload,
                    prompt_mode,
                    stage,
                    temperature,
                    effective_max_tokens,
                    int(max_concurrency),
                    structured,
                    vol_path,
                    int(thinking_token_budget),
                    float(presence_penalty),
                    float(repetition_penalty),
                )
                handles.append((spec, handle))
            results = [handle.get() for _, handle in handles]

    summaries: list[dict[str, Any]] = []
    for res in results:
        records = res.pop("records", [])
        local_path = out_dir / _output_filename(res["slug"], prompt_mode, stage)
        _write_records_jsonl(local_path, records)
        res["local_out_path"] = str(local_path)
        summaries.append(res)
    return summaries


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m kyc.serve.modal_bench_v3",
        description=(
            "Parallel Modal H200 single-pass vLLM benchmark runner supporting compact_checklist "
            "with --reasoning-parser qwen3 + XGrammar json_schema."
        ),
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated model IDs or canonical_id=/vol/kyc/.../merged overrides.",
    )
    parser.add_argument(
        "--eval-cases",
        type=Path,
        default=Path("data/eval/eval_cases.jsonl"),
        help="Path to EvalCase JSONL dataset.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/stage5_hillclimb"),
        help="Local directory to write ModelPredictionRecord JSONLs.",
    )
    parser.add_argument(
        "--prompt-mode",
        choices=PROMPT_MODES,
        default="compact_checklist",
        help="Prompt rubric mode (default: compact_checklist).",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="stage5_hillclimb",
        help="Record stage label.",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default=DEFAULT_GPU,
        help="Modal GPU spec for selected models (default: H200).",
    )
    parser.add_argument(
        "--gpu-override",
        type=str,
        default=None,
        help="Optional explicit GPU override (overrides --gpu if provided).",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Max output tokens (enforced >= 3072 in structured thinking server mode).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Optional override for vLLM max_model_len.",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=32,
        help="Max concurrent single-pass HTTP requests per container.",
    )
    parser.add_argument(
        "--thinking-token-budget",
        type=int,
        default=DEFAULT_THINKING_TOKEN_BUDGET,
        help="Token budget for <think>...</think> before forcing </think> (default: 512).",
    )
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=0.0,
        help="Optional OpenAI presence_penalty (default: 0.0).",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Optional vLLM repetition_penalty (default: 1.0).",
    )
    struct_group = parser.add_mutually_exclusive_group()
    struct_group.add_argument(
        "--structured-outputs",
        action="store_true",
        help="Force in-container vllm serve + XGrammar response_format=json_schema.",
    )
    struct_group.add_argument(
        "--no-structured-outputs",
        action="store_true",
        help="Disable XGrammar schema enforcement and run fast offline vllm.LLM batch inference.",
    )
    parser.add_argument(
        "--fanout",
        choices=("spawn", "map"),
        default="spawn",
        help="Modal parallel fan-out strategy.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of eval cases to run.",
    )
    parser.add_argument(
        "--volume-out-dir",
        type=str,
        default=f"{VOLUME_MOUNT}/bench_outputs_v3",
        help="Modal volume output directory.",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Print resolved parallel benchmark plan JSON and exit without calling Modal.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Alias for --check-config.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    selected_ids = (
        [item.strip() for item in args.models.split(",") if item.strip()]
        if args.models
        else None
    )
    effective_gpu = args.gpu_override or args.gpu
    specs = resolve_model_specs(
        selected_ids,
        gpu_override=effective_gpu,
        max_model_len_override=args.max_model_len,
    )
    structured_override: bool | None = None
    if args.structured_outputs:
        structured_override = True
    elif args.no_structured_outputs:
        structured_override = False

    if args.check_config or args.dry_run:
        plan = build_bench_plan_v3(
            specs,
            eval_cases_path=args.eval_cases,
            out_dir=args.out_dir,
            prompt_mode=args.prompt_mode,
            stage=args.stage,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_concurrency=args.max_concurrency,
            thinking_token_budget=args.thinking_token_budget,
            use_structured_outputs=structured_override,
            fanout=args.fanout,
            limit=args.limit,
            volume_out_dir=args.volume_out_dir,
        )
        print(json.dumps(plan, indent=2))
        return 0

    cases = load_eval_cases(args.eval_cases, limit=args.limit)
    summaries = run_parallel_benchmark_v3(
        specs,
        cases,
        out_dir=args.out_dir,
        prompt_mode=args.prompt_mode,
        stage=args.stage,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_concurrency=args.max_concurrency,
        thinking_token_budget=args.thinking_token_budget,
        presence_penalty=args.presence_penalty,
        repetition_penalty=args.repetition_penalty,
        use_structured_outputs=structured_override,
        fanout=args.fanout,
        volume_out_dir=args.volume_out_dir,
    )
    print(json.dumps({"summaries": summaries}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
